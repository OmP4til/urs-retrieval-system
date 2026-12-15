"""
Compare the embedding model the app uses (e5-large-v2) with one served by ``run_embedding_server.py``
(for example Qwen3-Embedding-8B on another computer), on the requirements already stored.

Read-only: it reads ``requirements`` and writes nothing. ``compare`` sends the stored requirement
text to the embedding server, so point it only at a computer the owner of the data has approved.
The address and token come from the environment:

    set EMBEDDING_SERVER_URL=http://192.168.1.20:8001
    set EMBEDDING_SERVER_TOKEN=<the token the server was started with>

Two reports:

``check``    Is the server reachable, with the right token, and how fast is it? Sends made-up
             sentences only, no stored text. Run this first.

``compare``  Both models over every stored requirement, the way a match job sees them (a
             requirement is matched against the rows of the other documents). Reports:

               Twins   Requirements that are the same once the ID is removed but sit in two documents
                       under different IDs. A good model ranks the twin first and puts a wide gap
                       between it and the best unrelated row. The gap is also given in units of how
                       widely that query's scores spread, so models with different score scales
                       can be compared.
               Picks   For a sample of requirements, the best match under each model. How often they
                       agree, how often each pick has the same numbers and "not/non" words as the
                       requirement (``utils.feedback.same_facts``), and the cases where they differ,
                       strongest first, for a person to read.

There are no reviewer labels yet, so this is a proxy, not a verdict: the disagreements are what to
read. Scores are raw cosines; the app's calibration and thresholds are tuned for e5 and would have to
be measured again for any other model. Run:

    venv\\Scripts\\python.exe scripts\\diagnose_embedding_models.py check
    venv\\Scripts\\python.exe scripts\\diagnose_embedding_models.py compare
"""

import argparse
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # requirement text is not all cp1252

import numpy as np  # noqa: E402

from utils.feedback import requirement_key, same_facts  # noqa: E402
from utils.remote_embedding import RemoteEmbeddingClient, RemoteEmbeddingError  # noqa: E402
from utils.similarity import calibrate, normalise_for_embedding, strip_requirement_id  # noqa: E402

# Qwen3 embedding models want an instruction in front of a query and nothing in front of a document.
TASK = ("Given a requirement from an equipment specification, find the requirement in another "
        "specification that asks for the same thing")
INSTRUCTION = f"Instruct: {TASK}\nQuery:"

VISIBLE = 0.60          # HISTORICAL_MATCH_THRESHOLD: a calibrated e5 score below this is hidden from users

SAMPLE_SENTENCES = [
    "The system shall record every change to a batch record, with the user and the time.",
    "Pressure shall be displayed in bar with one decimal place.",
    "The supplier shall provide a calibration certificate for each instrument.",
    "Access to the recipe editor shall be limited to authorised users.",
    "The vessel shall be made of stainless steel 316L.",
    "An alarm shall sound when the temperature exceeds the set limit.",
    "All documents shall be supplied in English.",
    "The cleaning cycle shall not start while the door is open.",
]


# --------------------------------------------------------------------------- #
# Metrics (pure, so they can be checked without a server or a database)
# --------------------------------------------------------------------------- #

def cross_document_scores(similarity: np.ndarray, docs: Sequence[str]) -> np.ndarray:
    """Similarity with every row of the query's own document set to -inf: those are not candidates."""
    labels = np.asarray(docs)
    scores = similarity.copy()
    scores[labels[:, None] == labels[None, :]] = -np.inf
    return scores


def twin_metrics(scores: np.ndarray, twin_pairs: Sequence[Tuple[int, int]],
                 keys: Sequence[str]) -> Dict[str, float]:
    """
    For each twin pair, both ways round: is the twin ranked first, and how far ahead of the best row
    that is *not* a twin (a different requirement) is it? ``scores`` is cross-document.
    """
    first, gaps, gaps_z, misses = 0, [], [], []
    for a, b in twin_pairs:
        for query, twin in ((a, b), (b, a)):
            row = scores[query]
            finite = row[np.isfinite(row)]
            same = [j for j in range(len(keys)) if keys[j] == keys[query]]
            impostor = row.copy()
            impostor[same] = -np.inf
            gap = float(row[twin] - impostor.max())
            if int(np.argmax(row)) in same:
                first += 1
            else:
                misses.append((query, twin, int(np.argmax(row))))
            gaps.append(gap)
            gaps_z.append(gap / float(finite.std()) if finite.size > 1 and finite.std() > 0 else 0.0)
    n = len(gaps)
    return {"queries": n, "first": first / n if n else 0.0,
            "gap": statistics.median(gaps) if gaps else 0.0,
            "gap_z": statistics.median(gaps_z) if gaps_z else 0.0,
            "worst_gap": min(gaps) if gaps else 0.0,
            "misses": misses}


def top_picks(scores: np.ndarray, queries: Sequence[int]) -> Dict[int, int]:
    return {q: int(np.argmax(scores[q])) for q in queries}


def agreement(picks_a: Dict[int, int], picks_b: Dict[int, int], keys: Sequence[str]) -> List[int]:
    """Queries where the two models chose different requirements (the same wording counts as the same)."""
    return [q for q in picks_a if keys[picks_a[q]] != keys[picks_b[q]]]


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #

def client_from_environment() -> RemoteEmbeddingClient:
    try:
        client = RemoteEmbeddingClient.from_environment()
        info = client.health()
    except RemoteEmbeddingError as exc:
        sys.exit(str(exc))
    print(f"Server: {client.url}\n  model {info['model']}, running on {info['device']}, "
          f"{info['dimensions']}-number vectors")
    return client


def report_check(args) -> None:
    client = client_from_environment()
    texts = (SAMPLE_SENTENCES * 8)[:64]
    started = time.perf_counter()
    try:
        vectors = client.encode(texts, dimensions=args.dimensions or None)
        queries = client.encode(texts[:8], prompt=INSTRUCTION, dimensions=args.dimensions or None)
    except RemoteEmbeddingError as exc:
        sys.exit(str(exc))
    seconds = time.perf_counter() - started
    print(f"  embedded {len(texts)} + 8 made-up sentences in {seconds:.1f} s "
          f"({(len(texts) + 8) / seconds:.1f} texts/s), vectors of {vectors.shape[1]} numbers")
    related = float(vectors[0] @ vectors[0])
    unrelated = float(vectors[0] @ vectors[1])
    prompted = float(queries[0] @ vectors[0])
    print(f"  same sentence {related:.3f}, two different sentences {unrelated:.3f}, "
          f"a sentence with the instruction against itself without it {prompted:.3f}")
    print("OK: the server answers with the right token.")


def embed_all(client: RemoteEmbeddingClient, texts: List[str], prompt: str, dimensions: Optional[int],
              label: str, cache: Optional[Path] = None) -> np.ndarray:
    """Vectors from the server; with ``cache``, a repeat run on the same texts sends nothing."""
    import hashlib
    fingerprint = hashlib.sha256("\x00".join([prompt, str(dimensions), client.model_name or "", *texts])
                                 .encode("utf-8")).hexdigest()
    if cache is not None and cache.exists():
        with np.load(cache) as saved:
            if str(saved["fingerprint"]) == fingerprint:
                print(f"  {label}: reused from {cache.name}")
                return saved["vectors"]
    started = time.perf_counter()
    vectors = client.encode(texts, prompt=prompt, dimensions=dimensions)
    seconds = time.perf_counter() - started
    print(f"  {label}: {len(texts)} texts in {seconds:.0f} s ({len(texts) / seconds:.1f} texts/s)")
    if cache is not None:
        np.savez(cache, fingerprint=fingerprint, vectors=vectors)     # numbers only, no requirement text
    return vectors


def report_compare(args) -> None:
    import diagnose_matching as dm        # its load(): the stored rows and their e5 vectors

    client = client_from_environment()
    ids, texts, docs, e5 = dm.load()
    print(f"\n{len(texts)} stored requirements in {len(set(docs))} documents.\n")
    prepared = [normalise_for_embedding(t) for t in texts]
    dimensions = args.dimensions or None

    print("Embedding every requirement with the server:")
    cache = Path(args.cache) if args.cache else None
    as_document = embed_all(client, prepared, "", dimensions, "as documents (no instruction)",
                            cache.with_name(cache.stem + "-documents.npz") if cache else None)
    as_query = embed_all(client, prepared, INSTRUCTION, dimensions, "as queries (with instruction)",
                         cache.with_name(cache.stem + "-queries.npz") if cache else None)
    model = client.model_name or "server model"

    plain = cross_document_scores(as_document @ as_document.T, docs)
    instruct = cross_document_scores(as_query @ as_document.T, docs)
    e5_scores = cross_document_scores(e5 @ e5.T, docs)
    models = [("e5-large-v2 (app today)", e5_scores),
              (f"{model}, plain", plain),
              (f"{model}, with instruction", instruct)]

    # Twins: the same wording once the ID is removed, in different documents, written differently.
    keys = [requirement_key(strip_requirement_id(p)) for p in prepared]
    groups: Dict[str, List[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    pairs = [(a, b) for members in groups.values() for a in members for b in members
             if a < b and docs[a] != docs[b] and texts[a] != texts[b]]
    print(f"\nTWINS: {len(pairs)} pairs in different documents, same wording once the ID is removed.")
    print(f"  {'model':<46}{'twin ranked 1st':>16}{'median gap':>12}{'gap/spread':>12}{'worst gap':>11}")
    for name, scores in models:
        m = twin_metrics(scores, pairs, keys)
        print(f"  {name:<46}{m['first']:>15.0%}{m['gap']:>12.3f}{m['gap_z']:>12.1f}{m['worst_gap']:>11.3f}")
    print("  (gap = twin's score minus the best row that is a different requirement; bigger is safer)")
    for name, scores in models:
        misses = twin_metrics(scores, pairs, keys)["misses"][:args.show]
        if misses:
            print(f"\n  Twins {name} did not rank first:")
            for query, twin, chosen in misses:
                print(f"    requirement: {texts[query][:150]!r}\n    its twin:    {texts[twin][:150]!r}"
                      f"\n    picked:      {texts[chosen][:150]!r} ({float(scores[query, chosen]):.2f} vs "
                      f"twin {float(scores[query, twin]):.2f})")

    # Picks: what each model would choose for the same requirements.
    rng = random.Random(args.seed)
    eligible = [i for i in range(len(texts)) if np.isfinite(e5_scores[i]).any()]
    queries = rng.sample(eligible, min(args.queries, len(eligible)))
    picks = [top_picks(s, queries) for _, s in models]
    print(f"\nPICKS: the best match in another document for {len(queries)} randomly chosen requirements.")
    base_name = models[0][0]
    visible = [q for q in queries if calibrate(float(e5_scores[q, picks[0][q]])) >= VISIBLE]
    print(f"  e5 shows a match (calibrated >= {VISIBLE}) for {len(visible)} of them.")
    for (name, _), chosen in list(zip(models, picks))[1:]:
        different = agreement(picks[0], chosen, keys)
        seen = [q for q in different if q in set(visible)]
        print(f"  {name}: picks the same requirement as e5 for {1 - len(different) / len(queries):.0%}; "
              f"differs on {len(different)} ({len(seen)} of them where e5 shows a match).")
    print(f"\n  Picks whose numbers and not/non words agree with the requirement (same_facts):")
    for (name, _), chosen in zip(models, picks):
        ok = sum(same_facts(texts[q], texts[chosen[q]]) for q in queries)
        print(f"    {name:<46}{ok / len(queries):>6.1%}")

    index = 1 if args.variant == "plain" else 2
    chosen, other_scores = picks[index], models[index][1]
    different = sorted((q for q in agreement(picks[0], chosen, keys) if q in set(visible)),
                       key=lambda q: -float(e5_scores[q, picks[0][q]]))[:args.show]
    print(f"\nDISAGREEMENTS where e5 shows a match, {models[index][0]} against {base_name}, "
          f"strongest e5 score first. Read these:")
    for q in different:
        e5_pick, other_pick = picks[0][q], chosen[q]
        print(f"\n  requirement: {texts[q][:200]!r}")
        print(f"    e5   ({calibrate(float(e5_scores[q, e5_pick])):.2f}): {texts[e5_pick][:200]!r}")
        print(f"    qwen ({float(other_scores[q, other_pick]):.2f} cosine): {texts[other_pick][:200]!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="report", required=True)
    for name, helptext in (("check", "reach the server and time it, with made-up sentences"),
                           ("compare", "compare the server's model with e5 on the stored requirements")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--dimensions", type=int, default=1024,
                       help="keep this many numbers of each vector (1024 = the app's column); 0 = all")
    compare = sub.choices["compare"]
    compare.add_argument("--queries", type=int, default=400, help="requirements sampled for the picks report")
    compare.add_argument("--show", type=int, default=12, help="disagreements to print")
    compare.add_argument("--seed", type=int, default=1)
    compare.add_argument("--variant", choices=["plain", "instruct"], default="plain",
                         help="which way of using the server's model to list disagreements for (plain is "
                              "the fair one for requirement-to-requirement matching)")
    compare.add_argument("--cache", help="save the server's vectors here (numbers only), reuse them next run")
    args = parser.parse_args()
    {"check": report_check, "compare": report_compare}[args.report](args)


if __name__ == "__main__":
    main()
