"""
Measure how well matching works on the stored requirements, without changing anything.

Read-only: it reads ``requirements`` and writes nothing, so it is safe to run while the app is
up. Two reports:

``ids``     Does a requirement ID ("UR_FR-79 - ...") get in the way? The ID belongs to one customer's
            template, so the same requirement in another URS carries a different one. Reports how
            many rows have one, and for pairs that differ only by it, how similar they score now and
            with the ID removed.

``hybrid``  Does adding a word-level ranking to the vector ranking change the best match, and is the
            change for the better? Matches every requirement of one document against the others'
            rows, the way a match job does, once with vectors only (today) and once with
            ``utils.lexical.choose_best`` reordering the same candidates. Lists what changed.

There are no reviewer labels yet, so "better" is judged by something independent of both rankers: does
the picked match agree with the requirement on its numbers and its words like "not" and "non"
(``utils.feedback.same_facts``)? The cases where the pickers disagree are listed so a person can read
them. Run:

    venv\\Scripts\\python.exe scripts\\diagnose_matching.py ids
    venv\\Scripts\\python.exe scripts\\diagnose_matching.py hybrid --document "URS_Comparison_Set-D.docx"
"""

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # requirement text is not all cp1252

import numpy as np  # noqa: E402
import psycopg2  # noqa: E402

from utils.db_config import connection_params  # noqa: E402
from utils.feedback import requirement_key, same_facts  # noqa: E402
from utils.similarity import calibrate, normalise_for_embedding  # noqa: E402

from utils.similarity import strip_requirement_id  # noqa: E402

SEARCH_FLOOR = 0.30      # POSTGRES_SEARCH_THRESHOLD: below this a requirement has no candidate


# --------------------------------------------------------------------------- #
# The word-level reorder under test (kept here, not in utils/: measured at ~0.2% visible effect on
# this data, so it is not worth putting in the matching path. See docs/MATCHING_EXPERIMENTS.md.)
# --------------------------------------------------------------------------- #

# Candidates this close (calibrated similarity) to the best one may take its place.
BAND = 0.05
# Reciprocal rank fusion constant: the usual 60. Larger flattens the difference between ranks.
RRF_K = 60

_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[a-z][a-z0-9\-]*")


def tokens(text: Optional[str]) -> List[str]:
    """Words and numbers, lower case, without a leading section number or requirement ID."""
    return _TOKEN.findall(strip_requirement_id(normalise_for_embedding(text or "")).lower())


class WordWeights:
    """
    How much each word is worth, from how common it is across every stored requirement: a rare word
    ("PT100", "ATEX", "pellets") counts for more than "shall". Built once from all the texts.

    The score of a candidate is the share of the query's weight that the candidate contains: 1.0
    when every word of the query is there, 0.0 when none is. It is deliberately not BM25. BM25
    rewards short texts, and here that picked "Machine shall Stop Immediately" over a longer row
    containing the whole of "Machine shall stop once action limit is exceeded".
    """

    def __init__(self, texts: Iterable[str]):
        document_frequency: Counter = Counter()
        count = 0
        for text in texts:
            document_frequency.update(set(tokens(text)))
            count += 1
        self.count = count
        self._weight = {w: math.log(1 + (count - n + 0.5) / (n + 0.5)) for w, n in document_frequency.items()}
        self._unseen = math.log(1 + (count + 0.5) / 0.5)      # a word in no stored requirement

    def weight(self, word: str) -> float:
        return self._weight.get(word, self._unseen)

    def coverage(self, query_words: Sequence[str], text: str) -> float:
        """The share (0 to 1) of the query's weight found in ``text``."""
        wanted = set(query_words)
        if not wanted:
            return 0.0
        present = set(tokens(text))
        total = sum(self.weight(w) for w in wanted)
        return sum(self.weight(w) for w in wanted & present) / total if total else 0.0


def choose_best(query: str, candidates: List[Dict[str, Any]], weights: WordWeights,
                band: float = BAND, similarity_key: str = "similarity_score") -> Optional[Dict[str, Any]]:
    """
    The candidate to show first.

    Candidates within ``band`` of the best vector similarity compete. They are ranked by vector rank
    and word coverage together (reciprocal rank fusion), and the top of that ranking is returned. A
    number is a word, so "1.5" and "15" do not count as the same word and a candidate with the right
    number is favoured. With no word overlap at all, or a single candidate, the best vector match
    wins, exactly as before.

    Deliberately NOT done: preferring a candidate that agrees on "not"/"inlet"/numbers (the
    ``same_facts`` check). Tried, it fired on a stray "not" in a heading ("Air flow not in limit") and
    chose a worse row over one containing the whole requirement. That check is kept for deciding
    whether a reviewer's verdict carries over, where it only ever says no.
    """
    if not candidates:
        return None
    by_vector = sorted(candidates, key=lambda c: c.get(similarity_key, 0.0), reverse=True)
    best = by_vector[0].get(similarity_key, 0.0)
    pool = [c for c in by_vector if c.get(similarity_key, 0.0) >= best - band]
    if len(pool) == 1:
        return pool[0]

    words = tokens(query)
    lexical = {id(c): weights.coverage(words, c.get("requirement", "")) for c in pool}
    by_words = sorted(pool, key=lambda c: lexical[id(c)], reverse=True)
    fused = {}
    for rank, c in enumerate(pool):
        fused[id(c)] = 1.0 / (RRF_K + rank + 1)
    for rank, c in enumerate(by_words):
        if lexical[id(c)] > 0:
            fused[id(c)] += 1.0 / (RRF_K + rank + 1)

    return max(pool, key=lambda c: fused[id(c)])


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load():
    params = connection_params()
    params["host"] = "127.0.0.1"          # "localhost" costs ~200 ms a connection on Windows
    conn = psycopg2.connect(**params)
    conn.set_session(readonly=True)
    cur = conn.cursor()
    cur.execute("SELECT id, requirement, document_name, embedding::text FROM requirements "
                "WHERE embedding IS NOT NULL ORDER BY id")
    ids, texts, docs, vectors = [], [], [], []
    for row_id, text, doc, vector in cur.fetchall():
        ids.append(row_id)
        texts.append(text)
        docs.append(doc)
        vectors.append(np.array(vector[1:-1].split(","), dtype=np.float32))
    conn.close()
    matrix = np.vstack(vectors)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return ids, texts, docs, matrix


def calibrated(cosines):
    """Same scale as the app: the noise floor is 0, an identical text is 1."""
    return np.vectorize(calibrate)(cosines)


# --------------------------------------------------------------------------- #
# Report: ids
# --------------------------------------------------------------------------- #

def report_ids(args):
    ids, texts, docs, matrix = load()
    has_id = [strip_requirement_id(normalise_for_embedding(t)) != normalise_for_embedding(t).strip()
              for t in texts]
    print(f"{len(texts)} stored requirements, {sum(has_id)} ({sum(has_id) / len(texts):.0%}) start with an ID.")

    # Facts: the digits of an ID count as numbers today, so the same requirement under two IDs
    # "disagrees" with itself.
    groups = defaultdict(list)
    for i, text in enumerate(texts):
        groups[requirement_key(strip_requirement_id(normalise_for_embedding(text)))].append(i)
    pairs = []
    for members in groups.values():
        for a in members:
            for b in members:
                if a < b and docs[a] != docs[b] and texts[a] != texts[b]:
                    pairs.append((a, b))
    print(f"\nPairs in different documents with the same wording once the ID is removed, but different "
          f"text as stored: {len(pairs)}")
    if not pairs:
        return
    disagree = sum(1 for a, b in pairs if not same_facts(texts[a], texts[b]))
    disagree_after = sum(1 for a, b in pairs if not same_facts(
        strip_requirement_id(normalise_for_embedding(texts[a])),
        strip_requirement_id(normalise_for_embedding(texts[b]))))
    print(f"  'same numbers and flip-words' fails for {disagree} of them today, "
          f"{disagree_after} once the ID is removed first.")

    # Similarity: stored vectors (ID included) against freshly embedded ones with the ID removed.
    from utils.embedding_model import get_embedding_model
    model = get_embedding_model()
    needed = sorted({i for pair in pairs for i in pair})
    fresh = model.encode(["query: " + strip_requirement_id(normalise_for_embedding(texts[i])) for i in needed])
    fresh = np.asarray(fresh, dtype=np.float32)
    fresh /= np.linalg.norm(fresh, axis=1, keepdims=True)
    slot = {i: k for k, i in enumerate(needed)}
    before = [float(matrix[a] @ matrix[b]) for a, b in pairs]
    after = [float(fresh[slot[a]] @ fresh[slot[b]]) for a, b in pairs]
    before_c, after_c = [calibrate(x) for x in before], [calibrate(x) for x in after]
    print(f"  calibrated similarity of those pairs: mean {np.mean(before_c):.3f} now, "
          f"{np.mean(after_c):.3f} with the ID removed; "
          f"at or above 0.60 (the historical bar): {sum(x >= 0.60 for x in before_c)} now, "
          f"{sum(x >= 0.60 for x in after_c)} after.")
    worst = sorted(range(len(pairs)), key=lambda k: before_c[k] - after_c[k])[:args.show]
    print("\nBiggest gains:")
    for k in worst:
        a, b = pairs[k]
        print(f"  {before_c[k]:.2f} -> {after_c[k]:.2f}   {texts[a][:70]!r}\n{'':18}{texts[b][:70]!r}")


# --------------------------------------------------------------------------- #
# Report: hybrid
# --------------------------------------------------------------------------- #

def report_hybrid(args):
    ids, texts, docs, matrix = load()
    if args.document not in set(docs):
        sys.exit(f"No such document. Stored: {sorted(set(docs))}")
    queries = [i for i, d in enumerate(docs) if d == args.document]
    pool_idx = np.array([i for i, d in enumerate(docs) if d != args.document])
    pool_matrix = matrix[pool_idx]
    weights = WordWeights(texts)                     # word frequencies over every stored requirement
    band = BAND if args.band is None else args.band
    depth = args.depth                           # candidates the app fetches: min(top_k * 10, 200)

    picks = {"vector": [], "app (reorders top candidates)": []}
    changed = []
    for q in queries:
        cos = pool_matrix @ matrix[q]
        order = np.argsort(-cos)[:depth]
        sims = calibrated(cos[order])
        if sims[0] < SEARCH_FLOOR:
            continue                                   # no candidate at all, as in a real run
        candidates = [{"requirement": texts[pool_idx[i]], "similarity_score": float(s), "pos": int(i)}
                      for i, s in zip(order, sims) if s >= SEARCH_FLOOR]
        vector_top = candidates[0]
        app_top = choose_best(texts[q], candidates, weights, band=band)
        picks["vector"].append((q, vector_top))
        picks["app (reorders top candidates)"].append((q, app_top))
        if app_top is not vector_top:
            changed.append((q, vector_top, app_top))

    n = len(picks["vector"])
    print(f"{len(queries)} requirements in {args.document!r}; {n} have a candidate above {SEARCH_FLOOR}.")
    print(f"Matched against {len(pool_idx)} stored rows from the other documents; "
          f"{depth} candidates each, band {band}.\n")
    print(f"{'picker':32} {'agrees on facts':>16} {'best match changed':>20}")
    for name, chosen in picks.items():
        agree = sum(same_facts(texts[q], c["requirement"]) for q, c in chosen)
        differs = sum(c is not picks["vector"][k][1] for k, (_, c) in enumerate(chosen))
        print(f"{name:32} {agree:>10} ({agree / n:>4.0%}) {differs:>14}")
    accepted_before = sum(c["similarity_score"] >= 0.60 for _, c in picks["vector"])
    accepted_after = sum(c["similarity_score"] >= 0.60 for _, c in picks["app (reorders top candidates)"])
    print(f"\nAccepted as historical matches (similarity >= 0.60): {accepted_before} with vector only, "
          f"{accepted_after} with the reorder.")

    visible = sum(1 for _, was, now in changed if max(was["similarity_score"], now["similarity_score"]) >= 0.60)
    print(f"Of the {len(changed)} changes, {visible} involve a match at or above 0.60, the only ones a reviewer sees "
          f"(below it the requirement goes to No Match and its candidate is hidden).")

    print(f"\nCases where the best match changed ({len(changed)}); first {args.show}:")
    for q, was, now in changed[:args.show]:
        print(f"\n  REQUIREMENT  {texts[q][:150]!r}")
        print(f"    was ({was['similarity_score']:.2f}) {was['requirement'][:150]!r}")
        print(f"    now ({now['similarity_score']:.2f}) {now['requirement'][:150]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="report", required=True)
    ids_parser = sub.add_parser("ids")
    ids_parser.add_argument("--show", type=int, default=8)
    hybrid_parser = sub.add_parser("hybrid")
    hybrid_parser.add_argument("--document", required=True)
    hybrid_parser.add_argument("--show", type=int, default=15)
    hybrid_parser.add_argument("--band", type=float, default=None, help="override utils.lexical.BAND")
    hybrid_parser.add_argument("--depth", type=int, default=30, help="candidates fetched per requirement")
    args = parser.parse_args()
    {"ids": report_ids, "hybrid": report_hybrid}[args.report](args)


if __name__ == "__main__":
    main()
