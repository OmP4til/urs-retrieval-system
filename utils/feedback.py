"""
What reviewers tell the system about its matches, and what it does with that.

A reviewer looking at a match can mark it **correct** or **incorrect**. Those verdicts are kept
for good and used the next time documents are matched:

* **Incorrect** - that candidate is never offered again for that requirement. The next best
  candidate is used instead, or the requirement goes to No Match.
* **Correct** - that requirement is answered by that match, whatever its score, and shown as
  confirmed by a reviewer.
* **Near-identical requirements inherit verdicts.** A requirement that is almost word for word
  one a reviewer already judged (calibrated similarity >= ``FEEDBACK_INHERIT_SIMILARITY``, and the
  same numbers and meaning-flipping words) gets the same treatment, so one answer covers the same
  requirement in every later document.
* **The accept threshold is learned.** Once enough historical matches have verdicts, the
  similarity above which a historical match is accepted is set to the lowest value at which
  reviewers' own verdicts were right ``FEEDBACK_TARGET_PRECISION`` of the time.

What it deliberately does not do: change the embedding model. Verdicts steer which candidates
are used and where the line is drawn; they do not retrain the network.

Storage
-------
``match_feedback`` lives in the job queue database (never the shared requirements database) and
is append-only, like the response history: changing your mind adds a row, and the newest row for
a (requirement, match) pair is its current verdict. ``cleared`` withdraws a verdict.

A verdict is about *wording*, not row ids, so it is keyed by the normalised text of both sides
and applies wherever the same requirement and match turn up, in any document. It also keeps a
snapshot of what the match looked like (its text, source, response), so a confirmed match can be
shown again without looking anything up, and the requirement's embedding, so near-identical
requirements can be recognised.
"""

import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from utils.similarity import calibrate, normalise_for_embedding, strip_requirement_id

CORRECT = "correct"
INCORRECT = "incorrect"
CLEARED = "cleared"
VERDICTS = (CORRECT, INCORRECT, CLEARED)

LAYER_MASTER = "master"
LAYER_HISTORICAL = "historical"
LAYERS = (LAYER_MASTER, LAYER_HISTORICAL)

MAX_TEXT_CHARS = 20_000
MAX_AUTHOR_CHARS = 100

# A confirmed pair that was matched this way, as shown on the row.
KIND_CONFIRMED = "confirmed"      # the very requirement and match a reviewer confirmed
KIND_LEARNED = "learned"          # a near-identical requirement inheriting a confirmation

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS match_feedback (
    id                  bigserial PRIMARY KEY,
    created_at          timestamptz NOT NULL DEFAULT now(),
    verdict             text NOT NULL CHECK (verdict IN ('correct', 'incorrect', 'cleared')),
    author              text,
    document_id         bigint,
    document_name       text,
    requirement_id      bigint NOT NULL,
    requirement_text    text NOT NULL,
    requirement_key     text NOT NULL,
    requirement_vector  real[],
    layer               text NOT NULL CHECK (layer IN ('master', 'historical')),
    matched_text        text NOT NULL,
    matched_key         text NOT NULL,
    match_source        text,
    deviation_id        text,
    matched_comments    text,
    similarity          real
);

CREATE INDEX IF NOT EXISTS match_feedback_pair
    ON match_feedback (requirement_key, matched_key, id DESC);
CREATE INDEX IF NOT EXISTS match_feedback_document
    ON match_feedback (document_id, id DESC);
"""

_COLUMNS = ("id, created_at, verdict, author, document_id, document_name, requirement_id, "
            "requirement_text, requirement_key, requirement_vector, layer, matched_text, "
            "matched_key, match_source, deviation_id, matched_comments, similarity")

Verdict = Dict[str, Any]


_DECIMAL_POINT_RE = re.compile(r"(?<=\d)[.,](?=\d)")


def requirement_key(text: Optional[str]) -> str:
    """
    Wording with case, spacing and punctuation removed: two texts a person would call the same.

    A point or comma between digits is kept (as ``_``): it is part of the number, and without it
    "1.5 bar" and "15 bar" would be the same requirement, and a verdict on one would apply to the
    other.
    """
    return re.sub(r"\W+", "", _DECIMAL_POINT_RE.sub("_", (text or "").lower()))


# Words whose presence or absence flips what a requirement asks for. Embeddings barely notice them:
# measured, "...dust tight and splash proof" vs "...and not splash proof" scores 0.90, and
# "critical parameters" vs "non-critical parameters" 0.91, both above the bar for inheriting a
# verdict. So a requirement only inherits a verdict if it has the same numbers and the same
# words from this list as the one that was judged.
_MARKER_WORDS = frozenset("""
    not no never without cannot nor neither none non nothing unless except only
    open opened closed locked unlocked manual manually automatic automatically
    enabled disabled enable disable required optional mandatory
    include included exclude excluded allow allowed prohibit prohibited
    increase decrease higher lower minimum maximum min max
    inlet outlet before after
""".split())
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[a-z']+")


def _facts(text: Optional[str]) -> Tuple[Tuple[str, ...], frozenset]:
    """
    The numbers and meaning-flipping words in a requirement, ignoring a leading section number
    and a leading requirement ID: the digits of "UR_FR-79" are not facts about the requirement,
    and counting them made the same requirement in another URS look different.
    """
    body = strip_requirement_id(normalise_for_embedding(text or "")).lower()
    words = set(_WORD_RE.findall(body))
    return tuple(sorted(_NUMBER_RE.findall(body))), frozenset(
        w for w in words if w in _MARKER_WORDS or w.endswith("n't"))


def same_facts(a: Optional[str], b: Optional[str]) -> bool:
    """True if two requirements agree on every number and every meaning-flipping word."""
    return _facts(a) == _facts(b)


def _as_verdict(row: tuple) -> Verdict:
    return {
        "id": row[0],
        "created_at": row[1].isoformat() if hasattr(row[1], "isoformat") else row[1],
        "verdict": row[2],
        "author": row[3],
        "document_id": row[4],
        "document_name": row[5],
        "requirement_id": row[6],
        "requirement_text": row[7],
        "requirement_key": row[8],
        "requirement_vector": None if row[9] is None else [float(x) for x in row[9]],
        "layer": row[10],
        "matched_text": row[11],
        "matched_key": row[12],
        "match_source": row[13],
        "deviation_id": row[14],
        "matched_comments": row[15],
        "similarity": None if row[16] is None else float(row[16]),
    }


def prepare_item(item: Dict[str, Any], requirement_text: str,
                 requirement_vector: Optional[Sequence[float]], document_id: Optional[int],
                 document_name: Optional[str], author: Optional[str]) -> Dict[str, Any]:
    """The full row to store for one verdict, with the keys worked out."""
    return {
        "verdict": item["verdict"],
        "author": author,
        "document_id": document_id,
        "document_name": document_name,
        "requirement_id": item["requirement_id"],
        "requirement_text": requirement_text,
        "requirement_key": requirement_key(requirement_text),
        "requirement_vector": None if requirement_vector is None else [float(x) for x in requirement_vector],
        "layer": item["layer"],
        "matched_text": item["matched_requirement"],
        "matched_key": requirement_key(item["matched_requirement"]),
        "match_source": item.get("match_source"),
        "deviation_id": item.get("deviation_id"),
        "matched_comments": item.get("comments"),
        "similarity": item.get("similarity"),
    }


# --------------------------------------------------------------------------- #
# Stores
# --------------------------------------------------------------------------- #
class FeedbackStore:
    """PostgreSQL-backed. One connection per thread, reopened if it drops."""

    def __init__(self, conninfo: Optional[str] = None):
        self._conninfo = conninfo
        self._local = threading.local()

    def _conn(self):
        import psycopg
        conn = getattr(self._local, "conn", None)
        if conn is None or conn.closed:
            conninfo = self._conninfo
            if conninfo is None:
                from utils.db_config import jobs_conninfo
                conninfo = jobs_conninfo()
            conn = psycopg.connect(conninfo)
            self._local.conn = conn
        return conn

    def _run(self, work: Callable[[Any], Any]) -> Any:
        import psycopg
        for attempt in (1, 2):
            try:
                conn = self._conn()
                with conn.transaction():
                    return work(conn)
            except psycopg.OperationalError:
                self._local.conn = None
                if attempt == 2:
                    raise
        return None

    def apply_schema(self) -> None:
        self._run(lambda conn: conn.execute(SCHEMA_SQL))

    def record(self, rows: Iterable[Dict[str, Any]]) -> None:
        """Append verdicts, all or none."""
        rows = list(rows)

        def work(conn):
            for r in rows:
                conn.execute(
                    "INSERT INTO match_feedback (verdict, author, document_id, document_name, "
                    "requirement_id, requirement_text, requirement_key, requirement_vector, layer, "
                    "matched_text, matched_key, match_source, deviation_id, matched_comments, similarity) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::real[], %s, %s, %s, %s, %s, %s, %s)",
                    (r["verdict"], r["author"], r["document_id"], r["document_name"],
                     r["requirement_id"], r["requirement_text"], r["requirement_key"],
                     r["requirement_vector"], r["layer"], r["matched_text"], r["matched_key"],
                     r["match_source"], r["deviation_id"], r["matched_comments"], r["similarity"]))
        self._run(work)

    def current(self, include_vectors: bool = True) -> List[Verdict]:
        """
        The newest verdict for every (requirement, match) pair, withdrawn ones included.

        A vector is 4 KB a verdict, so a caller that only counts verdicts leaves them out.
        """
        columns = _COLUMNS if include_vectors else _COLUMNS.replace(
            "requirement_vector", "NULL::real[]", 1)
        rows = self._run(lambda conn: conn.execute(
            f"SELECT DISTINCT ON (requirement_key, matched_key) {columns} FROM match_feedback "
            "ORDER BY requirement_key, matched_key, id DESC").fetchall())
        return [_as_verdict(row) for row in rows]

    def current_for_document(self, document_id: int) -> List[Verdict]:
        """The newest verdict for each requirement/match pair a document's reviewers judged."""
        rows = self._run(lambda conn: conn.execute(
            f"SELECT DISTINCT ON (requirement_id, matched_key) {_COLUMNS} FROM match_feedback "
            "WHERE document_id = %s ORDER BY requirement_id, matched_key, id DESC",
            (document_id,)).fetchall())
        return [_as_verdict(row) for row in rows]

    def load_memory(self, include_vectors: bool = True) -> "FeedbackMemory":
        return FeedbackMemory(self.current(include_vectors))


class InMemoryFeedbackStore:
    """The same interface with no database, for tests."""

    def __init__(self):
        self._rows: List[Verdict] = []
        self._lock = threading.Lock()

    def apply_schema(self) -> None:
        return None

    def record(self, rows: Iterable[Dict[str, Any]]) -> None:
        import datetime
        with self._lock:
            for r in rows:
                self._rows.append({**r, "id": len(self._rows) + 1,
                                   "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})

    @staticmethod
    def _newest(rows: Iterable[Verdict], key: Callable[[Verdict], Any]) -> List[Verdict]:
        newest: Dict[Any, Verdict] = {}
        for row in rows:
            newest[key(row)] = row            # later rows replace earlier ones
        return list(newest.values())

    def current(self, include_vectors: bool = True) -> List[Verdict]:
        with self._lock:
            return [{**r, **({} if include_vectors else {"requirement_vector": None})}
                    for r in self._newest(self._rows, lambda r: (r["requirement_key"], r["matched_key"]))]

    def current_for_document(self, document_id: int) -> List[Verdict]:
        with self._lock:
            return [dict(r) for r in self._newest(
                (r for r in self._rows if r["document_id"] == document_id),
                lambda r: (r["requirement_id"], r["matched_key"]))]

    def load_memory(self, include_vectors: bool = True) -> "FeedbackMemory":
        return FeedbackMemory(self.current(include_vectors))


# --------------------------------------------------------------------------- #
# Memory: what matching consults
# --------------------------------------------------------------------------- #
@dataclass
class Confirmed:
    """A confirmed match to give a requirement."""
    verdict: Verdict
    kind: str               # KIND_CONFIRMED or KIND_LEARNED
    similarity: float       # 1.0 for the very requirement; how alike the two requirements are otherwise


def _unit_matrix(verdicts: List[Verdict]) -> Optional[np.ndarray]:
    """The requirement vectors of these verdicts as a matrix of unit rows, or None if there are none."""
    if not verdicts:
        return None
    matrix = np.array([v["requirement_vector"] for v in verdicts], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class FeedbackMemory:
    """
    Every current verdict, ready to be asked about a requirement. Built once per match run.

    A requirement is asked about by its key and, when known, its embedding. The key finds the
    very same requirement; the embedding finds near-identical ones.
    """

    def __init__(self, verdicts: Iterable[Verdict], inherit_similarity: Optional[float] = None):
        if inherit_similarity is None:
            from config import FEEDBACK_INHERIT_SIMILARITY
            inherit_similarity = FEEDBACK_INHERIT_SIMILARITY
        self.inherit_similarity = inherit_similarity
        self.verdicts = [dict(v) for v in verdicts if v["verdict"] in (CORRECT, INCORRECT)]

        self._confirmed = [v for v in self.verdicts if v["verdict"] == CORRECT]
        self._rejected = [v for v in self.verdicts if v["verdict"] == INCORRECT]
        # Per requirement, newest first.
        self._confirmed_by_key: Dict[str, List[Verdict]] = {}
        for v in sorted(self._confirmed, key=lambda v: v["id"], reverse=True):
            self._confirmed_by_key.setdefault(v["requirement_key"], []).append(v)
        self._rejected_by_key: Dict[str, Set[str]] = {}
        for v in self._rejected:
            self._rejected_by_key.setdefault(v["requirement_key"], set()).add(v["matched_key"])

        # Near-identical lookups only cover verdicts that kept their requirement's vector.
        self._confirmed_vectors = [v for v in self._confirmed if v["requirement_vector"]]
        self._rejected_vectors = [v for v in self._rejected if v["requirement_vector"]]
        self._confirmed_matrix = _unit_matrix(self._confirmed_vectors)
        self._rejected_matrix = _unit_matrix(self._rejected_vectors)

    def __len__(self) -> int:
        return len(self.verdicts)

    @staticmethod
    def _unit(vector: Any) -> Optional[np.ndarray]:
        if vector is None:
            return None
        v = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm else None

    def _near(self, matrix: Optional[np.ndarray], vector: Any) -> np.ndarray:
        """Calibrated similarity of ``vector`` to each row of ``matrix`` (empty if either is missing)."""
        if matrix is None:
            return np.zeros(0, dtype=np.float32)
        unit = self._unit(vector)
        if unit is None:
            return np.zeros(0, dtype=np.float32)
        cosines = matrix @ unit
        return np.array([calibrate(float(c)) for c in cosines], dtype=np.float32)

    def rejected_for(self, key: str, vector: Any = None, text: Optional[str] = None) -> Set[str]:
        """
        Keys of the matches that must not be offered for this requirement.

        ``text`` is the requirement's wording; with it, a verdict is only inherited from a
        near-identical requirement that agrees on every number and meaning-flipping word.
        """
        rejected = set(self._rejected_by_key.get(key, ()))
        sims = self._near(self._rejected_matrix, vector)
        for index in np.nonzero(sims >= self.inherit_similarity)[0]:
            verdict = self._rejected_vectors[int(index)]
            if text is None or same_facts(text, verdict["requirement_text"]):
                rejected.add(verdict["matched_key"])
        # A reviewer confirming this exact pair outranks a rejection inherited from a lookalike.
        for v in self._confirmed_by_key.get(key, ()):
            rejected.discard(v["matched_key"])
        return rejected

    def confirmed_for(self, key: str, vector: Any = None,
                      text: Optional[str] = None) -> Optional[Confirmed]:
        """
        The confirmed match to give this requirement, if a reviewer has confirmed one.

        ``text`` is the requirement's wording; with it, a confirmation is only inherited from a
        near-identical requirement that agrees on every number and meaning-flipping word.
        """
        exact = self._confirmed_by_key.get(key)
        if exact:
            return Confirmed(exact[0], KIND_CONFIRMED, 1.0)

        sims = self._near(self._confirmed_matrix, vector)
        if sims.size == 0:
            return None
        blocked = self._rejected_by_key.get(key, set())          # this requirement's own rejections
        order = np.argsort(-sims)
        for index in order:
            if sims[index] < self.inherit_similarity:
                break
            verdict = self._confirmed_vectors[int(index)]
            if text is not None and not same_facts(text, verdict["requirement_text"]):
                continue
            if verdict["matched_key"] not in blocked:
                return Confirmed(verdict, KIND_LEARNED, float(sims[index]))
        return None

    # ---------------------------------------------------------------- #
    def learned_threshold(self, base: float) -> Optional[Dict[str, Any]]:
        """
        Where reviewers' verdicts say the historical accept threshold belongs, or None.

        Uses the historical matches that have a verdict. Of the candidate thresholds (the scores
        seen), the lowest is chosen at which the matches scoring at least that much were judged
        correct ``FEEDBACK_TARGET_PRECISION`` of the time, with at least
        ``FEEDBACK_MIN_SUPPORT`` of them behind it. The result is held within
        ``FEEDBACK_MAX_DROP`` below and ``FEEDBACK_MAX_RISE`` above the configured threshold, so a
        run of unlucky clicks cannot swing it far. None until there are enough verdicts of both
        kinds: ``FEEDBACK_MIN_LABELS`` in all, and some of each.

        Caveat: reviewers can only judge matches the system showed them, so verdicts cover scores
        at and above the current threshold. Evidence can raise the line but never lower it.
        """
        from config import (FEEDBACK_MAX_DROP, FEEDBACK_MAX_RISE, FEEDBACK_MIN_LABELS,
                            FEEDBACK_MIN_SUPPORT, FEEDBACK_TARGET_PRECISION)
        from utils.matching_service import score_for_display

        labelled = [(score_for_display(v["similarity"]), v["verdict"] == CORRECT)
                    for v in self.verdicts
                    if v["layer"] == LAYER_HISTORICAL and v.get("similarity") is not None]
        correct = sum(1 for _, ok in labelled if ok)
        incorrect = len(labelled) - correct
        if len(labelled) < FEEDBACK_MIN_LABELS or correct < 5 or incorrect < 5:
            return None

        scores = sorted({score for score, _ in labelled})
        chosen = None
        for candidate in scores:
            above = [ok for score, ok in labelled if score >= candidate]
            if len(above) >= FEEDBACK_MIN_SUPPORT and sum(above) / len(above) >= FEEDBACK_TARGET_PRECISION:
                chosen = candidate
                break
        if chosen is None:
            # Nothing reviewers saw was reliable enough: the strictest permitted line.
            chosen = base + FEEDBACK_MAX_RISE
        value = round(min(max(chosen, base - FEEDBACK_MAX_DROP), base + FEEDBACK_MAX_RISE), 2)
        return {"value": value, "base": base, "labels": len(labelled),
                "correct": correct, "incorrect": incorrect,
                "target_precision": FEEDBACK_TARGET_PRECISION}

    def summary(self, base_threshold: float) -> Dict[str, Any]:
        """Counts for the screen: what reviewers have taught it so far."""
        learned = self.learned_threshold(base_threshold)
        return {
            "total": len(self.verdicts),
            "correct": len(self._confirmed),
            "incorrect": len(self._rejected),
            "base_threshold": base_threshold,
            "learned_threshold": learned,
            "threshold_in_use": learned["value"] if learned else base_threshold,
        }
