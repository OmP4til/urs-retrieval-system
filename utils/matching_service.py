"""
Requirement matching, independent of any UI.

Takes a document's extracted requirements and decides, for each one, whether it
is already answered:

    Layer 1  Master Database  (curated Excel workbook)   -> Deviation List
    Layer 2  Historical store (PostgreSQL + pgvector)    -> Historical Matches
    neither                                              -> No Match

Layer 1 wins over Layer 2: the master database is the authoritative source, so a
requirement it answers never reaches the general history. Every requirement lands
in exactly one table and the three counts always sum to the total.

One thing comes before the master database: what was already said to the same
customer. When a document's customer is known, a good match with a comment in that
customer's earlier documents is used first, because Glatt may offer one customer
something it would not offer another. A good match there with no comment comes
after the master database but before anyone else's history.

This module deliberately imports no UI, no model and no database driver. The
master database and the vector store are passed in, which is what lets the
API workers and the unit tests share one implementation.
"""

import logging
from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Dict, List, Optional

from utils.comment_format import extract_clean_comments, format_comments_inline
from utils.feedback import KIND_CONFIRMED, requirement_key

logger = logging.getLogger(__name__)

LAYER_MASTER = "master"
LAYER_HISTORICAL = "historical"
LAYER_NONE = "none"

# Called as progress(stage, done, total); stage is "master" or "historical".
ProgressCallback = Callable[[str, int, int], None]


def score_for_display(similarity: float) -> float:
    """
    A similarity as the user sees it: rounded to two decimals.

    The historical threshold is applied to this rounded value, not the raw one,
    so a requirement scoring 0.597 is displayed as 0.60 and is accepted at a
    0.60 threshold. Judging by the number on screen keeps the tables consistent
    with what a reviewer reads.
    """
    return float(f"{similarity:.2f}")


@dataclass
class MatchRow:
    """One requirement and the outcome of matching it."""
    requirement: str
    # The stored requirement's row id, so a reviewer's response can be saved against it.
    # None when the requirements did not come from the database.
    requirement_id: Optional[int] = None
    category: str = "Unknown"
    priority: str = "Unknown"

    # Which source produced the candidate, and whether it cleared the bar.
    layer: str = LAYER_NONE
    accepted: bool = False

    matched_requirement: str = ""
    match_source: str = "-"
    comments: str = "-"        # master response, or the matched row's comments
    similarity: float = 0.0
    match_type: str = "-"
    deviation_id: Optional[str] = None
    error: Optional[str] = None
    # Set when a reviewer's earlier verdict decided this row: "confirmed" (this very requirement
    # and match were confirmed) or "learned" (a near-identical requirement was).
    feedback: Optional[str] = None
    # Whose document a historical match came from, when that is known, and whether it is the
    # same customer as the document being matched or about the same kind of machine.
    match_customer: Optional[str] = None
    same_customer: bool = False
    same_machine: bool = False
    # The pictures behind the three texts, filled in afterwards (utils/picture_refs.py).
    requirement_picture: Optional[Dict[str, Any]] = None
    matched_picture: Optional[Dict[str, Any]] = None
    comment_picture: Optional[Dict[str, Any]] = None

    def to_display_dict(self) -> Dict[str, Any]:
        """
        The column names the result tables and CSV exports use, so the web app
        renders them without translating.
        """
        if self.error:
            return {
                'URS Requirement': self.requirement,
                'Category': self.category,
                'Priority': self.priority,
                'Matched Requirement': f'Search error: {self.error[:50]}',
                'Match Source': 'Error',
                'Historical Comments': '-',
                'Similarity Score': '0.00',
                'Has Match': 'Error',
                'Match Type': '-',
            }

        has_match = {
            LAYER_MASTER: 'Yes - Master DB',
            LAYER_HISTORICAL: 'Yes - PostgreSQL',
            LAYER_NONE: 'No',
        }[self.layer]

        return {
            'URS Requirement': self.requirement,
            'Category': self.category,
            'Priority': self.priority,
            'Matched Requirement': (self.matched_requirement
                                    if self.layer != LAYER_NONE
                                    else 'No historical match found'),
            'Match Source': self.match_source,
            'Historical Comments': self.comments,
            'Similarity Score': f"{self.similarity:.2f}",
            'Has Match': has_match,
            'Match Type': self.match_type,
        }


@dataclass
class MatchReport:
    """The outcome of matching a whole document."""
    rows: List[MatchRow] = field(default_factory=list)
    # How reviewers' verdicts shaped this run; empty when none were consulted.
    learning: Dict[str, Any] = field(default_factory=dict)
    # Whose earlier work was looked at first; empty when the document has no profile.
    preference: Dict[str, Any] = field(default_factory=dict)

    @property
    def deviation(self) -> List[MatchRow]:
        return [r for r in self.rows if r.layer == LAYER_MASTER and not r.error]

    @property
    def historical(self) -> List[MatchRow]:
        return [r for r in self.rows
                if r.layer == LAYER_HISTORICAL and r.accepted and not r.error]

    @property
    def no_match(self) -> List[MatchRow]:
        """
        Everything that is neither a deviation nor an accepted historical match,
        including weak candidates and requirements whose search failed - an error
        is shown, never silently dropped.
        """
        dev = {id(r) for r in self.deviation}
        hist = {id(r) for r in self.historical}
        return [r for r in self.rows if id(r) not in dev and id(r) not in hist]

    @property
    def total(self) -> int:
        return len(self.rows)

    def counts(self) -> Dict[str, int]:
        return {
            'total': self.total,
            'deviation': len(self.deviation),
            'historical': len(self.historical),
            'no_match': len(self.no_match),
        }

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready form, the shape an API would return."""
        out = {
            'counts': self.counts(),
            'deviation': [asdict(r) for r in self.deviation],
            'historical': [asdict(r) for r in self.historical],
            'no_match': [asdict(r) for r in self.no_match],
        }
        if self.learning:
            out['learning'] = self.learning
        if self.preference:
            out['preference'] = self.preference
        return out


def count_other_documents_requirements(vectorstore, document_name: str) -> int:
    """Requirements stored for every document except ``document_name``."""
    return sum(doc['requirement_count']
               for doc in vectorstore.get_all_documents()
               if doc['filename'] != document_name)


def _row_for(req: Dict[str, Any]) -> MatchRow:
    return MatchRow(
        requirement=req['text'],
        requirement_id=req.get('id'),
        category=req.get('category', 'Unknown'),
        priority=req.get('priority', 'Unknown'),
    )


def _best(results, excluded):
    """The highest scoring candidate a reviewer has not rejected, or None."""
    best = None
    for result in results or []:
        if excluded and requirement_key(result.get('requirement')) in excluded:
            continue
        if best is None or result.get('similarity_score', 0) > best.get('similarity_score', 0):
            best = result
    return best


def _was_answered(candidate) -> bool:
    """Whether anything readable was said about a stored requirement."""
    return any(c.get('text', '').strip() for c in extract_clean_comments(candidate.get('comments')))


def _preferred_candidates(vectorstore, documents, requirements, vectors, excluded, wanted,
                          document_name, minimum) -> Dict[int, Dict[str, Any]]:
    """
    For each requirement in ``wanted``, a match in ``documents`` scoring at least ``minimum``:
    the best one something was said about, or failing that the best one.
    """
    if vectorstore is None or not documents or not wanted:
        return {}
    extra = min(max(len(excluded[i]) for i in wanted), 20)
    options = dict(top_k=5 + extra, threshold=minimum - 0.005, only_documents=documents,
                   exclude_document=document_name)
    try:
        if all(vectors[i] is not None for i in wanted) and hasattr(vectorstore, 'search_by_vectors'):
            found = vectorstore.search_by_vectors([vectors[i] for i in wanted], **options)
        else:
            found = [vectorstore.search_similar_requirements(
                query=requirements[i]['text'], **options) for i in wanted]
    except Exception:
        logger.warning("The preferred documents could not be searched", exc_info=True)
        return {}

    chosen = {}
    for i, results in zip(wanted, found):
        commented = [r for r in results or [] if _was_answered(r)]
        best = _best(commented, excluded[i])
        if best is None or score_for_display(best['similarity_score']) < minimum:
            best = _best(results, excluded[i])
        if best is not None and score_for_display(best['similarity_score']) >= minimum:
            chosen[i] = best
    return chosen


def _use_history(row: MatchRow, candidate: Dict[str, Any], accept_at: float) -> None:
    row.layer = LAYER_HISTORICAL
    row.matched_requirement = candidate['requirement']
    row.match_source = candidate.get('document_name', 'Unknown')
    # Comments come from the matched row itself. (An earlier version re-found it by text
    # across every stored requirement, which could pick another document's copy of the
    # same sentence.)
    row.comments = format_comments_inline(candidate.get('comments')) or 'No comments'
    row.similarity = float(candidate.get('similarity_score', 0))
    row.match_type = 'semantic'
    row.accepted = score_for_display(row.similarity) >= accept_at


def _label_sources(rows: List[MatchRow], preference: Dict[str, Any]) -> None:
    """Say whose document each historical match came from."""
    customers = preference['customers_by_document']
    same_customer = set(preference['customer_documents'])
    same_machine = set(preference['machine_documents'])
    for row in rows:
        if row.layer == LAYER_HISTORICAL:
            row.match_customer = customers.get(row.match_source)
            row.same_customer = row.match_source in same_customer
            row.same_machine = row.match_source in same_machine


def match_requirements(requirements: List[Dict[str, Any]],
                       document_name: str,
                       master_db=None,
                       vectorstore=None,
                       *,
                       master_threshold: Optional[float] = None,
                       search_threshold: Optional[float] = None,
                       historical_threshold: Optional[float] = None,
                       top_k: int = 3,
                       progress: Optional[ProgressCallback] = None,
                       embeddings: Optional[Dict[Any, Any]] = None,
                       feedback=None,
                       preference: Optional[Dict[str, Any]] = None,
                       preferred_threshold: Optional[float] = None) -> MatchReport:
    """
    Match every requirement against the master database, then the history.

    Args:
        requirements: dicts with at least ``text``; ``category`` and ``priority``
            are carried through when present.
        document_name: the document being matched. Its own stored rows are
            excluded from the historical search, in SQL and before the top-k
            cut, so a document already in the library cannot match itself.
        master_db: object with ``search_requirement(text, threshold=...)``, or
            None to skip Layer 1.
        vectorstore: object with ``search_similar_requirements(...)``, or None
            to skip Layer 2.
        master_threshold / search_threshold / historical_threshold: default to
            the values in config.py.
        top_k: historical candidates retrieved per requirement.
        progress: optional ``progress(stage, done, total)`` callback.
        embeddings: optional ``{requirement id: vector}`` for requirements that are already
            stored, which have been embedded already. With them, matching makes no model
            call at all: the master database scores from the vector, and the history is
            searched for all of them over one connection. Without them (or for a
            requirement with no entry) each requirement is embedded as it is matched,
            which is the slow path - about 0.5 s a requirement on a CPU.
        feedback: optional ``FeedbackMemory`` of reviewers' verdicts (utils/feedback.py). A match a
            reviewer confirmed is used as it was confirmed, a match marked incorrect is not offered
            again, near-identical requirements inherit both, and - unless ``historical_threshold``
            is given - the historical accept threshold is the one the verdicts support.
        preference: optional ``preference_for(...)`` from utils/document_profiles.py. A match of
            at least ``preferred_threshold`` in the same customer's documents is used ahead of
            any better score elsewhere, and ahead of the master database too if something was
            said about it. After those, a commented one about the same kind of machine.

    One failing requirement never aborts the run: it becomes a row carrying an
    ``error`` and is listed under No Match.
    """
    explicit_historical = historical_threshold is not None
    if master_threshold is None or search_threshold is None or historical_threshold is None:
        from config import (MASTER_DB_THRESHOLD, POSTGRES_SEARCH_THRESHOLD,
                            HISTORICAL_MATCH_THRESHOLD)
        master_threshold = MASTER_DB_THRESHOLD if master_threshold is None else master_threshold
        search_threshold = POSTGRES_SEARCH_THRESHOLD if search_threshold is None else search_threshold
        historical_threshold = (HISTORICAL_MATCH_THRESHOLD
                                if historical_threshold is None else historical_threshold)

    # What reviewers have taught it, if anything was passed in.
    learning: Dict[str, Any] = {}
    if feedback is not None:
        base_threshold = historical_threshold
        learned = None
        if not explicit_historical:
            from config import FEEDBACK_LEARN_THRESHOLD
            if FEEDBACK_LEARN_THRESHOLD:
                learned = feedback.learned_threshold(base_threshold)
                if learned:
                    historical_threshold = learned['value']
        learning = {'verdicts': len(feedback), 'confirmed': 0, 'inherited': 0,
                    'candidates_excluded': 0,
                    'historical_threshold': {'value': historical_threshold, 'base': base_threshold,
                                             'learned': learned is not None, 'detail': learned}}

    total = len(requirements)
    rows = [_row_for(req) for req in requirements]
    settled = [False] * total        # answered by a reviewer's verdict or by the master database
    keys = [requirement_key(req['text']) for req in requirements]
    vectors = [embeddings.get(req.get('id')) if embeddings else None for req in requirements]

    # ---- Matches a reviewer already confirmed ----------------------------- #
    # Checked first: a person has said this is the answer, so it is not re-decided by a score.
    if feedback is not None:
        for i in range(total):
            hit = feedback.confirmed_for(keys[i], vectors[i], requirements[i]['text'])
            if hit is None:
                continue
            verdict, row = hit.verdict, rows[i]
            row.layer = verdict['layer']
            row.accepted = True
            row.matched_requirement = verdict['matched_text']
            row.match_source = verdict.get('match_source') or '-'
            row.comments = verdict.get('matched_comments') or ('No comments' if row.layer == LAYER_HISTORICAL else '-')
            row.deviation_id = verdict.get('deviation_id')
            row.similarity = float(hit.similarity)
            row.match_type = hit.kind
            row.feedback = hit.kind
            settled[i] = True
            learning['confirmed' if hit.kind == KIND_CONFIRMED else 'inherited'] += 1

    # Matches reviewers rejected, per requirement.
    excluded = [feedback.rejected_for(keys[i], vectors[i], requirements[i]['text'])
                if feedback is not None else set() for i in range(total)]

    # ---- What was already said to this customer ----------------------- #
    same_customer: Dict[int, Dict[str, Any]] = {}
    same_machine: Dict[int, Dict[str, Any]] = {}
    if preference:
        if preferred_threshold is None:
            from config import CUSTOMER_MATCH_THRESHOLD
            preferred_threshold = CUSTOMER_MATCH_THRESHOLD
        minimum = max(preferred_threshold, historical_threshold)
        # A confirmation made for this customer (or for no known one) stands. One made on another
        # customer's document gives way to what this customer was told.
        others = {name for name in preference['customers_by_document']
                  if name not in preference['customer_documents']}
        wanted = [i for i in range(total) if not settled[i] or rows[i].match_source in others]
        same_customer = _preferred_candidates(
            vectorstore, preference['customer_documents'], requirements, vectors, excluded,
            wanted, document_name, minimum)
        for i, candidate in same_customer.items():
            # Something said to this customer comes before every other source. A match with
            # nothing said about it waits: the master database may hold the answer.
            if not _was_answered(candidate):
                continue
            if settled[i]:
                learning['confirmed' if rows[i].feedback == KIND_CONFIRMED else 'inherited'] -= 1
                rows[i] = _row_for(requirements[i])
            _use_history(rows[i], candidate, historical_threshold)
            settled[i] = True

    # ---- Layer 1: master database -------------------------------------- #
    if master_db is not None:
        for i, req in enumerate(requirements):
            if not settled[i]:
                try:
                    options = {}
                    if vectors[i] is not None:
                        options['embedding'] = vectors[i]
                    if excluded[i]:
                        options['exclude_keys'] = excluded[i]
                    match = master_db.search_requirement(
                        req['text'], threshold=master_threshold, **options)
                except Exception as e:
                    rows[i].error = str(e)
                    match = None
                if match:
                    row = rows[i]
                    row.layer = LAYER_MASTER
                    row.accepted = True
                    row.matched_requirement = match['requirement']
                    row.deviation_id = match.get('deviation_id')
                    row.match_source = f"Master DB ({match['deviation_id']})"
                    row.comments = match['response']
                    row.similarity = float(match['similarity'])
                    row.match_type = match['match_type']
                    settled[i] = True
            if progress:
                progress("master", i + 1, total)

    # ---- Layer 2: historical store ------------------------------------- #
    # Only requirements nothing answered yet. Searching for the rest as well would put one
    # requirement in two tables.
    pending = [i for i in range(total) if not settled[i] and not rows[i].error]

    if preference:
        same_machine = _preferred_candidates(
            vectorstore, preference['machine_documents'], requirements, vectors, excluded,
            pending, document_name, minimum)

    # Candidates a reviewer rejected are dropped after the search, so ask for that many extra.
    extra = min(max((len(excluded[i]) for i in pending), default=0), 20)

    # One round trip for all of them when their vectors are known. If that fails, fall back to
    # one search each, so a failure lands on the row it belongs to instead of on the whole run.
    batched = None
    if (vectorstore is not None and embeddings and pending
            and hasattr(vectorstore, 'search_by_vectors')
            and all(requirements[i].get('id') in embeddings for i in pending)):
        try:
            batched = vectorstore.search_by_vectors(
                [embeddings[requirements[i]['id']] for i in pending],
                top_k=top_k + extra, threshold=search_threshold, exclude_document=document_name)
        except Exception:
            batched = None

    for done, i in enumerate(pending, start=1):
        row = rows[i]
        if vectorstore is not None:
            try:
                if batched is not None:
                    results = batched[done - 1]
                else:
                    results = vectorstore.search_similar_requirements(
                        query=requirements[i]['text'],
                        top_k=top_k + len(excluded[i]),
                        threshold=search_threshold,
                        exclude_document=document_name,
                    )

                if excluded[i]:
                    kept = [r for r in results or [] if requirement_key(r.get('requirement')) not in excluded[i]]
                    if len(kept) != len(results or []):
                        learning['candidates_excluded'] += 1
                    results = kept[:top_k]

                best = same_customer.get(i) or same_machine.get(i) or _best(results, ())
                if best is not None and best.get('similarity_score', 0) >= search_threshold:
                    _use_history(row, best, historical_threshold)
            except Exception as e:
                row.error = str(e)
        if progress:
            progress("historical", done, len(pending))

    summary: Dict[str, Any] = {}
    if preference:
        _label_sources(rows, preference)
        summary = {
            'customer': preference['customer'],
            'machine_types': preference['machine_types'],
            'customer_documents': len(preference['customer_documents']),
            'machine_documents': len(preference['machine_documents']),
            'from_customer': sum(1 for r in rows if r.same_customer and r.accepted),
        }
    return MatchReport(rows=rows, learning=learning, preference=summary)
