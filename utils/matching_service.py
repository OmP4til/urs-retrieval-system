"""
Requirement matching, independent of any UI.

Takes a document's extracted requirements and decides, for each one, whether it
is already answered:

    Layer 1  Master Database  (curated Excel workbook)   -> Deviation List
    Layer 2  Historical store (PostgreSQL + pgvector)    -> Historical Matches
    neither                                              -> No Match

Layer 1 wins outright: the master database is the authoritative source, so a
requirement it answers never reaches Layer 2. Every requirement therefore lands
in exactly one table and the three counts always sum to the total.

This module deliberately imports no UI, no model and no database driver. The
master database and the vector store are passed in, which is what lets the
Streamlit app, a future API worker and the unit tests all share one
implementation.
"""

from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Dict, List, Optional

from utils.comment_format import format_comments_inline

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
    # None when the requirements did not come from the database (the Streamlit upload path).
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

    def to_display_dict(self) -> Dict[str, Any]:
        """
        The column names the Streamlit tables and CSV exports have always used,
        so the UI code that renders them does not change.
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
        return {
            'counts': self.counts(),
            'deviation': [asdict(r) for r in self.deviation],
            'historical': [asdict(r) for r in self.historical],
            'no_match': [asdict(r) for r in self.no_match],
        }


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


def match_requirements(requirements: List[Dict[str, Any]],
                       document_name: str,
                       master_db=None,
                       vectorstore=None,
                       *,
                       master_threshold: Optional[float] = None,
                       search_threshold: Optional[float] = None,
                       historical_threshold: Optional[float] = None,
                       top_k: int = 3,
                       progress: Optional[ProgressCallback] = None) -> MatchReport:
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

    One failing requirement never aborts the run: it becomes a row carrying an
    ``error`` and is listed under No Match.
    """
    if master_threshold is None or search_threshold is None or historical_threshold is None:
        from config import (MASTER_DB_THRESHOLD, POSTGRES_SEARCH_THRESHOLD,
                            HISTORICAL_MATCH_THRESHOLD)
        master_threshold = MASTER_DB_THRESHOLD if master_threshold is None else master_threshold
        search_threshold = POSTGRES_SEARCH_THRESHOLD if search_threshold is None else search_threshold
        historical_threshold = (HISTORICAL_MATCH_THRESHOLD
                                if historical_threshold is None else historical_threshold)

    total = len(requirements)
    rows = [_row_for(req) for req in requirements]
    answered_by_master = [False] * total

    # ---- Layer 1: master database -------------------------------------- #
    if master_db is not None:
        for i, req in enumerate(requirements):
            try:
                match = master_db.search_requirement(req['text'], threshold=master_threshold)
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
                answered_by_master[i] = True
            if progress:
                progress("master", i + 1, total)

    # ---- Layer 2: historical store ------------------------------------- #
    # Only requirements the master database did not answer. Searching for the
    # rest as well would put one requirement in two tables.
    pending = [i for i in range(total) if not answered_by_master[i] and not rows[i].error]
    for done, i in enumerate(pending, start=1):
        row = rows[i]
        if vectorstore is not None:
            try:
                results = vectorstore.search_similar_requirements(
                    query=requirements[i]['text'],
                    top_k=top_k,
                    threshold=search_threshold,
                    exclude_document=document_name,
                )

                best, best_score = None, 0.0
                for result in results or []:
                    score = result.get('similarity_score', 0)
                    if score > best_score:
                        best, best_score = result, score

                if best is not None and best_score >= search_threshold:
                    row.layer = LAYER_HISTORICAL
                    row.matched_requirement = best['requirement']
                    row.match_source = best.get('document_name', 'Unknown')
                    # Comments come from the matched row itself. (The Streamlit
                    # app used to re-find it by text across every stored
                    # requirement, which could pick another document's copy of
                    # the same sentence.)
                    row.comments = format_comments_inline(best.get('comments')) or 'No comments'
                    row.similarity = float(best_score)
                    row.match_type = 'semantic'
                    row.accepted = score_for_display(best_score) >= historical_threshold
            except Exception as e:
                row.error = str(e)
        if progress:
            progress("historical", done, len(pending))

    return MatchReport(rows=rows)
