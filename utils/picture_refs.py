"""
Where to find the pictures behind a text, for the pages to show.

A requirement or comment stores the keys of its pictures (utils/document_pictures.py). A page also
needs to know whose document they are in: a match shows pictures from somebody else's file. That
is a reference: ``{document_id, keys, read}``, where ``read`` says the text itself was read from
them and has to be checked. No model and no picture library, so the API can use it.
"""

import logging
from typing import Any, Dict, Iterable, List, Optional

from utils.comment_format import MAX_INLINE_COMMENTS, extract_clean_comments

logger = logging.getLogger(__name__)


def picture_ref(document_id: Optional[int], *records: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One reference to all the pictures of these requirements or comments, or None."""
    keys = list(dict.fromkeys(key for record in records for key in record.get('pictures') or []))
    if not keys or document_id is None:
        return None
    return {'document_id': document_id, 'keys': keys,
            'read': any(record.get('from_picture') for record in records)}


def add_match_pictures(rows: Iterable[Any], requirements: List[Dict[str, Any]], document_id: int,
                       repository) -> None:
    """
    Give each match row the pictures behind its requirement, its match and the match's comments.
    Whatever decided the match, so one a reviewer confirmed has them too. Not being able to look
    them up leaves the rows as they are.
    """
    rows = list(rows)
    own = {r['id']: picture_ref(document_id, r) for r in requirements}
    for row in rows:
        row.requirement_picture = own.get(row.requirement_id)
    history = [row for row in rows if row.layer == 'historical']
    if not history:
        return
    try:
        found = repository.get_pictures(
            sorted({(row.match_source, row.matched_requirement) for row in history}))
    except Exception:  # noqa: BLE001 - see above
        logger.warning("The pictures of the matches could not be looked up", exc_info=True)
        return
    for row in history:
        match = found.get((row.match_source, row.matched_requirement))
        if match:
            row.matched_picture = picture_ref(match['document_id'], match)
            row.comment_picture = picture_ref(
                match['document_id'],
                *extract_clean_comments(match['comments'])[:MAX_INLINE_COMMENTS])
