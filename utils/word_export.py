"""
The customer's Word file with the saved responses in it: what a download would do, the file, and
the pictures in it.

``utils/docx_responses.py`` decides where each response goes. This module gathers what it needs (the
kept file, the requirements, the responses) and remembers recent previews. Reading the file takes
about half a second of processor time and every open results page asks for the preview, so without
that ten people working on one document would keep the API busy with the same answer.
"""

import threading
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from utils import docx_responses, uploads
from utils.docx_pictures import picture_as_png

NOT_KEPT = ("The original Word file was not kept for this document. Upload it again, with "
            "\"Force reprocess\" ticked, to enable this.")

_KEEP_PREVIEWS = 32
_previews: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_lock = threading.Lock()          # also makes people asking for the same preview share one reading


class FileNotKept(Exception):
    """There is no original Word file to write into."""


def _kept_file(services, document: Dict[str, Any]) -> Tuple[str, Any]:
    relative = services.files.get(document['name'])
    if relative:
        try:
            return relative, uploads.resolve_upload(relative, services.uploads_dir)
        except (ValueError, FileNotFoundError):
            pass
    raise FileNotKept(NOT_KEPT)


def picture(services, document: Dict[str, Any], key: str) -> Optional[bytes]:
    """One picture of the kept file as a PNG, or None if it has none with this key. Raises ``FileNotKept``."""
    _, path = _kept_file(services, document)
    return picture_as_png(path.read_bytes(), key)


def _requirements(services, document: Dict[str, Any]) -> list:
    return [{'id': row['id'], 'text': row['requirement']}
            for row in services.repository.get_requirements(document['name'])]


def _responses(services, document: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {row['requirement_id']: row
            for row in services.responses.list_for_document(document['id']) if row['text'].strip()}


def preview(services, document: Dict[str, Any], style: str) -> Dict[str, Any]:
    """What a download would do, without making it. Raises ``FileNotKept``."""
    relative, path = _kept_file(services, document)
    responses = _responses(services, document)
    if not responses:
        return docx_responses.summarise([])                 # nothing to place: no need to read it

    # The kept file gets a new path whenever the document is read again, and a response a new
    # version whenever it is saved, so an entry can never be out of date.
    key = (str(path), style, tuple(sorted((i, r['version']) for i, r in responses.items())))
    with _lock:
        found: Optional[Dict[str, Any]] = _previews.get(key)
        if found is None:
            requirements = _requirements(services, document)
            found = docx_responses.preview(path.read_bytes(), requirements, responses, style)
            texts = {r['id']: r['text'] for r in requirements}
            found['unplaced'] = [{**item, 'text': texts.get(item['requirement_id'], '')[:300]}
                                 for item in found['unplaced']]
            _previews[key] = found
            while len(_previews) > _KEEP_PREVIEWS:
                _previews.popitem(last=False)
        _previews.move_to_end(key)
        return found


def build(services, document: Dict[str, Any], style: str) -> bytes:
    """The Word file with the responses written in. Raises ``FileNotKept``."""
    _, path = _kept_file(services, document)
    content, _ = docx_responses.export(path.read_bytes(), _requirements(services, document),
                                       _responses(services, document), style)
    return content
