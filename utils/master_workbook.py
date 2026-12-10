"""
Reading the master database workbook, with no model involved.

``MasterDatabase`` (utils/master_database.py) loads the embedding model in its
constructor, which is right for matching and far too heavy for an API process that only
wants to say how many rows the workbook has. This module holds the one place that knows
how to read the workbook, so the matcher and the API cannot disagree about what counts
as a requirement.

Importing it pulls in pandas but nothing from the model stack.
"""

import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

SHEET = "Master_DB"

# How the workbook's own headings are named inside the code.
_RENAMES = {"Point": "requirement", "Comment": "response", "Deviation Number": "deviation_id"}


def load_master_dataframe(excel_path) -> pd.DataFrame:
    """
    The workbook's requirement/response rows: headings tidied, blank requirements
    dropped, text stripped. Raises if the file or sheet cannot be read.
    """
    df = pd.read_excel(excel_path, sheet_name=SHEET)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={old: new for old, new in _RENAMES.items() if old in df.columns})

    df = df[df["requirement"].notna()]
    df = df[df["requirement"].str.strip() != ""].copy()
    df["requirement"] = df["requirement"].str.strip()
    df["response"] = df["response"].fillna("").str.strip()
    return df


def statistics_of(df: Optional[pd.DataFrame]) -> Dict[str, int]:
    """Row counts for a loaded workbook (all zero for an empty or missing one)."""
    if df is None or df.empty:
        return {"total_requirements": 0, "requirements_with_responses": 0,
                "requirements_without_responses": 0, "unique_deviation_ids": 0}
    return {
        "total_requirements": len(df),
        "requirements_with_responses": int((df["response"] != "").sum()),
        "requirements_without_responses": int((df["response"] == "").sum()),
        "unique_deviation_ids": int(df["deviation_id"].nunique()) if "deviation_id" in df.columns else 0,
    }


_cache: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def read_master_statistics(excel_path) -> Dict[str, Any]:
    """
    Statistics for the workbook at ``excel_path``, plus ``available``.

    ``available`` is False when the file is missing or unreadable (the counts are then
    zero); the caller decides how to say so. Results are cached against the file's size and
    modification time, so editing the workbook is noticed and polling is cheap.
    """
    path = Path(excel_path)
    try:
        stat = path.stat()
    except OSError:
        return {"available": False, **statistics_of(None)}

    fingerprint = (stat.st_size, stat.st_mtime_ns)
    key = str(path.resolve())
    with _cache_lock:
        cached = _cache.get(key)
        if cached and cached[0] == fingerprint:
            return dict(cached[1])

    try:
        result: Dict[str, Any] = {"available": True, **statistics_of(load_master_dataframe(path))}
    except Exception:
        return {"available": False, **statistics_of(None)}      # not cached: it may be mid-save

    with _cache_lock:
        _cache[key] = (fingerprint, result)
    return dict(result)


def clear_statistics_cache() -> None:
    """Forget cached results (tests only)."""
    with _cache_lock:
        _cache.clear()
