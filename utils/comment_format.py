"""
Turning stored comment data into something readable.

Comments reach the database in several shapes - the structured
``{"count": N, "comments": [...]}`` JSON written by
``add_requirements_with_individual_comments``, a bare list, a single dict, and
the ``str(list_of_dicts)`` the legacy save path produced. This module reads all
of them. It has no UI or database dependency, so the API and the workers can share it.
"""

import json
import re
from typing import Any, Dict, List

# How many comments are shown inline in a results table before "+N more".
MAX_INLINE_COMMENTS = 3


def _pictures(comment: Dict[str, Any]) -> Dict[str, Any]:
    """The pictures a comment has, when it has any (utils/document_pictures.py)."""
    if not isinstance(comment.get('pictures'), list):
        return {}
    return {'pictures': comment['pictures'], 'from_picture': bool(comment.get('from_picture'))}


def extract_clean_comments(comments_data: Any) -> List[Dict[str, Any]]:
    """
    Extract clean, readable comments from any of the stored formats.

    Returns a list of dicts with ``text`` and ``author`` keys, plus ``type``,
    ``pictures`` and ``from_picture`` where the source recorded them. Never raises: unreadable data degrades to a
    truncated raw string, or an empty list when there is nothing substantial.
    """
    clean_comments: List[Dict[str, Any]] = []

    if not comments_data:
        return clean_comments

    try:
        # String input is usually JSON.
        if isinstance(comments_data, str):
            try:
                parsed_comments = json.loads(comments_data)
            except json.JSONDecodeError:
                # Malformed JSON (e.g. a Python repr): pull the fields out by regex.
                comment_matches = re.findall(r'"comment_text"\s*:\s*"([^"]*)"', comments_data)
                author_matches = re.findall(r'"author"\s*:\s*"([^"]*)"', comments_data)

                for i, comment_text in enumerate(comment_matches):
                    author = author_matches[i] if i < len(author_matches) else "Unknown"
                    clean_comments.append({'text': comment_text, 'author': author})
                return clean_comments
        else:
            parsed_comments = comments_data

        if isinstance(parsed_comments, dict):
            if 'comments' in parsed_comments:
                # Structured format: {"count": N, "comments": [...]}
                for comment in parsed_comments.get('comments', []):
                    if isinstance(comment, dict):
                        clean_comments.append({
                            'text': comment.get('comment_text', comment.get('text', 'No comment text')),
                            'author': comment.get('author', 'Unknown'),
                            'type': comment.get('comment_type', 'response'),
                            **_pictures(comment),
                        })
            else:
                # A single comment dictionary.
                clean_comments.append({
                    'text': parsed_comments.get('comment_text', parsed_comments.get('text', 'No comment text')),
                    'author': parsed_comments.get('author', 'Unknown'),
                })

        elif isinstance(parsed_comments, list):
            for comment in parsed_comments:
                if isinstance(comment, dict):
                    clean_comments.append({
                        'text': comment.get('comment_text', comment.get('text', 'No comment text')),
                        'author': comment.get('author', 'Unknown'),
                        'type': comment.get('comment_type', 'response'),
                    })
                elif isinstance(comment, str):
                    clean_comments.append({'text': comment, 'author': 'Unknown'})

    except Exception:
        # Last resort: keep whatever readable text there is.
        text_content = str(comments_data)
        if len(text_content) > 20:
            clean_comments.append({
                'text': text_content[:200] + "..." if len(text_content) > 200 else text_content,
                'author': 'Unknown',
            })

    return clean_comments


def format_comments_inline(comments_data: Any, limit: int = MAX_INLINE_COMMENTS) -> str:
    """
    One-line summary of a requirement's comments for a results table.

    ``[author] text`` for up to ``limit`` comments, joined by `` | ``, followed
    by ``... (+N more)`` when there are more. Returns an empty string when the
    requirement has no comment data at all, and ``"No comments"`` when data
    exists but nothing in it is readable.
    """
    if not comments_data:
        return ""

    try:
        clean_comments = extract_clean_comments(comments_data)
        if not clean_comments:
            return "No comments"

        parts = []
        for comment in clean_comments[:limit]:
            text = comment.get('text', '')
            author = comment.get('author', 'Unknown')
            if text:
                parts.append(f"[{author}] {text}")

        summary = " | ".join(parts)
        if len(clean_comments) > limit:
            summary += f" ... (+{len(clean_comments) - limit} more)"
        return summary
    except Exception as e:
        return f"Error parsing: {str(e)[:50]}"
