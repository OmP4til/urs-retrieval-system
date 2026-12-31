"""
Read-only access to the stored requirements, without loading any model.

``PostgresVectorStoreGemini`` loads the embedding model in its constructor,
which is right for the workers but far too heavy for an API process that only
lists documents and returns rows. This module runs the plain SQL the API needs.

Document identity
-----------------
The ``requirements`` table has no document table; a document is a distinct
``document_name``. Until the schema grows a real documents table, a document's
id is the smallest ``requirements.id`` among its rows - the same ``id`` that
``PostgresVectorStoreGemini.get_all_documents`` already reports. It is stable
for as long as the document's first row exists. Lookups are by exact name, never
``LIKE``, so one document's name cannot match another's.
"""

from typing import Any, Dict, List, Optional, Tuple

from utils.database import Database, requirements_db


class RequirementsRepository:
    def __init__(self, database: Database = requirements_db):
        """``database`` has a ``run(work)`` like ``utils.database.Database``; tests pass a fake."""
        self._database = database

    def _query(self, sql: str, params: tuple = ()) -> List[tuple]:
        return self._database.run(lambda conn: conn.execute(sql, params).fetchall())

    # ------------------------------------------------------------------ #
    def check_connection(self) -> bool:
        return self._database.answers()

    def list_documents(self) -> List[Dict[str, Any]]:
        """Every document with its requirement count, newest first."""
        rows = self._query("""
            SELECT MIN(id), document_name, COUNT(*)
            FROM requirements
            GROUP BY document_name
            ORDER BY MIN(id) DESC
        """)
        return [{'id': r[0], 'name': r[1], 'requirement_count': r[2]} for r in rows]

    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """The document whose id (smallest row id) is ``document_id``, or None."""
        rows = self._query("""
            SELECT MIN(id), document_name, COUNT(*)
            FROM requirements
            GROUP BY document_name
            HAVING MIN(id) = %s
        """, (document_id,))
        if not rows:
            return None
        return {'id': rows[0][0], 'name': rows[0][1], 'requirement_count': rows[0][2]}

    def get_document_by_name(self, document_name: str) -> Optional[Dict[str, Any]]:
        """The stored document with exactly this name, or None."""
        rows = self._query("""
            SELECT MIN(id), document_name, COUNT(*)
            FROM requirements
            WHERE document_name = %s
            GROUP BY document_name
        """, (document_name,))
        if not rows:
            return None
        return {'id': rows[0][0], 'name': rows[0][1], 'requirement_count': rows[0][2]}

    def get_requirement_document(self, requirement_id: int) -> Optional[str]:
        """The name of the document a requirement row belongs to, or None if there is no such row."""
        rows = self._query("SELECT document_name FROM requirements WHERE id = %s", (requirement_id,))
        return rows[0][0] if rows else None

    def get_requirement_texts_and_vectors(self, requirement_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """
        ``{id: {text, document_name, vector}}`` for these rows. The vector is the stored embedding,
        read as plain numbers: nothing is embedded, so the API can call this.
        """
        if not requirement_ids:
            return {}
        rows = self._query(
            "SELECT id, requirement, document_name, embedding::text FROM requirements "
            "WHERE id = ANY(%s)", (list(requirement_ids),))
        return {row[0]: {'text': row[1], 'document_name': row[2],
                         'vector': [float(x) for x in row[3][1:-1].split(',')] if row[3] else None}
                for row in rows}

    def get_requirements(self, document_name: str, only_commented: bool = False,
                         limit: Optional[int] = None, offset: int = 0) -> List[Dict[str, Any]]:
        """A document's requirements in stored order, matched on the exact name."""
        sql = ("SELECT id, requirement, comments, metadata, extraction_type "
               "FROM requirements WHERE document_name = %s")
        params: List[Any] = [document_name]
        if only_commented:
            sql += " AND comments IS NOT NULL AND comments <> ''"
        sql += " ORDER BY id"
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params += [limit, offset]
        elif offset:
            sql += " OFFSET %s"
            params.append(offset)

        out = []
        for row in self._query(sql, tuple(params)):
            metadata = row[3] or {}
            out.append({
                'id': row[0],
                'requirement': row[1],
                'comments': row[2],
                'category': metadata.get('category', 'Unknown'),
                'priority': metadata.get('priority', 'Unknown'),
                'extraction_type': row[4],
                'pictures': metadata.get('pictures') or [],
                'from_picture': bool(metadata.get('from_picture')),
            })
        return out

    def get_pictures(self, wanted: List[Tuple[str, str]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """
        For these ``(document name, requirement text)``: ``{document_id, pictures, from_picture,
        comments}`` of those that have a picture, in the requirement or in a comment on it.
        """
        if not wanted:
            return {}
        rows = self._query("""
            SELECT r.document_name, r.requirement, r.metadata, r.comments,
                   (SELECT MIN(d.id) FROM requirements d WHERE d.document_name = r.document_name)
            FROM requirements r
            JOIN unnest(%s::text[], %s::text[]) AS w(document_name, requirement)
              ON r.document_name = w.document_name AND r.requirement = w.requirement
            WHERE r.metadata->'pictures' IS NOT NULL OR r.comments LIKE %s
        """, ([name for name, _ in wanted], [text for _, text in wanted], '%"pictures"%'))
        return {(row[0], row[1]): {'document_id': row[4], 'comments': row[3],
                                   'pictures': (row[2] or {}).get('pictures') or [],
                                   'from_picture': bool((row[2] or {}).get('from_picture'))}
                for row in rows}
