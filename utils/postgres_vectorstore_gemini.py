"""
PostgreSQL Vector Store for Gemini Branch - CORRECTED VERSION
Dedicated database connection for Gemini-only extraction and storage
"""

import os
import re
import json
import numpy as np
from typing import List, Dict, Any, Optional
import psycopg2
from psycopg2.extras import Json, execute_values
from dotenv import load_dotenv

from utils.embedding_model import get_embedding_model
from utils.feedback import requirement_key
from utils.similarity import calibrate_from_distance, normalise_for_embedding
from datetime import datetime

load_dotenv()

# Recall/speed knob for the HNSW vector index; see _open_search_cursor.
#
# Measured on 300,000 stored requirements (1,000 documents) against exact brute force: 200 finds
# the exact best match for 99.7% of queries and makes the same found/accepted decision for all of
# them, at about 9 ms a query. Do not raise it past ~300 without re-measuring: at 400 and above
# Postgres judged a full table scan cheaper than the index and queries took 1.2 s each.
HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", "200"))


# get_db_password lives in utils.db_config so the API can use it without importing
# this module, which loads the embedding model. Re-exported here for existing
# callers (scripts import it from this module).
from utils.db_config import get_db_password  # noqa: E402,F401


class PostgresVectorStoreGemini:
    def __init__(self):
        """Initialize connection to urs_gemini database"""
        self.connection_params = {
            'host': os.getenv('POSTGRES_HOST', 'localhost'),
            'port': int(os.getenv('POSTGRES_PORT', '5433')),
            'database': os.getenv('POSTGRES_DB', 'urs_gemini'),
            'user': os.getenv('POSTGRES_USER', 'postgres'),
            'password': get_db_password()
        }
        
        # intfloat/e5-large-v2: 1024-dimension semantic embeddings. The process's one shared
        # copy (utils/embedding_model.py): the semantic matcher uses the same object, rather
        # than each loading 1.3 GB of its own.
        self.model = get_embedding_model()
        print("PostgreSQL vectorstore initialized with intfloat/e5-large-v2 for meaning-based matching")
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self):
        """Test database connection"""
        try:
            conn = psycopg2.connect(**self.connection_params)
            conn.close()
            print("Connected to urs_gemini database successfully")
        except Exception as e:
            print(f"Database connection failed: {e}")
            raise
    
    @staticmethod
    def _requirement_key(text: str) -> str:
        """
        Normalised form used to recognise a requirement already stored.

        The same rule reviewers' verdicts use, which keeps a decimal point: "1.5 bar" and
        "15 bar" are different requirements, and treating them as one dropped the second from
        a document that listed both.
        """
        return requirement_key(text)

    def _existing_requirement_keys(self, cur, document_name: str) -> set:
        """
        Normalised requirement texts already stored for this document.

        Scoped to the document on purpose: the same sentence legitimately
        appears in different URS documents, and cross-document matching depends
        on those copies existing.
        """
        cur.execute("SELECT requirement FROM requirements WHERE document_name = %s",
                    (document_name,))
        return {self._requirement_key(row[0]) for row in cur.fetchall()}

    @staticmethod
    def _said(comments: Optional[str]) -> List[tuple]:
        """What a stored comments column says, to tell whether reading the file again changed it."""
        try:
            found = json.loads(comments)['comments'] if comments else []
            return [(c.get('comment_text'), c.get('author'), c.get('pictures')) for c in found]
        except (ValueError, TypeError, KeyError, AttributeError):
            return [(comments, None, None)]

    def _refresh_stored(self, cur, document_name: str, again: Dict[str, tuple]) -> int:
        """
        Bring the rows already stored for a document up to date with a new reading of its file:
        ``again`` is {requirement key: (comments, picture fields)}. The rows keep their ids, because
        the reviewers' responses are filed under them. Returns how many rows changed.

        A reading that found no comment at all does not clear the stored ones: it is more likely a
        clean copy, or a scan, than a file whose every comment was removed.
        """
        has_comments = any(comments for comments, _ in again.values())
        cur.execute("SELECT id, requirement, comments, metadata FROM requirements "
                    "WHERE document_name = %s", (document_name,))
        changed = 0
        for row_id, text, stored, metadata in cur.fetchall():
            comments, pictures = again.get(self._requirement_key(text), (None, None))
            if pictures is None:
                continue                                    # not in this reading
            if not has_comments or self._said(stored) == self._said(comments):
                comments = stored
            new_pictures = any((metadata or {}).get(k) != v for k, v in pictures.items())
            if comments == stored and not new_pictures:
                continue
            cur.execute("UPDATE requirements SET comments = %s, metadata = %s WHERE id = %s",
                        (comments, Json({**(metadata or {}), **pictures}), row_id))
            changed += 1
        return changed

    # How many texts the model embeds per call. Measured on 8 CPU cores: 8, 16 and 32 are all
    # within 5% of each other (about 17 texts a second, three times one at a time); 64 is slower.
    EMBED_BATCH_SIZE = 32

    @staticmethod
    def _vector_literal(vector) -> str:
        return '[' + ','.join(map(str, np.asarray(vector).tolist())) + ']'

    def _embed_texts(self, cur, texts: List[str]) -> List[str]:
        """
        pgvector literals for ``texts``, in order, at the least cost.

        Embedding is the slow step (about 60 ms a text on CPU even when batched), so:

        * a text already stored, in any document, reuses its stored vector. The vector
          depends only on the text, so this is exact, and URS documents repeat each
          other's standard sentences;
        * the same text twice in one call is embedded once;
        * what is left goes through the model in batches, not one call each (3x faster).

        Symmetric prefix - see ``add_requirements``.
        """
        unique = list(dict.fromkeys(texts))
        known: Dict[str, str] = {}
        if unique:
            cur.execute(
                "SELECT DISTINCT ON (requirement) requirement, embedding::text "
                "FROM requirements WHERE requirement = ANY(%s) AND embedding IS NOT NULL",
                (unique,))
            known = {requirement: vector for requirement, vector in cur.fetchall()}
        missing = [t for t in unique if t not in known]
        if missing:
            encoded = self.model.encode(
                ["query: " + normalise_for_embedding(t) for t in missing],
                batch_size=self.EMBED_BATCH_SIZE, show_progress_bar=False)
            for text, vector in zip(missing, encoded):
                known[text] = self._vector_literal(vector)
        self.last_embed_stats = {'texts': len(texts), 'reused': len(unique) - len(missing),
                                 'embedded': len(missing)}
        return [known[t] for t in texts]

    def add_requirements(self, requirements: List[str], document_name: str,
                        comments: Optional[str] = None,
                        matched_document_name: Optional[str] = None,
                        skip_duplicates: bool = True) -> bool:
        """
        Add requirements to the vector store with enhanced metadata

        Args:
            requirements: List of requirement strings
            document_name: Name of the source document
            comments: Optional comments about the requirements
            matched_document_name: Optional name of matched document
            skip_duplicates: When True (default), requirements already stored for
                this document are not inserted again, so re-processing a document
                adds only genuinely new requirements. Also de-duplicates within
                the incoming batch.

        Returns:
            bool: Success status. Counts land in self.last_add_stats.
        """
        try:
            conn = psycopg2.connect(**self.connection_params)
            cur = conn.cursor()

            seen = self._existing_requirement_keys(cur, document_name) if skip_duplicates else set()
            skipped = 0

            fresh = []
            for req in requirements:
                key = self._requirement_key(req)
                if skip_duplicates and (not key or key in seen):
                    skipped += 1
                    continue
                seen.add(key)
                fresh.append(req)

            # Symmetric prefix: this store is searched requirement-against-
            # requirement, not short-query-against-document. Storing with
            # "passage:" while searching with "query:" cost 0.07 cosine even
            # on identical text - 1.000 became 0.930, which calibrates to
            # 0.72 and fell below the match threshold.
            vectors = self._embed_texts(cur, fresh)

            metadata = Json({
                'source': document_name,
                'extraction_method': 'gemini_holistic',
                'processed_at': str(datetime.now())
            })
            execute_values(cur, """
                INSERT INTO requirements
                (requirement, embedding, metadata, document_name, comments, matched_document_name, extraction_type)
                VALUES %s
            """, [(req, vector, metadata, document_name, comments, matched_document_name, 'holistic')
                  for req, vector in zip(fresh, vectors)],
                template="(%s, %s::vector, %s, %s, %s, %s, %s)", page_size=500)
            added = len(fresh)

            conn.commit()
            cur.close()
            conn.close()

            self.last_add_stats = {'added': added, 'skipped': skipped,
                                   'total': len(requirements)}
            if skipped:
                print(f"[OK] Added {added} new requirements to urs_gemini "
                      f"({skipped} already stored for '{document_name}', skipped)")
            else:
                print(f"[OK] Added {added} requirements to urs_gemini database")
            return True
            
        except Exception as e:
            print(f"ÔØî Error adding requirements: {e}")
            import traceback
            traceback.print_exc()
            return False

    def add_requirements_with_individual_comments(self, requirement_comment_pairs: List[Dict], document_name: str,
                                                matched_document_name: Optional[str] = None,
                                                skip_duplicates: bool = True) -> bool:
        """
        Add requirements with their individually associated comments

        Args:
            requirement_comment_pairs: List of dicts with 'requirement' and 'comments' keys
            document_name: Name of the source document
            matched_document_name: Optional name of matched document
            skip_duplicates: When True (default), requirements already stored for
                this document are not inserted again; their comments are brought up to date.

        Returns:
            bool: Success status. Counts land in self.last_add_stats.
        """
        try:
            conn = psycopg2.connect(**self.connection_params)
            cur = conn.cursor()

            seen = self._existing_requirement_keys(cur, document_name) if skip_duplicates else set()
            skipped = 0

            pending = []          # (text, metadata, comments_json), in document order
            again = {}            # already stored: key -> (comments_json, picture fields)
            stored_before = frozenset(seen)
            for pair in requirement_comment_pairs:
                requirement_obj = pair.get('requirement', {})
                associated_comments = pair.get('comments', [])

                # Extract requirement text
                req_text = requirement_obj.get('text', '')
                if not req_text:
                    print(f"[!] Skipping pair with no text: {pair}")
                    continue

                key = self._requirement_key(req_text)
                known = skip_duplicates and (not key or key in seen)
                if known:
                    skipped += 1
                    if key not in stored_before or key in again:
                        continue
                seen.add(key)

                # Create metadata with requirement details
                metadata = {
                    'source': document_name,
                    'extraction_method': 'gemini_precise_pairing',
                    'processed_at': str(datetime.now()),
                    'category': requirement_obj.get('category', 'general'),
                    'priority': requirement_obj.get('priority', 'medium'),
                    'confidence': float(requirement_obj.get('confidence', 0.8)),  # Convert to Python float
                    'source_context': requirement_obj.get('source_context', '')
                }
                # The pictures it was read from (utils/document_pictures.py).
                for name in ('pictures', 'from_picture'):
                    if name in requirement_obj:
                        metadata[name] = requirement_obj[name]

                # Format individual comments for this specific requirement
                individual_comments = None
                if associated_comments:
                    # Clean comments to remove numpy types and ensure JSON serialization
                    cleaned_comments = []
                    for comment in associated_comments:
                        cleaned_comment = {}
                        for field, value in comment.items():
                            # Convert numpy types to Python native types
                            if hasattr(value, 'item'):  # numpy scalar
                                cleaned_comment[field] = float(value.item())
                            elif isinstance(value, (int, float, str, bool, type(None))) or field == 'pictures':
                                cleaned_comment[field] = value
                            else:
                                cleaned_comment[field] = str(value)
                        cleaned_comments.append(cleaned_comment)

                    comments_data = {
                        'count': len(cleaned_comments),
                        'comments': cleaned_comments,
                        'has_vendor_responses': any(c.get('comment_type') == 'vendor_response' for c in cleaned_comments),
                        'authors': list(set(c.get('author', 'Unknown') for c in cleaned_comments))
                    }
                    individual_comments = json.dumps(comments_data)

                if known:
                    again[key] = individual_comments, {
                        name: metadata[name] for name in ('pictures', 'from_picture') if name in metadata}
                else:
                    pending.append((req_text, metadata, individual_comments))

            # Symmetric prefix - see add_requirements. One batch for the whole document.
            vectors = self._embed_texts(cur, [text for text, _, _ in pending])
            execute_values(cur, """
                INSERT INTO requirements
                (requirement, embedding, metadata, document_name, comments, matched_document_name, extraction_type)
                VALUES %s
            """, [(text, vector, Json(metadata), document_name, comments, matched_document_name,
                   'precise_pairing')
                  for (text, metadata, comments), vector in zip(pending, vectors)],
                template="(%s, %s::vector, %s, %s, %s, %s, %s)", page_size=500)
            added = len(pending)
            updated = self._refresh_stored(cur, document_name, again) if again else 0

            conn.commit()
            cur.close()
            conn.close()

            self.last_add_stats = {'added': added, 'skipped': skipped, 'updated': updated,
                                   'total': len(requirement_comment_pairs)}
            if skipped:
                print(f"[OK] Added {added} new requirements with individual comments "
                      f"({skipped} already stored for '{document_name}', skipped)")
            else:
                print(f"[OK] Added {added} requirements with individual comments to database")
            return True
            
        except Exception as e:
            print(f"ÔØî Error adding requirements with individual comments: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    # The columns a search returns. The vector itself is never fetched: it is 1024 floats a
    # row that nobody reads.
    _SEARCH_COLUMNS = ("requirement, metadata, document_name, comments, matched_document_name, "
                       "extraction_type, created_at")

    def _open_search_cursor(self):
        """A connection set up for similarity search. Returns (connection, cursor)."""
        conn = psycopg2.connect(**self.connection_params)
        cur = conn.cursor()
        # Raise HNSW search breadth. The default (40) is tuned for speed; this workload
        # cares about recall, and the cost is small. Below ~1000 rows Postgres picks a
        # sequential scan anyway, which is exact.
        try:
            cur.execute("SET hnsw.ef_search = %s", (HNSW_EF_SEARCH,))
        except psycopg2.Error:
            conn.rollback()   # index type without this knob
        # With "exclude this document" in the WHERE clause, the index hands back its nearest
        # rows and the filter then drops some. Iterative scanning (pgvector 0.8) keeps going
        # until the LIMIT is met instead of returning too few. Out-of-order results are fine:
        # they are sorted below.
        try:
            cur.execute("SET hnsw.iterative_scan = relaxed_order")
        except psycopg2.Error:
            conn.rollback()   # pgvector older than 0.8
        return conn, cur

    def _nearest(self, cur, vector_literal: str, top_k: int, threshold: float,
                 exclude_document: Optional[str],
                 only_documents: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """The ``top_k`` stored requirements nearest to one vector, best first, above ``threshold``."""
        conditions, filters = [], []
        if exclude_document:
            conditions.append("document_name IS DISTINCT FROM %s")
            filters.append(exclude_document)
        if only_documents is not None:
            conditions.append("document_name = ANY(%s)")
            filters.append(list(only_documents))
        where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        limit = min(top_k * 10, 200)

        # <=> is cosine distance (0 = identical, 2 = opposite).
        if only_documents is None:
            cur.execute(f"""
                SELECT {self._SEARCH_COLUMNS}, embedding <=> %s::vector AS distance
                FROM requirements
                {where_clause}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, tuple([vector_literal, *filters, vector_literal, limit]))
        else:
            # A few documents out of many: compare with every one of their rows. The index
            # would hand back its nearest rows from the whole library and could leave none.
            cur.execute(f"""
                WITH chosen AS MATERIALIZED (
                    SELECT {self._SEARCH_COLUMNS}, embedding FROM requirements {where_clause}
                )
                SELECT {self._SEARCH_COLUMNS}, embedding <=> %s::vector AS distance
                FROM chosen
                ORDER BY distance
                LIMIT %s
            """, tuple([*filters, vector_literal, limit]))

        formatted = []
        for row in cur.fetchall():
            # Calibrated so unrelated text scores ~0 - see utils/similarity.
            similarity = calibrate_from_distance(float(row[7]))
            if similarity >= threshold:
                formatted.append({
                    'requirement': row[0],
                    'metadata': row[1],
                    'document_name': row[2],
                    'comments': row[3],
                    'matched_document_name': row[4],
                    'extraction_type': row[5],
                    'created_at': row[6],
                    'similarity_score': similarity
                })
        formatted.sort(key=lambda x: x['similarity_score'], reverse=True)
        return formatted[:top_k]

    def search_similar_requirements(self, query: str, top_k: int = 5, threshold: float = 0.4,
                                    exclude_document: str = None) -> List[Dict[str, Any]]:
        """
        Search for similar requirements using pgvector's cosine distance.

        Args:
            query: Search query
            top_k: Number of results to return
            threshold: Minimum similarity score (default 0.4 for cross-document matching)
            exclude_document: Skip requirements belonging to this document. Filtered
                in SQL, before the top_k cut - filtering afterwards lets a document
                that is already stored crowd its own near-identical rows into every
                slot and starve genuine cross-document matches.

        Returns:
            List of similar requirements with semantic similarity scores

        One text at a time embeds it with the model. To search for many, use
        ``search_by_vectors`` with vectors you already have.
        """
        try:
            # E5 query prefix, as stored: see add_requirements.
            vector = self.model.encode(["query: " + normalise_for_embedding(query)])[0]
            return self.search_by_vectors([vector], top_k, threshold, exclude_document)[0]
        except Exception as e:
            print(f"Error searching requirements: {e}")
            import traceback
            traceback.print_exc()
            return []

    def search_by_vectors(self, vectors, top_k: int = 5, threshold: float = 0.4,
                          exclude_document: Optional[str] = None,
                          only_documents: Optional[List[str]] = None) -> List[List[Dict[str, Any]]]:
        """
        The nearest stored requirements for each of many vectors, over one connection.

        ``vectors`` are embeddings made the way stored ones are (see ``add_requirements``).
        Returns one result list per vector, in order, shaped like ``search_similar_requirements``.
        Nothing is embedded here, so this costs a few milliseconds a vector however large the
        store is. ``only_documents`` limits the search to those documents.
        """
        conn, cur = self._open_search_cursor()
        try:
            return [self._nearest(cur, vector if isinstance(vector, str) else self._vector_literal(vector),
                                  top_k, threshold, exclude_document, only_documents)
                    for vector in vectors]
        finally:
            cur.close()
            conn.close()

    def get_embeddings(self, requirement_ids: List[int]) -> Dict[int, np.ndarray]:
        """The stored vectors for these row ids, as ``{id: float32 array}``."""
        if not requirement_ids:
            return {}
        conn = psycopg2.connect(**self.connection_params)
        try:
            cur = conn.cursor()
            cur.execute("SELECT id, embedding::text FROM requirements "
                        "WHERE id = ANY(%s) AND embedding IS NOT NULL", (list(requirement_ids),))
            return {row_id: np.array(vector[1:-1].split(','), dtype=np.float32)
                    for row_id, vector in cur.fetchall()}
        finally:
            conn.close()

    def get_all_requirements(self) -> List[Dict[str, Any]]:
        """Get all requirements from the database"""
        try:
            conn = psycopg2.connect(**self.connection_params)
            cur = conn.cursor()
            
            cur.execute("""
                SELECT 
                    id,
                    requirement, 
                    metadata, 
                    document_name, 
                    comments, 
                    matched_document_name,
                    extraction_type,
                    created_at
                FROM requirements 
                ORDER BY created_at DESC
            """)
            
            results = []
            for row in cur.fetchall():
                results.append({
                    'id': row[0],
                    'requirement': row[1],
                    'metadata': row[2],
                    'document_name': row[3],
                    'comments': row[4],
                    'matched_document_name': row[5],
                    'extraction_type': row[6],
                    'created_at': row[7]
                })
            
            cur.close()
            conn.close()
            
            return results
            
        except Exception as e:
            print(f"ÔØî Error getting requirements: {e}")
            return []
    
    def clear_database(self) -> bool:
        """Clear all requirements from the database"""
        try:
            conn = psycopg2.connect(**self.connection_params)
            cur = conn.cursor()
            
            cur.execute("DELETE FROM requirements")
            
            conn.commit()
            cur.close()
            conn.close()
            
            print("Ô£à Database cleared successfully")
            return True
            
        except Exception as e:
            print(f"ÔØî Error clearing database: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            conn = psycopg2.connect(**self.connection_params)
            cur = conn.cursor()
            
            # Get total count
            cur.execute("SELECT COUNT(*) FROM requirements")
            total_count = cur.fetchone()[0]
            
            # Get count by extraction type
            cur.execute("""
                SELECT extraction_type, COUNT(*) 
                FROM requirements 
                GROUP BY extraction_type
            """)
            extraction_stats = dict(cur.fetchall())
            
            # Get recent documents
            cur.execute("""
                SELECT document_name, COUNT(*) 
                FROM requirements 
                GROUP BY document_name 
                ORDER BY COUNT(*) DESC 
                LIMIT 10
            """)
            document_stats = dict(cur.fetchall())
            
            cur.close()
            conn.close()
            
            return {
                'total_requirements': total_count,
                'extraction_types': extraction_stats,
                'documents': document_stats
            }
            
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}
    
    def update_requirement_comments(self, requirement_id: int, comments_json: str, page_reference: str = None) -> bool:
        """
        Update comments for an existing requirement
        
        Args:
            requirement_id: ID of the requirement to update
            comments_json: JSON string containing comments data
            page_reference: Optional page reference (ignored - column doesn't exist)
            
        Returns:
            bool: Success status
        """
        try:
            conn = psycopg2.connect(**self.connection_params)
            cursor = conn.cursor()
            
            # Update the requirement with comments (only columns that exist)
            update_query = """
            UPDATE requirements 
            SET comments = %s
            WHERE id = %s
            """
            
            cursor.execute(update_query, (comments_json, requirement_id))
            conn.commit()
            
            cursor.close()
            conn.close()
            
            return True
            
        except Exception as e:
            print(f"Error updating requirement comments: {e}")
            return False
    
    def search_requirements_by_document(self, document_name: str) -> List[Dict[str, Any]]:
        """
        Get all requirements for a specific document
        
        Args:
            document_name: Name of the document
            
        Returns:
            List of requirements from the document
        """
        try:
            conn = psycopg2.connect(**self.connection_params)
            cursor = conn.cursor()
            
            # Only select columns that actually exist in the database
            query = """
            SELECT id, requirement, comments, document_name, metadata, extraction_type
            FROM requirements 
            WHERE document_name = %s OR document_name LIKE %s
            ORDER BY id
            """
            
            cursor.execute(query, (document_name, f"%{document_name}%"))
            results = cursor.fetchall()
            
            requirements = []
            for row in results:
                requirements.append({
                    'id': row[0],
                    'requirement': row[1],
                    'comments': row[2],
                    'document_name': row[3],
                    'metadata': row[4],
                    'extraction_type': row[5]
                })
            
            cursor.close()
            conn.close()
            
            return requirements
            
        except Exception as e:
            print(f"Error searching requirements by document: {e}")
            return []
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Get all unique documents in the database with their stats
        
        Returns:
            List of document information
        """
        try:
            conn = psycopg2.connect(**self.connection_params)
            cursor = conn.cursor()
            
            # Note: created_at might not exist, so use a safer query
            query = """
            SELECT document_name, 
                   COUNT(*) as requirement_count,
                   MIN(id) as min_id
            FROM requirements 
            GROUP BY document_name
            ORDER BY MIN(id) DESC
            """
            
            cursor.execute(query)
            results = cursor.fetchall()
            
            documents = []
            for row in results:
                documents.append({
                    'filename': row[0],
                    'requirement_count': row[1],
                    'id': row[2]
                })
            
            cursor.close()
            conn.close()
            
            return documents
            
        except Exception as e:
            print(f"Error getting all documents: {e}")
            return []

if __name__ == "__main__":
    # Test the vector store
    vs = PostgresVectorStoreGemini()
    
    # Test search by document
    docs = vs.get_all_documents()
    print(f"Found {len(docs)} documents")
    
    if docs:
        test_doc = docs[0]['filename']
        requirements = vs.search_requirements_by_document(test_doc)
        print(f"Found {len(requirements)} requirements for {test_doc}")
