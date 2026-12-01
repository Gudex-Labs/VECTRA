"""Bounded local text store with exact BM25 over admitted candidates."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sqlite3
from threading import RLock

_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)
_MAX_QUERY_BYTES = 4096
_MAX_DOCUMENT_BYTES = 1 << 20


def _terms(text):
    # Encode terms for identical token matching across the FTS and fallback paths.
    return [word.encode("utf-8").hex() for word in _WORD.findall(text.casefold())]


@dataclass(frozen=True)
class SearchHit:
    id: str
    text: str
    metadata: dict
    score: float


class KnowledgeStore:
    def __init__(self, path, *, max_bytes=64 << 20, max_candidates=256, enable_fts=True):
        if type(max_bytes) is not int or not 32768 <= max_bytes <= 64 << 20:
            raise ValueError("Invalid SQLite size limit")
        if type(max_candidates) is not int or not 1 <= max_candidates <= 4096:
            raise ValueError("Invalid candidate limit")
        self._path = Path(path)
        if self._path.name == ":memory:":
            raise ValueError("Use a filesystem path")
        self._max_bytes = max_bytes
        self._max_candidates = max_candidates
        self._enable_fts = enable_fts
        self._lock = RLock()
        self._check_size()
        self._db = sqlite3.connect(self._path, check_same_thread=False)
        try:
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            if self._db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise ValueError("SQLite journal mode DELETE is required")
            self._db.execute(f"PRAGMA max_page_count={max_bytes//page_size}")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript("""
            CREATE TABLE IF NOT EXISTS docs (
                id TEXT PRIMARY KEY, body TEXT NOT NULL, metadata TEXT NOT NULL, length INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS postings (
                term TEXT NOT NULL, id TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
                tf INTEGER NOT NULL, PRIMARY KEY(term,id)
            );
            CREATE INDEX IF NOT EXISTS postings_id ON postings(id);
            CREATE TABLE IF NOT EXISTS corpus (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), n INTEGER NOT NULL, total INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO corpus VALUES (1,0,0);
            CREATE TRIGGER IF NOT EXISTS doc_added AFTER INSERT ON docs BEGIN
              UPDATE corpus SET n=n+1,total=total+new.length WHERE singleton=1;
            END;
            CREATE TRIGGER IF NOT EXISTS doc_removed AFTER DELETE ON docs BEGIN
              UPDATE corpus SET n=n-1,total=total-old.length WHERE singleton=1;
            END;
            """)
            if enable_fts:
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    if not self._has_fts():
                        try:
                            self._db.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(id UNINDEXED, terms)")
                        except sqlite3.OperationalError as error:
                            if "no such module: fts5" not in str(error).lower():
                                raise
                        else:
                            self._db.execute(
                                "INSERT INTO docs_fts SELECT d.id,coalesce(group_concat(p.term,' '),'') "
                                "FROM docs d LEFT JOIN postings p ON d.id=p.id GROUP BY d.id")
                    self._check_size(pending=True)
            self._check_size()
        except BaseException:
            self._db.close()
            raise

    def _check_size(self, pending=False):
        total = 0
        names = [self._path, Path(str(self._path)+"-wal")]
        for path in names:
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                continue
        if pending:
            count = self._db.execute("PRAGMA page_count").fetchone()[0]
            page = self._db.execute("PRAGMA page_size").fetchone()[0]
            total = max(total, count*page)
        if total > self._max_bytes:
            raise ValueError("Knowledge store exceeds size limit")

    def _has_fts(self):
        return bool(self._db.execute("SELECT 1 FROM sqlite_master WHERE name='docs_fts'").fetchone())

    @property
    def fts(self):
        with self._lock:
            return self._enable_fts and self._has_fts()

    @staticmethod
    def _id(id):
        if not isinstance(id, str) or not id or "\0" in id or len(id.encode("utf-8")) > 512:
            raise ValueError("Invalid document ID")

    def put(self, id, text, metadata=None):
        self._id(id)
        if not isinstance(text, str) or len(text.encode("utf-8")) > _MAX_DOCUMENT_BYTES:
            raise ValueError("Invalid document text")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Metadata must be an object")
        payload = json.dumps({} if metadata is None else metadata, allow_nan=False, ensure_ascii=False)
        if len(payload.encode("utf-8")) > 4096:
            raise ValueError("Metadata exceeds 4096 bytes")
        terms = _terms(text)
        counts = Counter(terms)
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            maintain_fts = self._has_fts()
            self._delete(id, maintain_fts)
            self._db.execute("INSERT INTO docs VALUES (?,?,?,?)", (id, text, payload, len(terms)))
            self._db.executemany("INSERT INTO postings VALUES (?,?,?)",
                                 ((term, id, count) for term, count in counts.items()))
            if maintain_fts:
                self._db.execute("INSERT INTO docs_fts VALUES (?,?)", (id, " ".join(counts)))
            self._check_size(pending=True)

    def _delete(self, id, maintain_fts):
        if maintain_fts:
            self._db.execute("DELETE FROM docs_fts WHERE id=?", (id,))
        return self._db.execute("DELETE FROM docs WHERE id=?", (id,)).rowcount > 0

    def delete(self, id):
        self._id(id)
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            return self._delete(id, self._has_fts())

    def get(self, id):
        self._id(id)
        with self._lock:
            result = self._db.execute("SELECT body,metadata FROM docs WHERE id=?", (id,)).fetchone()
            return None if result is None else (result[0], json.loads(result[1]))

    def search(self, query, k=8):
        """Rank a bounded deterministic candidate set, returning at most 4096 text bytes."""
        if not isinstance(query, str) or len(query.encode("utf-8")) > _MAX_QUERY_BYTES:
            raise ValueError("Query exceeds 4096 bytes or is not text")
        if type(k) is not int or not 1 <= k <= 8:
            raise ValueError("k must be an integer in [1,8]")
        terms = sorted(set(_terms(query)))
        if not terms:
            return []
        with self._lock, self._db:
            # A temporary relation avoids SQLite's statement parameter count limit.
            self._db.execute("CREATE TEMP TABLE IF NOT EXISTS query_terms (term TEXT PRIMARY KEY)")
            self._db.execute("DELETE FROM query_terms")
            self._db.executemany("INSERT INTO query_terms VALUES (?)", ((term,) for term in terms))
            if self.fts:
                candidate_rows = self._db.execute(
                    "SELECT id FROM docs_fts WHERE docs_fts MATCH ? ORDER BY id LIMIT ?",
                    (" OR ".join(terms), self._max_candidates))
            else:
                candidate_rows = self._db.execute(
                    "SELECT DISTINCT p.id FROM postings p JOIN query_terms q ON q.term=p.term "
                    "ORDER BY p.id LIMIT ?", (self._max_candidates,))
            candidates = [row[0] for row in candidate_rows]
            if not candidates:
                return []
            self._db.execute("CREATE TEMP TABLE IF NOT EXISTS query_docs (id TEXT PRIMARY KEY)")
            self._db.execute("DELETE FROM query_docs")
            self._db.executemany("INSERT INTO query_docs VALUES (?)", ((id,) for id in candidates))
            n, total = self._db.execute("SELECT n,total FROM corpus WHERE singleton=1").fetchone()
            avg = total/n
            df = dict(self._db.execute("SELECT p.term,count(*) FROM postings p "
                                       "JOIN query_terms q ON q.term=p.term GROUP BY p.term"))
            idf = {term: math.log1p((n-count+0.5)/(count+0.5)) for term, count in df.items()}
            scores = dict.fromkeys(candidates, 0.0)
            for id, term, tf, dl in self._db.execute(
                "SELECT p.id,p.term,p.tf,d.length FROM query_docs c JOIN docs d ON d.id=c.id "
                "JOIN postings p ON p.id=d.id JOIN query_terms q ON q.term=p.term ORDER BY p.id,p.term"
            ):
                scores[id] += idf[term]*tf*2.2/(tf+1.2*(0.25+0.75*dl/avg))
            remaining = _MAX_QUERY_BYTES
            hits = []
            for id in sorted(candidates, key=lambda id: (-scores[id], id))[:k]:
                body, metadata = self._db.execute(
                    "SELECT substr(CAST(body AS BLOB),1,?), metadata FROM docs WHERE id=?",
                    (remaining, id)).fetchone()
                snippet = body.decode("utf-8", errors="ignore")
                remaining -= len(snippet.encode("utf-8"))
                hits.append(SearchHit(id, snippet, json.loads(metadata), scores[id]))
            return hits

    def close(self):
        with self._lock:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
