import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import numpy as np

SCHEMA = '''
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name TEXT NOT NULL, sha TEXT UNIQUE NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id), page INTEGER, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, session TEXT NOT NULL, question TEXT NOT NULL, result TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS history_session ON history(session, id);
'''

class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / 'metadata.sqlite3'
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, name, data, fragments):
        sha = hashlib.sha256(data).hexdigest()
        with self.connect() as db:
            row = db.execute('SELECT id FROM documents WHERE sha=?', (sha,)).fetchone()
            if row:
                return row['id'], False
            doc_id = db.execute('INSERT INTO documents(name, sha) VALUES (?,?)', (name, sha)).lastrowid
            db.executemany('INSERT INTO chunks(document_id,page,text) VALUES (?,?,?)', [(doc_id,p,t) for p,t in fragments])
            return doc_id, True

    def documents(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT d.id,d.name,d.created,COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON d.id=c.document_id GROUP BY d.id ORDER BY d.id')]

    def chunks(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT c.id,c.document_id,d.name,c.page,c.text FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id')]

    def remember(self, session, question, result):
        with self.connect() as db:
            db.execute('INSERT INTO history(session,question,result) VALUES (?,?,?)', (session,question,json.dumps(result,ensure_ascii=False)))
            db.execute('DELETE FROM history WHERE session=? AND id NOT IN (SELECT id FROM history WHERE session=? ORDER BY id DESC LIMIT 100)', (session,session))

    def history(self, session):
        with self.connect() as db:
            rows = db.execute('SELECT question,result,created FROM history WHERE session=? ORDER BY id DESC LIMIT 100',(session,)).fetchall()
        return [dict(question=r['question'],created=r['created'],**json.loads(r['result'])) for r in reversed(rows)]

    def clear(self, session):
        with self.connect() as db:
            db.execute('DELETE FROM history WHERE session=?',(session,))


class FaissIndex:
    def __init__(self, root):
        self.path = Path(root) / 'knowledge.faiss'
        self.meta = Path(root) / 'knowledge.json'
        self.index = None
        self.signature = None

    def ensure(self, chunks, embedder, force=False):
        import faiss
        signature = hashlib.sha256(json.dumps([embedder.identity, chunks],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if not force and self.signature == signature:
            return
        if not force and self.path.exists() and self.meta.exists():
            try:
                meta = json.loads(self.meta.read_text(encoding='utf-8'))
                if meta['signature'] == signature and hashlib.sha256(self.path.read_bytes()).hexdigest() == meta['checksum']:
                    index = faiss.read_index(str(self.path))
                    if index.ntotal == len(chunks) and index.d == 384:
                        self.index, self.signature = index, signature
                        return
            except Exception:
                pass
        index = faiss.IndexFlatIP(384)
        if chunks:
            vectors = np.ascontiguousarray(embedder.encode([c['text'] for c in chunks]),dtype='float32')
            index.add(vectors)
        tmp = self.path.with_suffix('.tmp')
        faiss.write_index(index,str(tmp))
        checksum = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp,self.path)
        tmp_meta = self.meta.with_suffix('.tmp')
        tmp_meta.write_text(json.dumps({'signature':signature,'checksum':checksum}),encoding='utf-8')
        os.replace(tmp_meta,self.meta)
        self.index,self.signature = index,signature

    def search(self, query, chunks, embedder, k):
        self.ensure(chunks,embedder)
        if not chunks:
            return []
        vector = np.ascontiguousarray(embedder.encode([query],query=True),dtype='float32')
        scores, ids = self.index.search(vector,min(k,len(chunks)))
        return [dict(chunks[int(i)],score=float(s)) for s,i in zip(scores[0],ids[0]) if i >= 0]
