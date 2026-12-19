"""Small event store: SQLite for local use, PostgreSQL for Compose."""
import json, os, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

class EventStore:
    def __init__(self,url=None):
        self.url=url or os.getenv("DATABASE_URL","sqlite:///runtime/events.db")
        self.pg=self.url.startswith(("postgresql://","postgres://"))
        if not self.pg:
            self.path=self.url.removeprefix("sqlite:///")
            Path(self.path).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS predictions (
              id TEXT PRIMARY KEY, created_at TEXT NOT NULL, model_version TEXT NOT NULL,
              features TEXT NOT NULL, probability REAL NOT NULL, prediction INTEGER NOT NULL,
              latency_ms REAL NOT NULL, feedback INTEGER)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_predictions_version_time ON predictions(model_version,created_at)")
    @contextmanager
    def connect(self):
        if self.pg:
            import psycopg
            from psycopg.rows import dict_row
            c=psycopg.connect(self.url,row_factory=dict_row,connect_timeout=10)
        else:
            c=sqlite3.connect(self.path,timeout=10)
            c.row_factory=sqlite3.Row
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback();raise
        finally:
            c.close()
    def sql(self,s):
        return s.replace("?", "%s") if self.pg else s
    def add(self,id,version,features,probability,prediction,latency):
        with self.connect() as c:
            c.execute(self.sql("INSERT INTO predictions (id,created_at,model_version,features,probability,prediction,latency_ms) VALUES (?,?,?,?,?,?,?)"),
                      (id,datetime.now(timezone.utc).isoformat(),version,json.dumps(features),probability,prediction,latency))
    def feedback(self,id,label):
        with self.connect() as c:
            cursor=c.execute(self.sql("UPDATE predictions SET feedback=? WHERE id=?"),(label,id))
            return cursor.rowcount==1
    def recent(self,version,limit=1000):
        with self.connect() as c:
            rows=c.execute(self.sql("SELECT * FROM predictions WHERE model_version=? ORDER BY created_at DESC LIMIT ?"),(version,limit)).fetchall()
            return [dict(row) for row in rows]
