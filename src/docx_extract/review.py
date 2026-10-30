"""Review queue: documents that did not go straight through, waiting for a person.

SQLite (one file). Each row is one paused pipeline thread, with the extracted JSON, the
fields to look at and why. Approving it (with corrections) resumes that thread.
Same design as catalog-automation-agent's queue; adding a thread twice is a no-op, because a
node that pauses runs again from the top when it resumes.
"""

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS review (
  thread_id TEXT PRIMARY KEY,
  doc_type TEXT, pages TEXT, extracted TEXT, confidence TEXT,
  flagged TEXT, reasons TEXT,
  status TEXT DEFAULT 'pending',   -- pending | approved
  final TEXT,
  created TEXT DEFAULT CURRENT_TIMESTAMP
)"""


class ReviewQueue:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)

    def add(
        self,
        thread_id: str,
        doc_type: str,
        pages: list[str],
        extracted: dict,
        confidence: dict,
        flagged: list[str],
        reasons: list[str],
    ) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO review (thread_id, doc_type, pages, extracted, confidence, "
            "flagged, reasons) VALUES (?,?,?,?,?,?,?)",
            (
                thread_id,
                doc_type,
                json.dumps(pages),
                json.dumps(extracted),
                json.dumps(confidence),
                json.dumps(flagged),
                json.dumps(reasons),
            ),
        )
        self.db.commit()

    @staticmethod
    def _row(r) -> dict:
        d = dict(r)
        for k in ("pages", "extracted", "confidence", "flagged", "reasons", "final"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def pending(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM review WHERE status='pending' ORDER BY created LIMIT ?", (limit,)
        ).fetchall()
        return [self._row(r) for r in rows]

    def get(self, thread_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM review WHERE thread_id=?", (thread_id,)).fetchone()
        return self._row(r) if r else None

    def approve(self, thread_id: str, final: dict) -> None:
        self.db.execute(
            "UPDATE review SET status='approved', final=? WHERE thread_id=?",
            (json.dumps(final), thread_id),
        )
        self.db.commit()
