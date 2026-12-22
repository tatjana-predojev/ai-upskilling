"""The human review queue: a local SQLite file, and the only place document text is stored.

The router queues every `abstain`, and every escalation where the LLM answered differently from the
encoder (`route_llm` with another label). `review/cli.py` lists, labels, counts and exports the items.
The file is git-ignored (`review/queue.sqlite`) and the Modal router has no queue: text stays on the laptop.
"""
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from router.policy import ABSTAIN, ROUTE_LLM, queue_for

REASON_ABSTAIN = "abstain"  # the encoder and the LLM are both unsure (or the LLM call failed)
REASON_DISAGREE = "disagree"  # the LLM was confident and gave a label other than the encoder's
OPEN, LABELLED = "open", "labelled"

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    reason TEXT NOT NULL,
    decision TEXT NOT NULL,
    encoder_label TEXT NOT NULL,
    encoder_conf REAL NOT NULL,
    llm_label TEXT,
    llm_conf REAL,
    chars INTEGER NOT NULL,
    text TEXT NOT NULL,
    queued_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    human_label TEXT,
    labelled_by TEXT,
    labelled_at REAL
)"""
LISTED = "id, request_id, sha256, reason, decision, encoder_label, encoder_conf, llm_label, llm_conf, chars, status, human_label, labelled_by"


def review_reason(decision: str, encoder_label: str, llm_label: str | None) -> str | None:
    """Why a routed document needs a human, or None when it does not."""
    if decision == ABSTAIN:
        return REASON_ABSTAIN
    if decision == ROUTE_LLM and llm_label != encoder_label:
        return REASON_DISAGREE
    return None


def is_label(label: str) -> bool:
    try:
        queue_for(label)
    except KeyError:
        return False
    return True


class ReviewQueue:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)  # one connection per call: safe across request threads
        db.row_factory = sqlite3.Row
        return db

    def add(self, *, request_id: str, sha256: str, reason: str, decision: str, encoder_label: str,
            encoder_conf: float, llm_label: str | None, llm_conf: float | None, text: str,
            ts: float | None = None) -> bool:
        """Queue a document. False when the same text (by hash) is already queued."""
        with closing(self._db()) as db, db:
            cur = db.execute(
                "INSERT OR IGNORE INTO items (request_id, sha256, reason, decision, encoder_label, encoder_conf, "
                "llm_label, llm_conf, chars, text, queued_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (request_id, sha256, reason, decision, encoder_label, encoder_conf, llm_label, llm_conf,
                 len(text), text, ts if ts is not None else time.time()))
            return cur.rowcount == 1

    def get(self, item_id: int) -> dict | None:
        with closing(self._db()) as db:
            row = db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return dict(row) if row else None

    def items(self, status: str | None = None, reason: str | None = None, limit: int | None = None,
              with_text: bool = False) -> list[dict]:
        cols = "*" if with_text else LISTED
        where = [f"{k} = ?" for k, v in (("status", status), ("reason", reason)) if v]
        sql = f"SELECT {cols} FROM items" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
        args = [v for v in (status, reason) if v]
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        with closing(self._db()) as db:
            return [dict(r) for r in db.execute(sql, args)]

    def label(self, item_id: int, label: str, by: str) -> None:
        if not is_label(label):
            raise ValueError(f"unknown document type {label!r}")
        with closing(self._db()) as db, db:
            cur = db.execute("UPDATE items SET status = ?, human_label = ?, labelled_by = ?, labelled_at = ? WHERE id = ?",
                             (LABELLED, label, by, time.time(), item_id))
            if cur.rowcount != 1:
                raise ValueError(f"no item {item_id}")

    def stats(self) -> dict:
        rows = self.items()
        by_queue = Counter(queue_for(r["encoder_label"]) for r in rows)  # the encoder's guess: abstained items have no label
        return dict(total=len(rows), open=sum(r["status"] == OPEN for r in rows),
                    labelled=sum(r["status"] == LABELLED for r in rows),
                    by_decision=dict(Counter(r["decision"] for r in rows)),
                    by_reason=dict(Counter(r["reason"] for r in rows)),
                    by_queue=dict(by_queue.most_common()),
                    by_labeller=dict(Counter(r["labelled_by"] for r in rows if r["labelled_by"])))
