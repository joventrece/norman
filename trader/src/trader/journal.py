"""Append-only, hash-chained journal (SQLite).

Every ticket, red-team review, risk decision, approval, decline, expiry, order,
fill, outcome, deposit, NAV mark, status change and config change is one row.

Tamper evidence, two layers:
  1. SQLite triggers abort any UPDATE or DELETE on the events table.
  2. Each row stores sha256(prev_hash + row contents). Editing, deleting or
     reordering any row, even after dropping the triggers, breaks the chain
     and `verify()` reports the first bad sequence number. Exporting `head()`
     somewhere else (for example a daily Telegram message) anchors the chain,
     so even a full rewrite of the file is detectable.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

GENESIS = "0" * 64


class EventKind(str, Enum):
    TICKET_DRAFTED = "ticket_drafted"
    RED_TEAM = "red_team"
    RISK_DECISION = "risk_decision"
    APPROVAL_SENT = "approval_sent"
    APPROVED = "approved"
    DECLINED = "declined"            # you tapped Reject: still tracked as a "shadow" trade
    EXPIRED = "expired"              # TTL or >1% price move
    ORDER_PLACED = "order_placed"
    ORDER_CANCELLED = "order_cancelled"
    ORDER_REJECTED = "order_rejected"
    FILL = "fill"
    POSITION_CLOSED = "position_closed"
    OUTCOME = "outcome"              # probability call resolved (for Brier score)
    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    NAV_MARK = "nav_mark"
    STATUS_CHANGE = "status_change"  # halt / derisk / kill / review cleared
    KILL_SWITCH = "kill_switch"
    CONFIG_CHANGE = "config_change"
    THEME_FLAGGED = "theme_flagged"
    NOTE = "note"


class JournalCorrupted(Exception):
    def __init__(self, seq: int, reason: str):
        super().__init__(f"journal corrupted at seq {seq}: {reason}")
        self.seq = seq
        self.reason = reason


@dataclass(frozen=True)
class Event:
    seq: int
    ts: datetime
    kind: EventKind
    ticket_id: str | None
    tier: str | None
    payload: dict[str, Any]
    prev_hash: str
    hash: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq        INTEGER PRIMARY KEY,
    ts         TEXT NOT NULL,
    kind       TEXT NOT NULL,
    ticket_id  TEXT,
    tier       TEXT,
    payload    TEXT NOT NULL,
    prev_hash  TEXT NOT NULL,
    hash       TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS events_ticket ON events(ticket_id);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'journal is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'journal is append-only'); END;
"""


def _canonical(payload: Any) -> str:
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _row_hash(prev_hash: str, seq: int, ts: str, kind: str, ticket_id: str | None,
              tier: str | None, payload: str) -> str:
    h = hashlib.sha256()
    for part in (prev_hash, str(seq), ts, kind, ticket_id or "", tier or "", payload):
        h.update(part.encode())
        h.update(b"\x1f")   # unit separator so field boundaries can't be shifted
    return h.hexdigest()


class Journal:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._db = sqlite3.connect(self.path, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL" if self.path != ":memory:" else "PRAGMA journal_mode=MEMORY")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------ write
    def append(self, kind: EventKind | str, payload: Any = None, *, ticket_id: str | None = None,
               tier: str | None = None, ts: datetime | None = None) -> Event:
        kind = EventKind(kind)                       # unknown kinds raise ValueError
        ts = ts or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            raise ValueError("journal timestamps must be timezone-aware")
        ts_s = ts.astimezone(timezone.utc).isoformat()
        tier_s = getattr(tier, "value", tier)
        body = _canonical(payload if payload is not None else {})
        cur = self._db.cursor()
        cur.execute("BEGIN IMMEDIATE")              # serialize writers
        try:
            row = cur.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (row[0] + 1, row[1]) if row else (1, GENESIS)
            digest = _row_hash(prev, seq, ts_s, kind.value, ticket_id, tier_s, body)
            cur.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                        (seq, ts_s, kind.value, ticket_id, tier_s, body, prev, digest))
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise
        return Event(seq, datetime.fromisoformat(ts_s), kind, ticket_id, tier_s,
                     json.loads(body), prev, digest)

    # ------------------------------------------------------------ read
    def events(self, kind: EventKind | str | None = None, ticket_id: str | None = None,
               tier: str | None = None) -> Iterator[Event]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        if kind is not None:
            q += " AND kind=?"; args.append(EventKind(kind).value)
        if ticket_id is not None:
            q += " AND ticket_id=?"; args.append(ticket_id)
        if tier is not None:
            q += " AND tier=?"; args.append(getattr(tier, "value", tier))
        for r in self._db.execute(q + " ORDER BY seq", args):
            yield Event(r[0], datetime.fromisoformat(r[1]), EventKind(r[2]), r[3], r[4],
                        json.loads(r[5]), r[6], r[7])

    def lifecycle(self, ticket_id: str) -> list[Event]:
        return list(self.events(ticket_id=ticket_id))

    def head(self) -> tuple[int, str]:
        row = self._db.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return (row[0], row[1]) if row else (0, GENESIS)

    def verify(self, anchor: tuple[int, str] | None = None) -> int:
        """Recompute the whole chain. Returns the number of events checked.

        `anchor` is a (seq, hash) pair exported earlier; if given, the chain
        must still contain exactly that hash at that seq.
        """
        prev, expected_seq, n = GENESIS, 1, 0
        for r in self._db.execute("SELECT * FROM events ORDER BY seq"):
            seq, ts, kind, tid, tier, payload, prev_hash, digest = r
            if seq != expected_seq:
                raise JournalCorrupted(expected_seq, f"missing row (next row is seq {seq})")
            if prev_hash != prev:
                raise JournalCorrupted(seq, "prev_hash does not match previous row")
            if _row_hash(prev, seq, ts, kind, tid, tier, payload) != digest:
                raise JournalCorrupted(seq, "row contents do not match its hash")
            if anchor and seq == anchor[0] and digest != anchor[1]:
                raise JournalCorrupted(seq, "hash differs from exported anchor")
            prev, expected_seq, n = digest, seq + 1, n + 1
        if anchor and anchor[0] > n:
            raise JournalCorrupted(n + 1, "journal is shorter than exported anchor")
        return n

    # ------------------------------------------------------------ helpers
    def record_ticket(self, ticket, ts: datetime | None = None) -> Event:
        return self.append(EventKind.TICKET_DRAFTED, ticket, ticket_id=ticket.id,
                           tier=ticket.tier, ts=ts or ticket.created_at)

    def record_risk_decision(self, ticket, decision, stage: str, ts: datetime | None = None) -> Event:
        payload = {"stage": stage, "approved": decision.approved,
                   "violations": [{"code": v.code, "message": v.message} for v in decision.violations],
                   "notes": decision.notes}
        return self.append(EventKind.RISK_DECISION, payload, ticket_id=ticket.id, tier=ticket.tier, ts=ts)

    def record_outcome(self, ticket_id: str, tier: str, probability: float, happened: bool,
                       ts: datetime | None = None, **extra) -> Event:
        if not 0 < probability < 1:
            raise ValueError("probability must be in (0, 1)")
        return self.append(EventKind.OUTCOME, {"probability": probability, "happened": happened, **extra},
                           ticket_id=ticket_id, tier=tier, ts=ts)
