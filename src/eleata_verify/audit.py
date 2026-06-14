"""Append-only audit log for every verify() call (regulated-domain requirement). SQLite with BEFORE
UPDATE/DELETE triggers that RAISE(ABORT) — the same append-only pattern used across the ecosystem
(Furx migration 001). No row can be altered or removed after insert; the log is evidence.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS verify_audit (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    domain       TEXT NOT NULL,
    base_name    TEXT NOT NULL,
    sla_mode     TEXT NOT NULL,
    claim_hash   TEXT NOT NULL,          -- sha256 of claim (no raw PII by default)
    verdict      TEXT NOT NULL,
    confidence   REAL NOT NULL,
    abstain      INTEGER NOT NULL,
    abstain_reason TEXT,
    shift_warning  INTEGER NOT NULL,
    raw_support  REAL NOT NULL,
    extra        TEXT                    -- json blob (optional, caller-provided context)
);
CREATE TRIGGER IF NOT EXISTS verify_audit_no_update
  BEFORE UPDATE ON verify_audit BEGIN SELECT RAISE(ABORT, 'verify_audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS verify_audit_no_delete
  BEFORE DELETE ON verify_audit BEGIN SELECT RAISE(ABORT, 'verify_audit is append-only'); END;
"""


class AuditLog:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path, isolation_level=None)

    def record(self, result, claim: str, extra: Optional[dict] = None) -> int:
        import hashlib
        ch = hashlib.sha256(claim.encode("utf-8")).hexdigest()
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO verify_audit (ts,domain,base_name,sla_mode,claim_hash,verdict,confidence,"
                "abstain,abstain_reason,shift_warning,raw_support,extra) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), result.domain, result.base_name, result.sla_mode, ch, result.verdict,
                 result.calibrated_confidence, int(result.abstain), result.abstain_reason,
                 int(result.score_outlier_warning), result.raw_support_prob,
                 json.dumps(extra, ensure_ascii=False) if extra else None),
            )
            return int(cur.lastrowid)

    def stats(self) -> dict:
        with self._conn() as c:
            n = c.execute("SELECT COUNT(*) FROM verify_audit").fetchone()[0]
            ab = c.execute("SELECT COUNT(*) FROM verify_audit WHERE abstain=1").fetchone()[0]
            sh = c.execute("SELECT COUNT(*) FROM verify_audit WHERE shift_warning=1").fetchone()[0]
        return {"n": n, "abstain": ab, "shift": sh,
                "abstain_rate": round(ab / n, 4) if n else 0.0,
                "shift_rate": round(sh / n, 4) if n else 0.0}
