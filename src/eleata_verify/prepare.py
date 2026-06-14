"""Grouping Manifest (P2). Assigns `unit_id` to raw rows that lack one, by an EXPLICIT grouping key (a
JMESPath into each row) — never by content similarity (that would be a silent, unauditable grouping). The
resulting manifest is EDITABLE by the client (confirm/reject each unit) before it feeds `acceptance_run`.

The grouped value is coerced to a CANONICAL string (`json.dumps(value, sort_keys=True)`) so `True` / "True"
/ 1 cannot collide; a non-scalar (list/dict) or None result does NOT get grouped — the row is flagged
`_ungrouped: True` and the client decides.
"""
from __future__ import annotations

import hashlib
import json


def _canon_unit_id(value) -> str | None:
    """Canonical, collision-free unit_id from a JMESPath result. None/list/dict => not groupable (None)."""
    if value is None or isinstance(value, (list, dict)):
        return None
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def prepare_data(rows, *, group_by: str) -> dict:
    """Assign unit_id to each row from `group_by` (a JMESPath path). Returns {"rows": [...], "manifest": {...}}.
    Rows whose key resolves to None / a non-scalar are flagged `_ungrouped: True` (NOT grouped)."""
    import jmespath
    if not isinstance(group_by, str) or not group_by:
        raise ValueError("group_by must be a non-empty JMESPath string")
    rows = list(rows)
    out_rows = []
    members: dict = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {idx} is not a dict")
        uid = _canon_unit_id(jmespath.search(group_by, row))
        r = dict(row)
        if uid is None:
            r["_ungrouped"] = True
        else:
            r["unit_id"] = uid
            members.setdefault(uid, []).append(idx)
        out_rows.append(r)
    units = []
    for uid in sorted(members):
        idxs = members[uid]
        h = hashlib.sha256(json.dumps([uid, idxs], separators=(",", ":")).encode()).hexdigest()[:16]
        units.append({"unit_id": uid, "member_rows": idxs, "n": len(idxs),
                      "integrity_hash": h, "status": "pending_review"})
    n_ungrouped = sum(1 for r in out_rows if r.get("_ungrouped"))
    manifest = {"version": "1.0", "group_by": group_by, "n_rows": len(out_rows),
                "n_units": len(units), "n_ungrouped": n_ungrouped, "units": units,
                "note": "edit `status` to confirmed/rejected per unit before acceptance-run; _ungrouped "
                        "rows need a unit_id assigned manually"}
    return {"rows": out_rows, "manifest": manifest}
