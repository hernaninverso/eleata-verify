"""Map nested RAG/LLM logs to the flat verifier shape (P0). Reduces client glue: a RAG log is deep nested
JSON; `map_log` pulls `{claim, evidence, unit_id, label?}` out of it with JMESPath expressions.

The mapping is TRUSTED client configuration (the client writes the JMESPath paths for their own log shape),
not attacker input — so there is no expression-injection vector here; JMESPath is a safe query language
(no eval/exec, no code execution). The only adversarial surface is log SIZE, handled by the CLI (streaming +
per-line byte cap), not here. A required field (`claim`/`evidence`) that resolves to None is SURFACED
(`_map_incomplete: True` + the missing fields), never silently dropped — the caller decides.
"""
from __future__ import annotations

from collections.abc import Iterable

REQUIRED_FIELDS = ("claim", "evidence")


def map_log(raw_log: dict, mapping: dict) -> dict:
    """Apply a {field: jmespath_path} mapping to one log dict. Returns the flat dict plus `_map_incomplete`
    (bool) and `_missing` (list) when a REQUIRED field came back None/absent."""
    import jmespath
    if not isinstance(raw_log, dict):
        raise ValueError("raw_log must be a dict")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("mapping must be a non-empty {field: jmespath} dict")
    out = {}
    for field, path in mapping.items():
        if not isinstance(path, str):
            raise ValueError(f"mapping[{field!r}] must be a JMESPath string, got {type(path).__name__}")
        out[field] = jmespath.search(path, raw_log)
    missing = [f for f in REQUIRED_FIELDS if f in mapping and out.get(f) in (None, "")]
    out["_map_incomplete"] = bool(missing)
    out["_missing"] = missing
    return out


def map_many(logs: Iterable[dict], mapping: dict) -> list:
    """Map an iterable of log dicts. Materializes the result list — for huge inputs the CLI streams instead
    of calling this."""
    return [map_log(log, mapping) for log in logs]
