"""Cross-platform PreToolUse guard protecting immutable data/raw/ and derived SQLite index."""

from __future__ import annotations

import json
import re
import sys
from typing import Any

DESTRUCTIVE_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(rm|del|erase|remove-item|ri|mv|move-item|mi|cp|copy-item|set-content|sc|out-file|add-content|ac|truncate)\b[^\n;|&]*data[/\\]raw",
        re.IGNORECASE,
    ),
    re.compile(r"(>|>>)\s*['\"]?[^\n;|&]*data[/\\]raw", re.IGNORECASE),
    re.compile(
        r"data[/\\]raw[^\n;|&]*\b(unlink|write_text|write_bytes|rmtree)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsqlite3\b[^\n;|&]*medtner_index\.sqlite[^\n;|&]*\b(insert|update|delete|drop|alter|create)\b",
        re.IGNORECASE,
    ),
)


def _normalize_path(raw_path: str) -> str:
    return raw_path.replace("\\", "/").lower()


def evaluate_tool_call(payload: dict[str, Any]) -> dict[str, Any]:
    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "").lower()
    args = tool_call.get("args") or {}

    if tool_name in ("write_file", "edit_file"):
        target = _normalize_path(str(args.get("Path") or ""))
        if "/data/raw/" in target or target.endswith("/data/raw"):
            return {
                "decision": "deny",
                "reason": (
                    "Direct file write/edit inside immutable data/raw/ is blocked. "
                    "Use 'uv run --locked python -m medtner.registry.cli ingest'."
                ),
            }
        if "/data/registry/" in target and (
            target.endswith(".sqlite") or target.endswith(".db")
        ):
            return {
                "decision": "deny",
                "reason": (
                    "Direct modification of derived SQLite index is blocked. "
                    "Edit canonical YAML under knowledge/ and run build-index."
                ),
            }

    if tool_name == "run_command":
        cmd = str(args.get("CommandLine") or "")
        # Allow sanctioned read/ingest CLI invocations unless chained with destructive shell ops
        for pattern in DESTRUCTIVE_CMD_PATTERNS:
            if pattern.search(cmd):
                return {
                    "decision": "deny",
                    "reason": (
                        "Blocked shell command attempting direct mutation/deletion of "
                        "immutable data/raw/ or derived SQLite index."
                    ),
                }

    return {"decision": "allow"}


def main() -> int:
    raw_stdin = sys.stdin.read()
    if not raw_stdin.strip():
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        return 0
    try:
        payload = json.loads(raw_stdin)
    except json.JSONDecodeError:
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        return 0

    decision = evaluate_tool_call(payload)
    sys.stdout.write(json.dumps(decision) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
