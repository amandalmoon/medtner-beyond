"""Tests for defense-in-depth raw corpus immutability and PreToolUse hook (Acceptance #4 & Mod #6)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from medtner.config import ProjectPaths
from medtner.exceptions import RawCorpusCollisionError, RawCorpusTamperError
from medtner.registry.ingest import (
    assert_raw_corpus_intact,
    ingest_raw_file,
)


def test_raw_source_mutation_collision_and_tamper_halt(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data/raw"
    raw_dir.mkdir(parents=True)

    original = tmp_path / "incoming_score.mscx"
    original.write_text("<museScore version='3.02'>original</museScore>\n", encoding="utf-8")

    entry = ingest_raw_file(
        source_file=original,
        raw_dir=raw_dir,
        dest_relpath="dcml/tale_01.mscx",
        source_id="SRC_TEST_01",
    )
    ingested_path = raw_dir / entry.relpath
    assert ingested_path.is_file()
    assert assert_raw_corpus_intact(raw_dir).entries == [entry]

    # Layer 1: OS read-only attribute rejects naive overwrite.
    with pytest.raises(PermissionError):
        ingested_path.write_text("mutated", encoding="utf-8")

    # Layer 2: Re-ingesting modified bytes to the same relative path fails with RawCorpusCollisionError.
    mutated_incoming = tmp_path / "mutated_score.mscx"
    mutated_incoming.write_text("<museScore version='3.02'>TAMPERED</museScore>\n", encoding="utf-8")
    with pytest.raises(RawCorpusCollisionError):
        ingest_raw_file(
            source_file=mutated_incoming,
            raw_dir=raw_dir,
            dest_relpath="dcml/tale_01.mscx",
            source_id="SRC_TEST_01",
        )

    # Layer 3: Even if someone strips OS read-only bit and mutates bytes directly on disk,
    # SHA-256 verification catches the tamper and halts execution immediately!
    os.chmod(ingested_path, stat.S_IWRITE | stat.S_IREAD)
    ingested_path.write_text("<museScore version='3.02'>BYPASSED_READONLY</museScore>\n", encoding="utf-8")

    with pytest.raises(RawCorpusTamperError, match="HASH_MISMATCH"):
        assert_raw_corpus_intact(raw_dir)


def test_unregistered_file_and_deleted_file_halt_execution(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data/raw"
    raw_dir.mkdir(parents=True)

    src = tmp_path / "doc.txt"
    src.write_text("authentic content\n", encoding="utf-8")
    entry = ingest_raw_file(
        source_file=src,
        raw_dir=raw_dir,
        dest_relpath="texts/doc.txt",
        source_id="SRC_DOC",
    )

    # Dropping an untracked file into data/raw/ triggers UNREGISTERED_RAW_FILE
    rogue = raw_dir / "texts/rogue.txt"
    rogue.write_text("untracked", encoding="utf-8")
    with pytest.raises(RawCorpusTamperError, match="UNREGISTERED_RAW_FILE"):
        assert_raw_corpus_intact(raw_dir)
    rogue.unlink()

    # Deleting a registered raw file triggers MISSING_RAW_FILE
    target = raw_dir / entry.relpath
    os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
    target.unlink()
    with pytest.raises(RawCorpusTamperError, match="MISSING_RAW_FILE"):
        assert_raw_corpus_intact(raw_dir)


def test_pre_tool_use_guard_script_blocks_raw_and_sqlite_mutations() -> None:
    paths = ProjectPaths.from_root()
    hook_script = paths.root / ".agents/hooks/guard_pre_tool.py"
    assert hook_script.is_file()

    def run_hook(payload: dict) -> dict:
        proc = subprocess.run(
            [sys.executable, str(hook_script)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            cwd=str(paths.root / ".agents"),
            check=True,
        )
        return json.loads(proc.stdout)

    # Blocked: write_file inside data/raw/
    res_write_raw = run_hook(
        {
            "toolCall": {
                "name": "write_file",
                "args": {"Path": str(paths.raw_dir / "op20.mscx")},
            }
        }
    )
    assert res_write_raw["decision"] == "deny"

    # Blocked: edit_file on derived SQLite index
    res_write_db = run_hook(
        {
            "toolCall": {
                "name": "write_file",
                "args": {"Path": str(paths.sqlite_index_path)},
            }
        }
    )
    assert res_write_db["decision"] == "deny"

    # Blocked: destructive PowerShell/Unix shell command targeting data/raw
    for bad_cmd in (
        "Remove-Item -Force data\\raw\\tale.mscx",
        "rm -rf data/raw/tale.mscx",
        "echo hacked > data/raw/tale.mscx",
    ):
        res_cmd = run_hook(
            {"toolCall": {"name": "run_command", "args": {"CommandLine": bad_cmd}}}
        )
        assert res_cmd["decision"] == "deny", f"Expected deny for {bad_cmd!r}"

    # Allowed: sanctioned CLI verification and pytest
    res_ok = run_hook(
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "uv run --locked python -m medtner.registry.cli verify"},
            }
        }
    )
    assert res_ok["decision"] == "allow"
