"""Defense-in-depth raw corpus ingestion and cryptographic tamper detection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from medtner.exceptions import RawCorpusCollisionError, RawCorpusTamperError

SHA256_CHUNK_BYTES = 1024 * 1024


class RawManifestEntry(BaseModel):
    """Single immutable raw source file tracked in data/raw/manifest.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1)
    relpath: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0)
    ingested_at_utc: str = Field(min_length=1)


class RawCorpusManifest(BaseModel):
    """Cryptographic manifest of all files inside data/raw/."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0.0"
    entries: list[RawManifestEntry] = Field(default_factory=list)


def compute_file_sha256(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte length of a file."""
    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as f:
        while chunk := f.read(SHA256_CHUNK_BYTES):
            hasher.update(chunk)
            total_bytes += len(chunk)
    return hasher.hexdigest(), total_bytes


def _set_file_readonly(path: Path) -> None:
    current_mode = path.stat().st_mode
    os.chmod(path, current_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_raw_manifest(raw_dir: Path) -> RawCorpusManifest:
    """Load data/raw/manifest.json (returning an empty manifest if none exists yet)."""
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        return RawCorpusManifest()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return RawCorpusManifest.model_validate(data)


def ingest_raw_file(
    *,
    source_file: Path,
    raw_dir: Path,
    dest_relpath: str,
    source_id: str,
) -> RawManifestEntry:
    """Atomically ingest a raw file into data/raw/, refusing mutations or collisions."""
    if not source_file.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source_file}")

    # Verify existing corpus integrity before accepting new files.
    assert_raw_corpus_intact(raw_dir)

    clean_rel = Path(dest_relpath).as_posix().lstrip("/")
    if clean_rel in ("", ".", "manifest.json", ".gitkeep") or ".." in Path(clean_rel).parts:
        raise ValueError(f"Invalid destination relative path inside data/raw/: {dest_relpath!r}")

    dest_path = (raw_dir / clean_rel).resolve()
    raw_root = raw_dir.resolve()
    if raw_root not in dest_path.parents:
        raise ValueError(f"Destination {dest_path} escapes raw_dir {raw_root}.")

    src_sha, src_size = compute_file_sha256(source_file)
    manifest = load_raw_manifest(raw_dir)
    existing_by_rel = {e.relpath: e for e in manifest.entries}

    if dest_path.exists():
        existing_sha, _ = compute_file_sha256(dest_path)
        if existing_sha != src_sha:
            raise RawCorpusCollisionError(
                f"Immutable raw file already exists at {clean_rel!r} with SHA-256 "
                f"{existing_sha}, refusing overwrite with {src_sha}."
            )
        if clean_rel in existing_by_rel and existing_by_rel[clean_rel].source_id == source_id:
            return existing_by_rel[clean_rel]

    staging_dir = raw_dir / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_file = staging_dir / f"ingest_{uuid.uuid4().hex}.tmp"

    try:
        with source_file.open("rb") as src_f, staged_file.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=SHA256_CHUNK_BYTES)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        staged_sha, staged_size = compute_file_sha256(staged_file)
        if staged_sha != src_sha or staged_size != src_size:
            raise RawCorpusTamperError(
                f"Staging verification failed for {source_file}: expected {src_sha}, got {staged_sha}."
            )

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if not dest_path.exists():
            os.replace(staged_file, dest_path)
        _set_file_readonly(dest_path)
    finally:
        if staged_file.exists():
            staged_file.unlink(missing_ok=True)

    new_entry = RawManifestEntry(
        source_id=source_id,
        relpath=clean_rel,
        sha256=src_sha,
        size_bytes=src_size,
        ingested_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    updated_entries = [e for e in manifest.entries if e.relpath != clean_rel]
    updated_entries.append(new_entry)
    updated_entries.sort(key=lambda e: e.relpath)

    updated_manifest = RawCorpusManifest(
        schema_version=manifest.schema_version,
        entries=updated_entries,
    )
    _atomic_write_json(raw_dir / "manifest.json", updated_manifest.model_dump(mode="json"))
    return new_entry


def _load_non_redistributable_relpaths(raw_dir: Path) -> set[str]:
    """Resolve registered local_relpaths marked non-redistributable in canonical sources.yaml."""
    sources_yaml = raw_dir.resolve().parent.parent / "knowledge/catalogue/sources.yaml"
    if not sources_yaml.is_file():
        return set()
    payload = yaml.safe_load(sources_yaml.read_text(encoding="utf-8")) or {}
    allowed_missing: set[str] = set()
    for src in payload.get("sources") or []:
        rel = src.get("local_relpath")
        if rel and src.get("redistribution_allowed") is not True:
            allowed_missing.add(Path(str(rel)).as_posix().lstrip("/"))
    return allowed_missing


def verify_raw_corpus_integrity(
    raw_dir: Path,
    *,
    allow_missing_non_redistributable: bool | None = None,
) -> list[str]:
    """Return a list of integrity violations (empty if all raw files and hashes match)."""
    if not raw_dir.exists():
        return []

    allow_public_omission = (
        allow_missing_non_redistributable
        if allow_missing_non_redistributable is not None
        else (os.environ.get("MEDTNER_PUBLIC_CHECKOUT") == "1")
    )
    allowed_missing = (
        _load_non_redistributable_relpaths(raw_dir) if allow_public_omission else set()
    )

    manifest = load_raw_manifest(raw_dir)
    violations: list[str] = []
    manifest_by_rel = {entry.relpath: entry for entry in manifest.entries}

    for relpath, entry in manifest_by_rel.items():
        file_path = raw_dir / relpath
        if not file_path.is_file():
            if relpath in allowed_missing:
                continue
            violations.append(
                f"MISSING_RAW_FILE: {relpath} (expected sha256={entry.sha256})"
            )
            continue
        actual_sha, actual_size = compute_file_sha256(file_path)
        if actual_sha != entry.sha256 or actual_size != entry.size_bytes:
            violations.append(
                f"HASH_MISMATCH: {relpath} expected sha256={entry.sha256} ({entry.size_bytes}B), "
                f"got sha256={actual_sha} ({actual_size}B)"
            )

    # Also detect untracked rogue files placed inside data/raw/ bypassing ingestion.
    ignored_names = {"manifest.json", ".gitkeep"}
    for file_path in sorted(raw_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(raw_dir).parts
        if rel_parts[0] == ".staging":
            continue
        if file_path.name in ignored_names and len(rel_parts) == 1:
            continue
        if file_path.name == ".gitkeep":
            continue
        rel_posix = file_path.relative_to(raw_dir).as_posix()
        if rel_posix not in manifest_by_rel:
            violations.append(f"UNREGISTERED_RAW_FILE: {rel_posix}")

    return violations


def assert_raw_corpus_intact(
    raw_dir: Path,
    *,
    allow_missing_non_redistributable: bool | None = None,
) -> RawCorpusManifest:
    """Fail-closed check raising RawCorpusTamperError immediately upon any violation."""
    violations = verify_raw_corpus_integrity(
        raw_dir,
        allow_missing_non_redistributable=allow_missing_non_redistributable,
    )
    if violations:
        joined = "; ".join(violations)
        raise RawCorpusTamperError(
            f"Raw corpus integrity check failed — halting execution: {joined}"
        )
    return load_raw_manifest(raw_dir)
