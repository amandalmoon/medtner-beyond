"""Provenance-complete regression gate runner for Medtner Beyond."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medtner import (
    CANONICAL_SCORE_SCHEMA_VERSION,
    KNOWLEDGE_LEDGER_SCHEMA_VERSION,
    SQLITE_INDEX_SCHEMA_VERSION,
    __version__,
)
from medtner.config import ProjectPaths, find_default_soundfont, find_musescore_bin
from medtner.exceptions import MedtnerError, ToolNotFoundError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import (
    build_coverage_summary,
    compute_knowledge_tree_sha256,
    generate_json_schemas,
    load_knowledge_bundle,
    serialize_canonical_json,
)
from medtner.registry.ingest import assert_raw_corpus_intact, compute_file_sha256
from medtner.rendering.musescore import query_musescore_version


def _run_git_info(root: Path) -> dict[str, Any]:
    git_bin = shutil.which("git")
    if not git_bin:
        return {"git_available": False, "commit": None, "branch": None, "is_dirty": None}

    commit_proc = subprocess.run(
        [git_bin, "rev-parse", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "UNCOMMITTED"

    branch_proc = subprocess.run(
        [git_bin, "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else "HEAD"

    status_proc = subprocess.run(
        [git_bin, "status", "--porcelain"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    is_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else True
    return {
        "git_available": True,
        "commit": commit,
        "branch": branch,
        "is_dirty": is_dirty,
    }


def _collect_environment_metadata() -> dict[str, Any]:
    uv_bin = shutil.which("uv")
    uv_ver = None
    if uv_bin:
        p = subprocess.run([uv_bin, "--version"], capture_output=True, text=True, check=False)
        if p.returncode == 0:
            uv_ver = p.stdout.strip()

    try:
        ms_bin = find_musescore_bin()
        ms_ver = query_musescore_version(ms_bin)
        ms_bin_str: str | None = str(ms_bin)
    except (ToolNotFoundError, MedtnerError):
        ms_bin_str = None
        ms_ver = None

    sf = find_default_soundfont()
    return {
        "os_system": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "medtner_package_version": __version__,
        "uv_version": uv_ver,
        "musescore_bin": ms_bin_str,
        "musescore_version": ms_ver,
        "default_soundfont": str(sf) if sf else None,
    }


def _collect_artifact_hashes(paths: ProjectPaths, report_path: Path | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    resolved_report = report_path.resolve() if report_path else None

    # Track canonical normalized research scores in data/canonical/
    if paths.canonical_scores_dir.is_dir():
        for cpath in sorted(paths.canonical_scores_dir.rglob("*.json")):
            rel = cpath.relative_to(paths.root).as_posix()
            sha256, size_bytes = compute_file_sha256(cpath)
            items.append(
                {
                    "relpath": rel,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "data_classification": "research_canonical_score",
                }
            )

    if not paths.artifacts_dir.is_dir():
        return items

    for fpath in sorted(paths.artifacts_dir.rglob("*")):
        if not fpath.is_file() or fpath.name == ".gitkeep":
            continue
        if resolved_report is not None and fpath.resolve() == resolved_report:
            continue
        rel = fpath.relative_to(paths.root).as_posix()
        sha256, size_bytes = compute_file_sha256(fpath)
        if rel.startswith("artifacts/synthetic_smoke/"):
            classification = "synthetic_test"
        elif rel.startswith("artifacts/reports/"):
            classification = "derived_report"
        else:
            classification = "research_artifact"
        items.append(
            {
                "relpath": rel,
                "sha256": sha256,
                "size_bytes": size_bytes,
                "data_classification": classification,
            }
        )
    return items


def run_regression_gate(
    *,
    paths: ProjectPaths,
    gate_id: str = "MB-001",
    run_pytest: bool = True,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute regression verification gate and emit a full provenance report."""
    checks: list[dict[str, Any]] = []
    overall_passed = True

    def record_check(name: str, passed: bool, details: str) -> None:
        nonlocal overall_passed
        if not passed:
            overall_passed = False
        checks.append({"check": name, "passed": passed, "details": details})

    # 1. Dependency lock verification
    uv_lock_path = paths.root / "uv.lock"
    if uv_lock_path.is_file():
        uv_lock_sha, uv_lock_bytes = compute_file_sha256(uv_lock_path)
        record_check("uv_lock_present", True, f"sha256={uv_lock_sha} ({uv_lock_bytes}B)")
    else:
        uv_lock_sha, uv_lock_bytes = None, 0
        record_check("uv_lock_present", False, "uv.lock missing at repository root")

    # 2. Raw corpus integrity check
    try:
        raw_manifest = assert_raw_corpus_intact(paths.raw_dir)
        record_check(
            "raw_corpus_integrity",
            True,
            f"verified {len(raw_manifest.entries)} registered raw files",
        )
    except MedtnerError as exc:
        record_check("raw_corpus_integrity", False, str(exc))

    # 3. Canonical Knowledge SSOT + Epistemic integrity check
    knowledge_tree_sha: str | None = None
    try:
        bundle = load_knowledge_bundle(paths.knowledge_dir)
        knowledge_tree_sha = compute_knowledge_tree_sha256(paths.knowledge_dir)

        # Ensure synthetic data never leaked into canonical research knowledge
        synthetic_leaks = [
            w.work_id
            for w in bundle.works
            if "DUMMY" in w.work_id.upper() or "SYNTHETIC" in w.work_id.upper()
        ]
        if synthetic_leaks:
            record_check(
                "research_synthetic_data_isolation",
                False,
                f"Synthetic work IDs found in canonical knowledge: {synthetic_leaks}",
            )
        else:
            record_check(
                "research_synthetic_data_isolation",
                True,
                "Canonical knowledge contains zero synthetic/dummy records",
            )

        record_check(
            "knowledge_ssot_and_epistemic_integrity",
            True,
            f"tree_sha256={knowledge_tree_sha}; techniques={len(bundle.techniques)}",
        )
    except MedtnerError as exc:
        bundle = None
        record_check("knowledge_ssot_and_epistemic_integrity", False, str(exc))

    # 4. JSON Schema & Coverage Summary sync check
    if bundle is not None and knowledge_tree_sha is not None:
        schema_mismatches: list[str] = []
        for fname, expected_obj in generate_json_schemas().items():
            fpath = paths.schemas_dir / fname
            if not fpath.is_file():
                schema_mismatches.append(f"missing:{fname}")
                continue
            actual = fpath.read_text(encoding="utf-8").replace("\r\n", "\n")
            if actual != serialize_canonical_json(expected_obj):
                schema_mismatches.append(f"drift:{fname}")
        cov_file = paths.coverage_dir / "technique_coverage.json"
        expected_cov = serialize_canonical_json(
            build_coverage_summary(bundle, knowledge_tree_sha)
        )
        if not cov_file.is_file():
            schema_mismatches.append("missing:technique_coverage.json")
        elif cov_file.read_text(encoding="utf-8").replace("\r\n", "\n") != expected_cov:
            schema_mismatches.append("drift:technique_coverage.json")

        record_check(
            "derived_schemas_and_coverage_in_sync",
            len(schema_mismatches) == 0,
            "ok" if not schema_mismatches else ", ".join(schema_mismatches),
        )

    # 5. Derived SQLite index rebuild & read-only sync verification
    try:
        if not paths.sqlite_index_path.is_file():
            rebuild_sqlite_index(
                knowledge_dir=paths.knowledge_dir,
                sqlite_path=paths.sqlite_index_path,
                annotations_dir=paths.annotations_dir,
                experiments_dir=paths.experiments_dir,
            )
        reader = KnowledgeIndexReader(
            sqlite_path=paths.sqlite_index_path,
            knowledge_dir=paths.knowledge_dir,
        )
        synced_sha = reader.assert_in_sync()
        record_check("derived_sqlite_index_sync", True, f"in_sync_sha256={synced_sha}")
    except MedtnerError as exc:
        record_check("derived_sqlite_index_sync", False, str(exc))

    # 6. Automated pytest execution
    pytest_summary: dict[str, Any] = {
        "invoked": run_pytest,
        "exit_code": None,
        "duration_seconds": None,
        "summary_line": None,
    }
    if run_pytest:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(paths.root),
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        summary_line = lines[-1] if lines else (proc.stderr or "").strip()
        pytest_summary = {
            "invoked": True,
            "exit_code": proc.returncode,
            "duration_seconds": elapsed,
            "summary_line": summary_line,
        }
        record_check(
            "pytest_suite_green",
            proc.returncode == 0,
            f"exit_code={proc.returncode}; {summary_line}",
        )

    cov_sha = None
    cov_path = paths.coverage_dir / "technique_coverage.json"
    if cov_path.is_file():
        cov_sha, _ = compute_file_sha256(cov_path)

    raw_manifest_sha = None
    if paths.raw_manifest_path.is_file():
        raw_manifest_sha, _ = compute_file_sha256(paths.raw_manifest_path)

    target_report = output_report_path or (
        paths.reports_dir / f"{gate_id.lower().replace('-', '')}_regression_report.json"
    )
    artifact_hashes = _collect_artifact_hashes(paths, target_report)

    report: dict[str, Any] = {
        "schema_name": "medtner.regression_gate_report",
        "schema_version": "1.0.0",
        "gate_id": gate_id,
        "gate_passed": overall_passed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": _collect_environment_metadata(),
        "vcs": _run_git_info(paths.root),
        "dependency_lock": {
            "relpath": "uv.lock",
            "sha256": uv_lock_sha,
            "size_bytes": uv_lock_bytes,
        },
        "schema_versions": {
            "canonical_score": CANONICAL_SCORE_SCHEMA_VERSION,
            "knowledge_ledger": KNOWLEDGE_LEDGER_SCHEMA_VERSION,
            "sqlite_index": SQLITE_INDEX_SCHEMA_VERSION,
        },
        "ssot_hashes": {
            "knowledge_tree_sha256": knowledge_tree_sha,
            "technique_coverage_sha256": cov_sha,
            "raw_manifest_sha256": raw_manifest_sha,
        },
        "checks": checks,
        "pytest_summary": pytest_summary,
        "artifact_hashes": artifact_hashes,
    }

    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(serialize_canonical_json(report), encoding="utf-8", newline="\n")
    return report
