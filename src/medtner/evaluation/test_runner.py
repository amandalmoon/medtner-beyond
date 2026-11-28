"""Pytest execution wrapper emitting JUnit XML + cryptographically bound TestExecutionManifest (R-02)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from medtner.config import ProjectPaths
from medtner.knowledge.loader import serialize_canonical_json
from medtner.registry.ingest import compute_file_sha256

TEST_EXECUTION_MANIFEST_SCHEMA_VERSION = "1.0.0"

TRACKED_SOURCE_PREFIXES: tuple[str, ...] = (
    "src/",
    "tests/",
    "knowledge/",
    "pyproject.toml",
    "uv.lock",
    "docs/project_status_ledger.yaml",
)


def compute_tracked_source_digest(root: Path) -> str:
    """Compute a deterministic SHA-256 over all git-tracked source/test/config files affecting test outcomes."""
    proc = subprocess.run(
        ["git", "ls-files", "-z", *TRACKED_SOURCE_PREFIXES],
        cwd=str(root),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {proc.stderr.decode('utf-8', errors='replace')}")
    relpaths = sorted(p for p in proc.stdout.decode("utf-8").split("\0") if p)
    hasher = hashlib.sha256()
    for rel in relpaths:
        fpath = root / rel
        if fpath.is_file():
            file_sha, _ = compute_file_sha256(fpath)
            hasher.update(f"{rel}\t{file_sha}\n".encode("utf-8"))
        else:
            hasher.update(f"{rel}\tMISSING\n".encode("utf-8"))
    return hasher.hexdigest()


def get_git_commit_and_clean_state(root: Path) -> tuple[str | None, bool | None]:
    """Return (HEAD commit SHA, working_tree_clean) for repository root."""
    head_p = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    commit_sha = head_p.stdout.strip() if head_p.returncode == 0 else None
    stat_p = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    clean = (len(stat_p.stdout.strip()) == 0) if stat_p.returncode == 0 else None
    return commit_sha, clean


class _NodeOutcomeRecorder:
    """In-process pytest plugin capturing exact pytest node IDs and final test outcomes (R-02)."""

    def __init__(self) -> None:
        self.outcomes: dict[str, str] = {}

    def pytest_runtest_logreport(self, report: Any) -> None:
        nodeid = str(report.nodeid)
        if report.when == "setup":
            if report.skipped:
                self.outcomes[nodeid] = "skipped"
            elif report.failed:
                self.outcomes[nodeid] = "error"
        elif report.when == "call":
            if report.passed:
                self.outcomes[nodeid] = "passed"
            elif report.failed:
                self.outcomes[nodeid] = "failed"
            elif report.skipped:
                self.outcomes[nodeid] = "skipped"
        elif report.when == "teardown" and report.failed:
            self.outcomes[nodeid] = "error"


def run_pytest_with_manifest(
    *,
    paths: ProjectPaths,
    junit_xml_path: Path,
    manifest_path: Path,
    extra_pytest_args: list[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run pytest in the same execution path and emit both JUnit XML and TestExecutionManifest."""
    junit_xml_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    commit_sha, working_tree_clean = get_git_commit_and_clean_state(paths.root)
    tracked_source_digest = compute_tracked_source_digest(paths.root)
    uv_lock_path = paths.root / "uv.lock"
    lockfile_sha = compute_file_sha256(uv_lock_path)[0] if uv_lock_path.is_file() else None

    pytest_args = [*(extra_pytest_args or ["-v"]), f"--junitxml={junit_xml_path}"]
    recorder = _NodeOutcomeRecorder()

    old_cwd = Path.cwd()
    try:
        os.chdir(paths.root)
        exit_code = int(pytest.main(pytest_args, plugins=[recorder]))
    finally:
        os.chdir(old_cwd)

    junit_sha = compute_file_sha256(junit_xml_path)[0] if junit_xml_path.is_file() else None
    is_ci = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"

    manifest: dict[str, Any] = {
        "schema_name": "medtner.test_execution_manifest",
        "schema_version": TEST_EXECUTION_MANIFEST_SCHEMA_VERSION,
        "commit_sha": commit_sha,
        "tracked_source_digest_sha256": tracked_source_digest,
        "working_tree_clean": working_tree_clean,
        "lockfile_sha256": lockfile_sha,
        "junit_xml_relpath": str(junit_xml_path),
        "junit_xml_sha256": junit_sha,
        "python_version": platform.python_version(),
        "operating_system": platform.system(),
        "pytest_command": [sys.executable, "-m", "pytest", *pytest_args],
        "ci_environment": "github_actions" if is_ci else "local",
        "ci_run_id": os.environ.get("GITHUB_RUN_ID"),
        "ci_job_id": os.environ.get("GITHUB_JOB"),
        "ci_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "test_exit_code": exit_code,
        "executed_node_outcomes": dict(sorted(recorder.outcomes.items())),
        "summary_counts": {
            "total": len(recorder.outcomes),
            "passed": sum(1 for v in recorder.outcomes.values() if v == "passed"),
            "failed": sum(1 for v in recorder.outcomes.values() if v == "failed"),
            "skipped": sum(1 for v in recorder.outcomes.values() if v == "skipped"),
            "error": sum(1 for v in recorder.outcomes.values() if v == "error"),
        },
    }
    manifest_path.write_text(serialize_canonical_json(manifest), encoding="utf-8", newline="\n")
    return exit_code, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.evaluation.test_runner",
        description="Run pytest and emit JUnit XML + cryptographically bound TestExecutionManifest (R-02).",
    )
    parser.add_argument("--root", type=Path, default=None, help="Repository root override.")
    parser.add_argument(
        "--junit-xml",
        type=Path,
        default=Path("artifacts/reports/pytest_junit.xml"),
        help="Path for JUnit XML output.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts/reports/test_execution_manifest.json"),
        help="Path for TestExecutionManifest JSON output.",
    )
    parser.add_argument(
        "pytest_args",
        nargs="*",
        help="Optional arguments forwarded to pytest (defaults to -v).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)
    junit_path = args.junit_xml if args.junit_xml.is_absolute() else (paths.root / args.junit_xml)
    manifest_path = args.manifest if args.manifest.is_absolute() else (paths.root / args.manifest)
    exit_code, manifest = run_pytest_with_manifest(
        paths=paths,
        junit_xml_path=junit_path,
        manifest_path=manifest_path,
        extra_pytest_args=args.pytest_args or ["-v"],
    )
    print(json.dumps(manifest["summary_counts"], indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
