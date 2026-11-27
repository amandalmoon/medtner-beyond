"""CLI entrypoint for running Medtner Beyond regression evaluation gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medtner.config import ProjectPaths
from medtner.evaluation.regression import run_regression_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.evaluation.cli",
        description="Run provenance-complete regression gate evaluation.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Repository root override.")
    parser.add_argument("--gate", type=str, default="MB-001", help="Ticket gate identifier.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output report path (defaults to artifacts/reports/<gate>_regression_report.json).",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip invoking pytest subprocess (useful when called from inside a test).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)
    report = run_regression_gate(
        paths=paths,
        gate_id=args.gate,
        run_pytest=not args.skip_pytest,
        output_report_path=args.output,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
