"""CLI for verifying verbatim primary-source philosophy evidence and querying technique profiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medtner.config import ProjectPaths
from medtner.evidence.verifier import (
    query_technique_evidence_profile,
    verify_knowledge_evidence_integrity,
)
from medtner.exceptions import MedtnerError
from medtner.knowledge.loader import load_knowledge_bundle
from medtner.registry.ingest import assert_raw_corpus_intact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.evidence.cli",
        description="Verify primary-source philosophy quotes/locators and query technique evidence.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Repository root override.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "verify",
        help="Verify verbatim text quotes, line locators, SHA-256 hashes, and mediation rules.",
    )
    p_query = sub.add_parser(
        "query",
        help="Query linked philosophy/musicological claims and constraints for a technique ID.",
    )
    p_query.add_argument("--technique-id", required=True, help="Canonical technique_id to inspect.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)

    try:
        assert_raw_corpus_intact(paths.raw_dir)
        bundle = load_knowledge_bundle(paths.knowledge_dir)

        if args.command == "verify":
            summary = verify_knowledge_evidence_integrity(bundle, paths.raw_dir)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.command == "query":
            verify_knowledge_evidence_integrity(bundle, paths.raw_dir)
            profile = query_technique_evidence_profile(bundle, args.technique_id)
            print(json.dumps(profile, indent=2, ensure_ascii=False))
            return 0
    except (MedtnerError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
