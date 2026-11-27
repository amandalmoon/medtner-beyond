"""CLI for atomic raw corpus ingestion and cryptographic integrity verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medtner.config import ProjectPaths
from medtner.exceptions import MedtnerError
from medtner.registry.ingest import assert_raw_corpus_intact, ingest_raw_file

EXIT_TAMPER_OR_ERROR = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.registry.cli",
        description="Atomic SHA-256 raw corpus ingestion and integrity verification.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Atomically ingest a raw source file.")
    p_ingest.add_argument("--source-file", type=Path, required=True)
    p_ingest.add_argument("--dest-relpath", type=str, required=True)
    p_ingest.add_argument("--source-id", type=str, required=True)

    sub.add_parser("verify", help="Verify SHA-256 integrity of all registered raw files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)

    try:
        if args.command == "ingest":
            entry = ingest_raw_file(
                source_file=args.source_file,
                raw_dir=paths.raw_dir,
                dest_relpath=args.dest_relpath,
                source_id=args.source_id,
            )
            print(json.dumps(entry.model_dump(mode="json"), indent=2))
            return 0

        if args.command == "verify":
            manifest = assert_raw_corpus_intact(paths.raw_dir)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "verified_files": len(manifest.entries),
                        "manifest_path": str(paths.raw_manifest_path),
                    },
                    indent=2,
                )
            )
            return 0
    except MedtnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_TAMPER_OR_ERROR
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
