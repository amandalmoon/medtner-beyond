"""CLI for auditing canonical knowledge SSOT, exporting JSON Schemas, and rebuilding SQLite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medtner.config import ProjectPaths
from medtner.evidence.verifier import verify_knowledge_evidence_integrity
from medtner.exceptions import MedtnerError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import (
    build_coverage_summary,
    compute_knowledge_tree_sha256,
    generate_json_schemas,
    load_knowledge_bundle,
    serialize_canonical_json,
)
from medtner.registry.ingest import assert_raw_corpus_intact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.knowledge.cli",
        description="Audit canonical knowledge SSOT, export JSON schemas, and rebuild derived SQLite index.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Repository root override.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "export-schemas",
        help="Export CanonicalScore and KnowledgeBundle JSON Schemas to knowledge/schemas/.",
    )
    sub.add_parser(
        "build-index",
        help="Rebuild derived SQLite index and technique_coverage.json from canonical YAML SSOT.",
    )
    p_audit = sub.add_parser(
        "audit",
        help="Verify SSOT integrity, schema sync, raw corpus hashes, and epistemic rules.",
    )
    p_audit.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild derived SQLite index if missing before running read-only sync check.",
    )
    return parser


def export_schemas_to_disk(paths: ProjectPaths) -> list[Path]:
    paths.schemas_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, schema_obj in generate_json_schemas().items():
        target = paths.schemas_dir / filename
        target.write_text(serialize_canonical_json(schema_obj), encoding="utf-8", newline="\n")
        written.append(target)
    return written


def write_coverage_summary_to_disk(paths: ProjectPaths) -> Path:
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    tree_sha = compute_knowledge_tree_sha256(paths.knowledge_dir)
    summary = build_coverage_summary(bundle, tree_sha)
    paths.coverage_dir.mkdir(parents=True, exist_ok=True)
    cov_path = paths.coverage_dir / "technique_coverage.json"
    cov_path.write_text(serialize_canonical_json(summary), encoding="utf-8", newline="\n")
    return cov_path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)

    try:
        if args.command == "export-schemas":
            written = export_schemas_to_disk(paths)
            print(json.dumps({"written_schemas": [str(p) for p in written]}, indent=2))
            return 0

        if args.command == "build-index":
            assert_raw_corpus_intact(paths.raw_dir)
            bundle, tree_sha = rebuild_sqlite_index(
                knowledge_dir=paths.knowledge_dir,
                sqlite_path=paths.sqlite_index_path,
                annotations_dir=paths.annotations_dir,
                experiments_dir=paths.experiments_dir,
                analyses_dir=paths.analyses_dir,
            )
            cov_path = write_coverage_summary_to_disk(paths)
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "knowledge_tree_sha256": tree_sha,
                        "sqlite_index_path": str(paths.sqlite_index_path),
                        "coverage_summary_path": str(cov_path),
                        "techniques_indexed": len(bundle.techniques),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "audit":
            assert_raw_corpus_intact(paths.raw_dir)
            bundle = load_knowledge_bundle(paths.knowledge_dir)
            evidence_summary = verify_knowledge_evidence_integrity(bundle, paths.raw_dir)
            tree_sha = compute_knowledge_tree_sha256(paths.knowledge_dir)

            # Verify JSON schemas match in-code models
            for filename, expected_schema in generate_json_schemas().items():
                schema_file = paths.schemas_dir / filename
                if not schema_file.is_file():
                    print(f"ERROR: Missing schema file {schema_file}", file=sys.stderr)
                    return 2
                expected_text = serialize_canonical_json(expected_schema)
                actual_text = (
                    schema_file.read_text(encoding="utf-8")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                )
                if actual_text != expected_text:
                    print(
                        f"ERROR: Schema file {schema_file} is out of date with Python models.",
                        file=sys.stderr,
                    )
                    return 2

            # Verify coverage summary matches canonical YAML SSOT
            cov_path = paths.coverage_dir / "technique_coverage.json"
            expected_cov = serialize_canonical_json(build_coverage_summary(bundle, tree_sha))
            if not cov_path.is_file():
                print(f"ERROR: Missing derived coverage file {cov_path}", file=sys.stderr)
                return 2
            actual_cov = (
                cov_path.read_text(encoding="utf-8")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
            if actual_cov != expected_cov:
                print(
                    f"ERROR: {cov_path} is out of sync with canonical knowledge YAML.",
                    file=sys.stderr,
                )
                return 2

            if args.rebuild_index or not paths.sqlite_index_path.is_file():
                rebuild_sqlite_index(
                    knowledge_dir=paths.knowledge_dir,
                    sqlite_path=paths.sqlite_index_path,
                    annotations_dir=paths.annotations_dir,
                    experiments_dir=paths.experiments_dir,
                    analyses_dir=paths.analyses_dir,
                )

            reader = KnowledgeIndexReader(
                sqlite_path=paths.sqlite_index_path,
                knowledge_dir=paths.knowledge_dir,
                annotations_dir=paths.annotations_dir,
                experiments_dir=paths.experiments_dir,
                analyses_dir=paths.analyses_dir,
            )
            reader.assert_in_sync()

            verified_lit = [
                t.technique_id
                for t in bundle.techniques
                if t.coverage.literature_verification == "verified"
            ]
            verified_score = [
                t.technique_id
                for t in bundle.techniques
                if t.coverage.score_verification == "verified"
            ]

            print(
                json.dumps(
                    {
                        "status": "ok",
                        "verification_mode": evidence_summary.get("verification_mode"),
                        "verbatim_quotes_fully_verified": evidence_summary.get(
                            "verbatim_quotes_fully_verified"
                        ),
                        "knowledge_tree_sha256": tree_sha,
                        "sources_count": len(bundle.sources),
                        "claims_count": len(bundle.claims),
                        "verbatim_quotes_verified": evidence_summary["verbatim_text_quotes_verified"],
                        "techniques_count": len(bundle.techniques),
                        "verified_literature_techniques": verified_lit,
                        "verified_score_techniques": verified_score,
                    },
                    indent=2,
                )
            )
            return 0
    except MedtnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
