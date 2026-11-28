"""CLI entrypoint for platform-independent motif lineage analysis and benchmark evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.corpus.pipeline import load_canonical_score_with_provenance
from medtner.exceptions import MedtnerError
from medtner.motif.lineage import (
    detect_motif_lineage,
    render_motif_lineage_markdown_report,
    serialize_motif_lineage_json,
)
from medtner.motif.models import MotifBenchmarkSet, MotifSeedSpec
from medtner.registry.ingest import assert_raw_corpus_intact, compute_file_sha256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.motif.cli",
        description="Analyze candidate motif lineage and evaluate precision/recall over CanonicalScore.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze_p = sub.add_parser(
        "analyze",
        help="Run motif lineage detection from curated seeds or a benchmark JSON file.",
    )
    analyze_p.add_argument("--canonical-score", type=Path, required=True)
    analyze_p.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="Path to MotifBenchmarkSet JSON containing curated seeds and labeled cases.",
    )
    analyze_p.add_argument("--output-json", type=Path, required=True)
    analyze_p.add_argument("--output-report", type=Path, default=None)
    analyze_p.add_argument("--raw-mscx", type=Path, default=None)
    analyze_p.add_argument("--rendered-midi", type=Path, default=None)
    analyze_p.add_argument("--rendered-pdf", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root()

    try:
        assert_raw_corpus_intact(paths.raw_dir)
        if args.command == "analyze":
            score, can_sha, sem_digest, _ = load_canonical_score_with_provenance(
                args.canonical_score
            )
            in_paths = [p for p in (args.canonical_score, args.benchmark, args.raw_mscx) if p is not None]
            assert_safe_output_path(
                args.output_json,
                paths,
                input_paths=in_paths,
                is_synthetic_fixture=score.is_synthetic_fixture,
            )
            if args.output_report is not None:
                assert_safe_output_path(
                    args.output_report,
                    paths,
                    input_paths=in_paths,
                    is_synthetic_fixture=score.is_synthetic_fixture,
                )

            work_genre: str | None = None
            if not score.is_synthetic_fixture and paths.catalogue_dir.is_dir():
                from medtner.knowledge.loader import load_knowledge_bundle

                kb = load_knowledge_bundle(paths.knowledge_dir)
                w_match = next((w for w in kb.works if w.work_id == score.work_id), None)
                if w_match is not None:
                    work_genre = w_match.genre

            raw_bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
            if "cases" in raw_bench:
                bench = MotifBenchmarkSet.model_validate(raw_bench)
                seeds = bench.seeds
            else:
                bench = None
                seeds = [MotifSeedSpec.model_validate(s) for s in raw_bench["seeds"]]

            artifact = detect_motif_lineage(
                score=score,
                seeds=seeds,
                canonical_score_sha256=can_sha,
                canonical_semantic_digest=sem_digest,
                raw_mscx_path=args.raw_mscx,
                rendered_midi_path=args.rendered_midi,
                rendered_pdf_path=args.rendered_pdf,
                benchmark=bench,
                work_genre=work_genre,
            )

            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                serialize_motif_lineage_json(artifact), encoding="utf-8", newline="\n"
            )
            json_sha, _ = compute_file_sha256(args.output_json)

            md_sha = None
            if args.output_report is not None:
                args.output_report.parent.mkdir(parents=True, exist_ok=True)
                args.output_report.write_text(
                    render_motif_lineage_markdown_report(artifact),
                    encoding="utf-8",
                    newline="\n",
                )
                md_sha, _ = compute_file_sha256(args.output_report)

            summary = {
                "status": "ok",
                "work_id": artifact.work_id,
                "edition_id": artifact.edition_id,
                "repeat_verification_status": artifact.repeat_verification_status,
                "seeds_count": len(artifact.seeds),
                "candidate_occurrences_count": len(artifact.candidate_occurrences),
                "transformation_edges_count": len(artifact.transformation_edges),
                "false_positives_recorded": len(artifact.false_positives_and_counterexamples),
                "is_dag": artifact.graph_topology_summary["is_directed_acyclic_graph"],
                "benchmark_evaluation": (
                    artifact.benchmark_evaluation.model_dump(mode="json")
                    if artifact.benchmark_evaluation
                    else None
                ),
                "output_json_sha256": json_sha,
                "output_report_sha256": md_sha,
            }
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
    except (MedtnerError, FileNotFoundError, ValueError) as exc:
        import sys

        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
