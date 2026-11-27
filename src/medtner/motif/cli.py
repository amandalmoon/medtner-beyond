"""CLI entrypoint for platform-independent motif lineage analysis and benchmark evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from medtner.corpus.pipeline import load_canonical_score
from medtner.motif.lineage import (
    detect_motif_lineage,
    render_motif_lineage_markdown_report,
    serialize_motif_lineage_json,
)
from medtner.motif.models import MotifBenchmarkSet, MotifSeedSpec
from medtner.registry.ingest import compute_file_sha256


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

    if args.command == "analyze":
        score = load_canonical_score(args.canonical_score)
        can_sha, _ = compute_file_sha256(args.canonical_score)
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
            raw_mscx_path=args.raw_mscx,
            rendered_midi_path=args.rendered_midi,
            rendered_pdf_path=args.rendered_pdf,
            benchmark=bench,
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
