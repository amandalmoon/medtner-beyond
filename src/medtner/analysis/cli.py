"""Platform-independent CLI for MB-035A/B holistic bounded work analysis and WorkMemoryStore queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.models import WorkAnalysisBundle
from medtner.analysis.passes import (
    export_annotated_musicxml,
    render_holistic_analysis_markdown,
    run_mb035b_bounded_holistic_analysis,
    verify_work_analysis_bundle_integrity,
)
from medtner.corpus.pipeline import load_canonical_score
from medtner.motif.models import MotifBenchmarkSet
from medtner.registry.ingest import compute_file_sha256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.analysis.cli",
        description="Execute MB-035A/B multi-layer work analysis, memory queries, and annotated MusicXML export.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser(
        "analyze",
        help="Run MB-035B bounded real-score multi-pass analysis and write WorkAnalysisBundle.",
    )
    p_an.add_argument("--canonical-score", type=Path, required=True)
    p_an.add_argument("--benchmark", type=Path, default=None)
    p_an.add_argument("--output-bundle", type=Path, required=True)
    p_an.add_argument("--output-report", type=Path, default=None)
    p_an.add_argument("--output-annotated-musicxml", type=Path, default=None)
    p_an.add_argument("--null-trials", type=int, default=160)

    p_qm = sub.add_parser(
        "query-memory",
        help="Query WorkMemoryStore context for a specific movement and measure window.",
    )
    p_qm.add_argument("--bundle", type=Path, required=True)
    p_qm.add_argument("--movement-id", type=str, default="mov_1")
    p_qm.add_argument("--mc-start", type=int, required=True)
    p_qm.add_argument("--mc-end", type=int, required=True)
    p_qm.add_argument("--overlap-bars", type=int, default=2)

    p_au = sub.add_parser(
        "audit-bundle",
        help="Verify complete event accounting, coordinate locators, and capability honesty of a bundle.",
    )
    p_au.add_argument("--bundle", type=Path, required=True)
    p_au.add_argument("--canonical-score", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        score = load_canonical_score(args.canonical_score)
        can_sha, _ = compute_file_sha256(args.canonical_score)
        bench = None
        if args.benchmark is not None and args.benchmark.is_file():
            bench = MotifBenchmarkSet.model_validate(
                json.loads(args.benchmark.read_text(encoding="utf-8"))
            )

        bundle = run_mb035b_bounded_holistic_analysis(
            score,
            benchmark=bench,
            canonical_score_sha256=can_sha,
            null_trials=args.null_trials,
        )
        store = WorkMemoryStore(bundle)
        store.save(args.output_bundle)
        bundle_sha, _ = compute_file_sha256(args.output_bundle)

        report_sha = None
        if args.output_report is not None:
            args.output_report.parent.mkdir(parents=True, exist_ok=True)
            args.output_report.write_text(
                render_holistic_analysis_markdown(bundle), encoding="utf-8", newline="\n"
            )
            report_sha, _ = compute_file_sha256(args.output_report)

        ann_xml_sha = None
        if args.output_annotated_musicxml is not None:
            args.output_annotated_musicxml.parent.mkdir(parents=True, exist_ok=True)
            xml_txt = export_annotated_musicxml(score, bundle, movement_index=0)
            args.output_annotated_musicxml.write_text(xml_txt, encoding="utf-8", newline="\n")
            ann_xml_sha, _ = compute_file_sha256(args.output_annotated_musicxml)

        print(
            json.dumps(
                {
                    "status": "ok",
                    "bundle_id": bundle.bundle_id,
                    "gate_level": bundle.gate_level,
                    "discovered_motifs_count": len(bundle.discovered_motifs),
                    "graph_nodes": len(bundle.graph.nodes),
                    "graph_edges": len(bundle.graph.edges),
                    "output_bundle_sha256": bundle_sha,
                    "output_report_sha256": report_sha,
                    "output_annotated_musicxml_sha256": ann_xml_sha,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.command == "query-memory":
        store = WorkMemoryStore.load(args.bundle)
        ctx = store.query_window_context(
            movement_id=args.movement_id,
            measure_mc_start=args.mc_start,
            measure_mc_end=args.mc_end,
            overlap_bars=args.overlap_bars,
        )
        print(json.dumps(ctx, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.command == "audit-bundle":
        score = load_canonical_score(args.canonical_score)
        bundle = WorkAnalysisBundle.model_validate(
            json.loads(args.bundle.read_text(encoding="utf-8"))
        )
        audit = verify_work_analysis_bundle_integrity(bundle, score)
        print(json.dumps(audit, indent=2, sort_keys=True))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
