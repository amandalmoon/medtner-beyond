"""Platform-independent CLI for MB-035A/B holistic bounded work analysis, memory queries, and bijective bundle audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.models import WorkAnalysisBundle
from medtner.analysis.passes import (
    export_annotated_movements_to_musicxml,
    export_annotated_musicxml,
    load_reference_analysis_annotation,
    render_holistic_analysis_markdown,
    run_mb035b_bounded_holistic_analysis,
    verify_work_analysis_bundle_integrity,
)
from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.corpus.pipeline import (
    load_canonical_score_with_provenance,
    verify_score_against_ssot_and_raw_manifest,
)
from medtner.exceptions import MedtnerError
from medtner.knowledge.loader import load_knowledge_bundle
from medtner.motif.models import MotifBenchmarkSet
from medtner.registry.ingest import assert_raw_corpus_intact, compute_file_sha256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.analysis.cli",
        description="Execute MB-035A/B multi-layer work analysis, memory queries, and annotated MusicXML export.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Optional repository root override.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser(
        "analyze",
        help="Run MB-035B bounded real-score multi-pass analysis and write WorkAnalysisBundle.",
    )
    p_an.add_argument("--canonical-score", type=Path, required=True)
    p_an.add_argument("--benchmark", type=Path, default=None)
    p_an.add_argument(
        "--mode",
        choices=("seedless_only", "curated_retrieval", "reconciliation"),
        default="reconciliation",
    )
    p_an.add_argument("--reference-annotation", type=Path, default=None)
    p_an.add_argument(
        "--reference-mode",
        choices=("exclude", "compare_only", "attach_tagged_reference"),
        default="exclude",
    )
    p_an.add_argument("--output-bundle", type=Path, required=True)
    p_an.add_argument("--output-report", type=Path, default=None)
    p_an.add_argument("--output-annotated-musicxml", type=Path, default=None)
    p_an.add_argument("--movement-index", type=int, default=None)
    p_an.add_argument("--output-annotated-dir", type=Path, default=None)
    p_an.add_argument("--null-trials", type=int, default=160)
    p_an.add_argument("--rng-seed", type=int, default=2601)

    p_qm = sub.add_parser(
        "query-memory",
        help="Query WorkMemoryStore context for a specific work, edition, movement, and measure window.",
    )
    p_qm.add_argument("--bundle", type=Path, required=True)
    p_qm.add_argument("--work-id", type=str, default=None)
    p_qm.add_argument("--edition-id", type=str, default=None)
    p_qm.add_argument("--score-version-id", type=str, default=None)
    p_qm.add_argument("--movement-id", type=str, default="mov_1")
    p_qm.add_argument("--part-id", type=str, default=None)
    p_qm.add_argument("--staff-number", type=int, default=None)
    p_qm.add_argument("--voice-id", type=str, default=None)
    p_qm.add_argument("--mc-start", type=int, required=True)
    p_qm.add_argument("--mc-end", type=int, required=True)
    p_qm.add_argument("--overlap-bars", type=int, default=2)

    p_au = sub.add_parser(
        "audit-bundle",
        help="Verify complete bijective event accounting, coordinate locators, hashes, and capability honesty of a bundle.",
    )
    p_au.add_argument("--bundle", type=Path, required=True)
    p_au.add_argument("--canonical-score", type=Path, required=True)
    p_au.add_argument("--require-zero-stale", action="store_true")

    p_rs = sub.add_parser(
        "resolve-stale",
        help="Record an upstream-digest-bound stale review resolution for a specific entity in a bundle.",
    )
    p_rs.add_argument("--bundle", type=Path, required=True)
    p_rs.add_argument(
        "--canonical-score",
        type=Path,
        default=None,
        help="CanonicalScore JSON required for coordinate_revalidation and deterministic_reexecution.",
    )
    p_rs.add_argument(
        "--entity-kind",
        choices=("node", "deep_event", "choice_study"),
        required=True,
    )
    p_rs.add_argument("--entity-id", type=str, required=True)
    p_rs.add_argument("--invalidation-id", type=str, required=True)
    p_rs.add_argument(
        "--resolution-method",
        choices=(
            "coordinate_revalidation",
            "deterministic_reexecution",
            "curator_reassessment",
            "independent_human_review",
        ),
        default="curator_reassessment",
    )
    p_rs.add_argument(
        "--reviewer-type",
        choices=("automated_verifier", "project_curator", "independent_human_reviewer"),
        default=None,
    )
    p_rs.add_argument("--reviewer-id", type=str, required=True)
    p_rs.add_argument("--reexecution-function-ref", type=str, default=None)
    p_rs.add_argument("--review-evidence-ref", type=str, default=None)
    p_rs.add_argument("--unchanged-rationale", type=str, default=None)
    p_rs.add_argument("--outcome-summary", type=str, required=True)
    p_rs.add_argument("--output-bundle", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)

    try:
        assert_raw_corpus_intact(paths.raw_dir)

        if args.command == "analyze":
            score, can_sha, sem_digest, was_migrated = load_canonical_score_with_provenance(
                args.canonical_score
            )
            if was_migrated and not score.is_synthetic_fixture:
                raise ValueError(
                    f"Refusing to analyze legacy unmigrated CanonicalScore file {args.canonical_score}; "
                    "re-normalize from raw source into v1.2.0 first so byte SHA-256 matches canonical schema."
                )
            verify_score_against_ssot_and_raw_manifest(score, paths)

            in_files = [
                p
                for p in (args.canonical_score, args.benchmark, args.reference_annotation)
                if p is not None
            ]
            assert_safe_output_path(
                args.output_bundle,
                paths,
                input_paths=in_files,
                is_synthetic_fixture=score.is_synthetic_fixture,
            )
            if args.output_report is not None:
                assert_safe_output_path(
                    args.output_report,
                    paths,
                    input_paths=in_files,
                    is_synthetic_fixture=score.is_synthetic_fixture,
                )
            if args.output_annotated_musicxml is not None:
                assert_safe_output_path(
                    args.output_annotated_musicxml,
                    paths,
                    input_paths=in_files,
                    is_synthetic_fixture=score.is_synthetic_fixture,
                )

            bench = None
            if args.benchmark is not None and args.benchmark.is_file():
                bench = MotifBenchmarkSet.model_validate(
                    json.loads(args.benchmark.read_text(encoding="utf-8"))
                )
            ref_ann = None
            if args.reference_annotation is not None and args.reference_annotation.is_file():
                ref_ann = load_reference_analysis_annotation(args.reference_annotation)

            bundle = run_mb035b_bounded_holistic_analysis(
                score,
                benchmark=bench,
                motif_mode=args.mode,
                reference_annotation=ref_ann,
                reference_mode=args.reference_mode,
                canonical_score_sha256=can_sha,
                canonical_semantic_digest=sem_digest,
                null_trials=args.null_trials,
                rng_seed=args.rng_seed,
            )
            store = WorkMemoryStore(bundle)
            store.save(args.output_bundle, paths=paths)
            bundle_sha, _ = compute_file_sha256(args.output_bundle)

            report_sha = None
            if args.output_report is not None:
                args.output_report.parent.mkdir(parents=True, exist_ok=True)
                args.output_report.write_text(
                    render_holistic_analysis_markdown(bundle), encoding="utf-8", newline="\n"
                )
                report_sha, _ = compute_file_sha256(args.output_report)

            ann_xml_sha = None
            ann_movement_files: list[dict[str, str]] = []
            if args.output_annotated_dir is not None:
                for mov_id, x_txt in export_annotated_movements_to_musicxml(score, bundle):
                    out_f = (
                        args.output_annotated_dir
                        / f"{score.work_id}__{score.edition_id}__{mov_id}.annotated.musicxml"
                    )
                    assert_safe_output_path(
                        out_f,
                        paths,
                        input_paths=in_files,
                        is_synthetic_fixture=score.is_synthetic_fixture,
                    )
                    out_f.parent.mkdir(parents=True, exist_ok=True)
                    out_f.write_text(x_txt, encoding="utf-8", newline="\n")
                    f_sha, _ = compute_file_sha256(out_f)
                    ann_movement_files.append(
                        {"movement_id": mov_id, "path": str(out_f), "sha256": f_sha}
                    )

            if args.output_annotated_musicxml is not None:
                args.output_annotated_musicxml.parent.mkdir(parents=True, exist_ok=True)
                xml_txt = export_annotated_musicxml(
                    score, bundle, movement_index=args.movement_index
                )
                args.output_annotated_musicxml.write_text(
                    xml_txt, encoding="utf-8", newline="\n"
                )
                ann_xml_sha, _ = compute_file_sha256(args.output_annotated_musicxml)

            print(
                json.dumps(
                    {
                        "status": "ok",
                        "bundle_id": bundle.bundle_id,
                        "gate_level": bundle.gate_level,
                        "motif_mode": args.mode,
                        "reference_annotation_mode": bundle.reference_annotation_mode,
                        "discovered_motifs_count": len(bundle.discovered_motifs),
                        "graph_nodes": len(bundle.graph.nodes),
                        "graph_edges": len(bundle.graph.edges),
                        "canonical_score_sha256": can_sha,
                        "output_bundle_sha256": bundle_sha,
                        "output_report_sha256": report_sha,
                        "output_annotated_musicxml_sha256": ann_xml_sha,
                        "annotated_movement_files": ann_movement_files,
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
                work_id=args.work_id,
                edition_id=args.edition_id,
                score_version_id=args.score_version_id,
                part_id=args.part_id,
                staff_number=args.staff_number,
                voice_id=args.voice_id,
            )
            print(json.dumps(ctx, indent=2, sort_keys=True, ensure_ascii=False))
            return 0

        if args.command == "audit-bundle":
            score, can_sha, sem_digest, _ = load_canonical_score_with_provenance(
                args.canonical_score
            )
            bundle = WorkAnalysisBundle.model_validate(
                json.loads(args.bundle.read_text(encoding="utf-8"))
            )
            valid_claims: set[str] | None = None
            acquired_eds: set[str] = {score.edition_id}
            expected_raw_sha: str | None = None
            if not score.is_synthetic_fixture and paths.catalogue_dir.is_dir():
                verify_score_against_ssot_and_raw_manifest(score, paths)
                expected_raw_sha = score.source_file_sha256
                kb = load_knowledge_bundle(paths.knowledge_dir)
                valid_claims = {c.claim_id for c in kb.claims}
                local_srcs = {
                    s.source_id for s in kb.sources if s.access_status == "acquired_local"
                }
                acquired_eds |= {
                    e.edition_id for e in kb.editions if e.source_id in local_srcs
                }

            audit = verify_work_analysis_bundle_integrity(
                bundle,
                score,
                expected_canonical_file_sha256=can_sha,
                expected_canonical_semantic_digest=sem_digest,
                expected_source_file_sha256=expected_raw_sha,
                valid_claim_ids=valid_claims,
                acquired_edition_ids=acquired_eds,
                require_zero_stale_for_gate=args.require_zero_stale,
                strict_gate_mode=not score.is_synthetic_fixture,
            )
            print(json.dumps(audit, indent=2, sort_keys=True))
            return 0

        if args.command == "resolve-stale":
            store = WorkMemoryStore.load(args.bundle)
            out_path = args.output_bundle if args.output_bundle is not None else args.bundle
            assert_safe_output_path(
                out_path,
                paths,
                input_paths=[] if out_path == args.bundle else [args.bundle],
                is_synthetic_fixture=store.bundle.is_synthetic_fixture,
            )
            score_obj = None
            if args.canonical_score is not None:
                score_obj, _, _, _ = load_canonical_score_with_provenance(args.canonical_score)
            res = store.resolve_stale_entity(
                target_entity_kind=args.entity_kind,
                target_entity_id=args.entity_id,
                invalidation_id=args.invalidation_id,
                resolution_method=args.resolution_method,
                reviewer_type=args.reviewer_type,
                reviewer_id=args.reviewer_id,
                score=score_obj,
                reexecution_function_ref=args.reexecution_function_ref,
                review_evidence_ref=args.review_evidence_ref,
                interpretation_unchanged_rationale=args.unchanged_rationale,
                outcome_summary=args.outcome_summary,
            )
            store.save(out_path, paths=paths)
            out_sha, _ = compute_file_sha256(out_path)
            stale_cnt = (
                sum(1 for n in store.bundle.graph.nodes if n.review_stale)
                + sum(1 for d in store.bundle.deep_event_analyses if d.review_stale)
                + sum(1 for s in store.bundle.compositional_choice_studies if s.review_stale)
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "resolution_id": res.resolution_id,
                        "target_entity_kind": res.target_entity_kind,
                        "target_entity_id": res.target_entity_id,
                        "reviewed_upstream_digests": res.reviewed_upstream_digests,
                        "unresolved_stale_count": stale_cnt,
                        "output_bundle_sha256": out_sha,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

    except (MedtnerError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
