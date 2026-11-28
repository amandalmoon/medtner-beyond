"""CLI entrypoint for symbolic score normalization, MusicXML export, and round-trip verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.corpus.pipeline import (
    load_canonical_score,
    normalize_score_file,
    run_vertical_slice_pipeline,
    save_canonical_score,
)
from medtner.exceptions import MedtnerError
from medtner.knowledge.loader import serialize_canonical_json
from medtner.registry.ingest import assert_raw_corpus_intact, compute_file_sha256
from medtner.score.musicxml_io import (
    export_canonical_movements_to_musicxml,
    export_canonical_to_musicxml,
    parse_musicxml_movements_to_canonical,
    parse_musicxml_to_canonical,
)
from medtner.score.roundtrip import compare_canonical_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.corpus.cli",
        description="Normalize MSCX/MusicXML scores to CanonicalScore, export MusicXML, and verify semantic round-trip.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Repository root override.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_norm = sub.add_parser("normalize", help="Normalize an MSCX or MusicXML score into CanonicalScore JSON.")
    p_norm.add_argument("--input", type=Path, required=True)
    p_norm.add_argument("--output", type=Path, required=True)
    p_norm.add_argument("--work-id", type=str, required=True)
    p_norm.add_argument("--edition-id", type=str, required=True)
    p_norm.add_argument("--score-version-id", type=str, required=True)
    p_norm.add_argument("--source-relpath", type=str, default=None)
    p_norm.add_argument("--synthetic", action="store_true")

    p_exp = sub.add_parser("export-musicxml", help="Export a CanonicalScore JSON file to MusicXML 4.0.")
    p_exp.add_argument("--input", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, default=None, help="Output MusicXML file path (single movement).")
    p_exp.add_argument("--movement-index", type=int, default=None, help="0-based movement index for single-file export.")
    p_exp.add_argument("--output-dir", type=Path, default=None, help="Directory to export all movements as <work>__<mov_id>.musicxml.")

    p_rt = sub.add_parser(
        "roundtrip",
        help="Run full normalize -> MusicXML export -> reconstruct -> semantic equivalence check.",
    )
    p_rt.add_argument("--input", type=Path, required=True)
    p_rt.add_argument("--work-id", type=str, required=True)
    p_rt.add_argument("--edition-id", type=str, required=True)
    p_rt.add_argument("--score-version-id", type=str, required=True)
    p_rt.add_argument("--canonical-output", type=Path, required=True)
    p_rt.add_argument("--musicxml-output", type=Path, required=True)
    p_rt.add_argument("--report-output", type=Path, required=True)
    p_rt.add_argument("--source-relpath", type=str, default=None)
    p_rt.add_argument("--pdf-output", type=Path, default=None)
    p_rt.add_argument("--midi-output", type=Path, default=None)
    p_rt.add_argument("--wav-output", type=Path, default=None)
    p_rt.add_argument("--synthetic", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root(args.root)

    try:
        assert_raw_corpus_intact(paths.raw_dir)

        if args.command == "normalize":
            assert_safe_output_path(
                args.output,
                paths,
                input_paths=[args.input],
                is_synthetic_fixture=args.synthetic,
            )
            score = normalize_score_file(
                input_path=args.input,
                work_id=args.work_id,
                edition_id=args.edition_id,
                score_version_id=args.score_version_id,
                source_relpath=args.source_relpath,
                is_synthetic_fixture=args.synthetic,
                strict=True,
            )
            sha, size_b = save_canonical_score(score, args.output, paths=paths)
            measures_by_mov = {
                mv.movement_id: len(mv.measures) for mv in score.movements
            }
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "canonical_output": str(args.output),
                        "sha256": sha,
                        "size_bytes": size_b,
                        "movements": len(score.movements),
                        "measures": sum(measures_by_mov.values()),
                        "measures_by_movement": measures_by_mov,
                        "analytical_warnings": len(score.diagnostics.analytical_warnings)
                        if score.diagnostics
                        else 0,
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "export-musicxml":
            score = load_canonical_score(args.input)
            if args.output_dir is not None:
                pairs = export_canonical_movements_to_musicxml(score)
                written_files: list[dict[str, Any]] = []
                xml_texts: list[str] = []
                for mov_id, x_txt in pairs:
                    target_f = args.output_dir / f"{score.work_id}__{mov_id}.musicxml"
                    assert_safe_output_path(
                        target_f,
                        paths,
                        input_paths=[args.input],
                        is_synthetic_fixture=score.is_synthetic_fixture,
                    )
                    target_f.parent.mkdir(parents=True, exist_ok=True)
                    target_f.write_text(x_txt, encoding="utf-8", newline="\n")
                    f_sha, f_sz = compute_file_sha256(target_f)
                    written_files.append(
                        {"movement_id": mov_id, "path": str(target_f), "sha256": f_sha, "size_bytes": f_sz}
                    )
                    xml_texts.append(x_txt)
                rec = parse_musicxml_movements_to_canonical(xml_texts, strict=True)
                rt = compare_canonical_scores(score, rec, require_source_sha256=False)
                rt.assert_passed()
                print(
                    json.dumps(
                        {
                            "status": "ok",
                            "movements_exported": len(written_files),
                            "files": written_files,
                            "roundtrip_passed": rt.passed,
                        },
                        indent=2,
                    )
                )
                return 0

            if args.output is None:
                raise ValueError("Provide either --output (single movement) or --output-dir (all movements).")
            assert_safe_output_path(
                args.output,
                paths,
                input_paths=[args.input],
                is_synthetic_fixture=score.is_synthetic_fixture,
            )
            xml_text = export_canonical_to_musicxml(score, movement_index=args.movement_index)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(xml_text, encoding="utf-8", newline="\n")
            sha, size_b = compute_file_sha256(args.output)
            if args.movement_index is None:
                rec = parse_musicxml_to_canonical(musicxml_path=args.output, strict=True)
                rt = compare_canonical_scores(score, rec, require_source_sha256=False)
                rt.assert_passed()
                rt_ok = rt.passed
            else:
                rt_ok = True
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "musicxml_output": str(args.output),
                        "movement_index": args.movement_index,
                        "sha256": sha,
                        "size_bytes": size_b,
                        "roundtrip_passed": rt_ok,
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "roundtrip":
            outs = run_vertical_slice_pipeline(
                input_score_path=args.input,
                work_id=args.work_id,
                edition_id=args.edition_id,
                score_version_id=args.score_version_id,
                canonical_out_path=args.canonical_output,
                musicxml_out_path=args.musicxml_output,
                roundtrip_report_out_path=args.report_output,
                source_relpath=args.source_relpath,
                is_synthetic_fixture=args.synthetic,
                pdf_out_path=args.pdf_output,
                midi_out_path=args.midi_output,
                wav_out_path=args.wav_output,
            )
            print(
                serialize_canonical_json(
                    {
                        "status": "ok",
                        "roundtrip_passed": outs.roundtrip_report.passed,
                        "canonical_score_sha256": outs.canonical_score_sha256,
                        "exported_musicxml_sha256": outs.exported_musicxml_sha256,
                        "roundtrip_report_sha256": outs.roundtrip_report_sha256,
                        "summary_counts": outs.roundtrip_report.summary_counts,
                        "rendered_artifacts": outs.rendered_artifacts,
                    }
                )
            )
            return 0
    except (MedtnerError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
