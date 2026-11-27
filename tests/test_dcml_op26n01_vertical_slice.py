"""Vertical-slice integration test on pinned DCML Medtner Tales v2.3 Op. 26 No. 1 (MB-002)."""

from __future__ import annotations

from pathlib import Path

from medtner.config import ProjectPaths
from medtner.corpus.pipeline import normalize_score_file
from medtner.registry.ingest import assert_raw_corpus_intact
from medtner.score.musicxml_io import export_canonical_to_musicxml, parse_musicxml_to_canonical
from medtner.score.roundtrip import compare_canonical_scores

EXPECTED_OP26N01_SHA256 = "5c1514755ae4f5be1d0babc1dd8c0abd04ccae8571f067c25fcf03fbc74306f3"


def test_dcml_op26n01_mscx_parse_normalize_and_semantic_roundtrip(tmp_path: Path) -> None:
    paths = ProjectPaths.from_root()
    assert_raw_corpus_intact(paths.raw_dir)

    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    assert raw_mscx.is_file()

    canonical = normalize_score_file(
        input_path=raw_mscx,
        work_id="MEDTNER_OP26_NO1",
        edition_id="ED_OP26_NO1_DCML_V2_3",
        score_version_id="dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx",
        source_relpath="dcml_medtner_tales_v2_3/op26n01.mscx",
        is_synthetic_fixture=False,
        strict=True,
    )

    assert canonical.source_file_sha256 == EXPECTED_OP26N01_SHA256
    assert not canonical.is_synthetic_fixture
    mov = canonical.movements[0]
    assert len(mov.measures) == 48
    assert mov.measures[0].measure_mc == 1
    assert mov.measures[0].measure_printed == "0"
    assert mov.measures[0].is_anacrusis is True
    assert mov.measures[-1].measure_mc == 48
    assert mov.measures[-1].measure_printed == "47"

    # Verify Ottava spans at mc=36 and mc=45 are preserved losslessly in Movement.ottava_spans (not lost as analytical warnings)
    assert canonical.diagnostics is not None
    assert canonical.diagnostics.critical_issues == []
    assert [s.start_measure_mc for s in mov.ottava_spans] == [36, 45]
    assert [s.end_measure_mc for s in mov.ottava_spans] == [38, 46]
    assert all(s.subtype == "8va" and s.octave_shift == 1 for s in mov.ottava_spans)
    assert len(canonical.diagnostics.engraving_only_tag_counts) > 0

    # Export MusicXML -> Reconstruct -> Semantic Comparison
    exported_xml_path = tmp_path / "op26n01_roundtrip.musicxml"
    exported_xml_path.write_text(
        export_canonical_to_musicxml(canonical),
        encoding="utf-8",
        newline="\n",
    )

    reconstructed = parse_musicxml_to_canonical(musicxml_path=exported_xml_path, strict=True)
    report = compare_canonical_scores(canonical, reconstructed, require_source_sha256=True)
    report.assert_passed()

    counts = report.summary_counts
    assert counts["measures_compared"] == 48
    assert counts["original_noteheads"] == 1010 or counts["original_noteheads"] > 1000
    assert counts["unexplained_pitch_changes"] == 0
    assert counts["enharmonic_spelling_mismatches"] == 0
    assert counts["unexplained_duration_changes"] == 0
    assert counts["voice_mismatches"] == 0
    assert counts["tie_mismatches"] == 0
    assert counts["slur_mismatches"] == 0
    assert counts["tuplet_mismatches"] == 0
    assert counts["articulation_accent_mismatches"] == 0
    assert counts["ornament_grace_mismatches"] == 0
    assert counts["dynamic_pedal_mismatches"] == 0
    assert counts["missing_source_locators"] == 0
    assert report.voice_mismatch_report["mismatch_count"] == 0
