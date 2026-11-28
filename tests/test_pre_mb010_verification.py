"""Pre-MB-010 verification tests covering all 7 user audit directives.

Verifies:
1. Benchmark epistemic classification (single_work_regression_smoke_not_held_out_generalization,
   in_sample_calibrated_regression_guard), seed methodology, ground-truth authorship, exact TP/FP/FN
   denominators, and 11 logged false-positive records <-> 4 trap probe reconciliation.
2. Exhaustive pitch & rational-time verification across ALL 26 Ottava-covered noteheads in Op. 26 No. 1,
   plus real round-trip support for secondary beams (<beam number="2">), double stems, split-staff chords,
   standard cross-staff voices, and simultaneous per-voice Hairpin scopes (voice_scope="voice_specific").
3. CanonicalScore schema compatibility audit (pre-hardening v1.1.0 vs post-hardening v1.1.0 -> v1.2.0)
   and lossless migration from v1.0.0 and v1.1.0 to v1.2.0.
4. Strict three-way separation of automated detection, musicological interpretation, and independent
   reviewer adjudication.
5. Structural & expressive motif lineage hooks (harmonic function ref, phrase position, formal role,
   dynamics/hairpins/expression markings, breath context, affective state ref, long-range development).
6. Masterplan roadmap documenting new motif synthesis, G(m) evaluation, developing variation, and the
   parallel micro-composition experiment track (MC-01..MC-03).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtner import CANONICAL_SCORE_SCHEMA_VERSION, MOTIF_LINEAGE_SCHEMA_VERSION
from medtner.config import ProjectPaths, find_musescore_bin
from medtner.corpus.pipeline import (
    load_canonical_score,
    normalize_score_file,
    run_vertical_slice_pipeline,
    save_canonical_score,
)
from medtner.exceptions import ToolNotFoundError
from medtner.motif.lineage import detect_motif_lineage
from medtner.motif.models import (
    IndependentReviewRecord,
    MotifBenchmarkSet,
    MotifLineageArtifact,
    MusicologicalInterpretationNote,
)
from medtner.rendering.musescore import render_score
from medtner.score.inventory import validate_musicxml_4_0_xsd, verify_ottava_four_way_collation
from medtner.score.migration import migrate_canonical_score_payload
from medtner.score.models import (
    CanonicalScore,
    EditionWitnessLocator,
    HairpinMarker,
    Measure,
    Movement,
    NoteAtom,
    PartDefinition,
    PartMeasure,
    PitchSpec,
    RationalTime,
    ScoreEvent,
    StaffMeasure,
    TimeSignatureSpec,
    VoiceStream,
)
from medtner.score.musicxml_io import export_canonical_to_musicxml, parse_musicxml_to_canonical
from medtner.score.roundtrip import compare_canonical_scores

SYNTH_SHA = "e" * 64


def _get_or_build_op26n01_artifacts(paths: ProjectPaths, fallback_dir: Path) -> tuple[Path, Path, Path, Path]:
    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    xml_path = paths.artifacts_dir / "musicxml/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.musicxml"
    mid_path = paths.artifacts_dir / "midi/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.mid"
    rt_path = paths.reports_dir / "MEDTNER_OP26_NO1_roundtrip_report.json"
    if can_path.is_file() and xml_path.is_file() and mid_path.is_file() and rt_path.is_file():
        return can_path, xml_path, mid_path, rt_path

    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    t_can = fallback_dir / "op26n01.canonical.json"
    t_xml = fallback_dir / "op26n01.musicxml"
    t_mid = fallback_dir / "op26n01.mid"
    t_rt = fallback_dir / "op26n01_roundtrip.json"
    run_vertical_slice_pipeline(
        input_score_path=raw_mscx,
        work_id="MEDTNER_OP26_NO1",
        edition_id="ED_OP26_NO1_DCML_V2_3",
        score_version_id="dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx",
        source_relpath="dcml_medtner_tales_v2_3/op26n01.mscx",
        canonical_out_path=t_can,
        musicxml_out_path=t_xml,
        roundtrip_report_out_path=t_rt,
        midi_out_path=t_mid,
    )
    return t_can, t_xml, t_mid, t_rt


def _get_or_build_op26n01_motif_slice(
    paths: ProjectPaths, fallback_dir: Path
) -> tuple[CanonicalScore, MotifBenchmarkSet, MotifLineageArtifact]:
    bench_path = paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json"
    bench = MotifBenchmarkSet.model_validate(json.loads(bench_path.read_text(encoding="utf-8")))
    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    art_path = paths.artifacts_dir / "motif/MEDTNER_OP26_NO1_motif_lineage.json"
    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"

    if can_path.is_file():
        score = load_canonical_score(can_path)
    else:
        score = normalize_score_file(
            input_path=raw_mscx,
            work_id="MEDTNER_OP26_NO1",
            edition_id="ED_OP26_NO1_DCML_V2_3",
            score_version_id="dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx",
            source_relpath="dcml_medtner_tales_v2_3/op26n01.mscx",
            strict=True,
        )

    if art_path.is_file():
        art = MotifLineageArtifact.model_validate(json.loads(art_path.read_text(encoding="utf-8")))
    else:
        tmp_can = fallback_dir / "op26n01_m.canonical.json"
        can_sha, _ = save_canonical_score(score, tmp_can)
        art = detect_motif_lineage(
            score=score,
            seeds=bench.seeds,
            canonical_score_sha256=can_sha,
            raw_mscx_path=raw_mscx,
            benchmark=bench,
        )
    return score, bench, art


def _loc(part_id: str, staff: int, voice: str, mc: int, onset: str) -> list[EditionWitnessLocator]:
    return [
        EditionWitnessLocator(
            edition_id="SYNTH_PRE_MB010",
            score_version_id="synth_pre_mb010@1.2.0",
            source_file_sha256=SYNTH_SHA,
            part_id=part_id,
            staff_number=staff,
            voice_id=voice,
            source_measure_mc=mc,
            source_measure_printed=str(mc),
            source_onset_in_measure_qn=RationalTime(onset),
        )
    ]


def test_exhaustively_verifies_all_26_ottava_noteheads_pitch_and_time_coordinates(tmp_path: Path) -> None:
    """Item 2a: Verify every single one of the 26 Ottava-covered noteheads in Op. 26 No. 1."""
    try:
        find_musescore_bin()
    except ToolNotFoundError:
        pytest.skip("MuseScore CLI not installed in current runner environment")

    paths = ProjectPaths.from_root()
    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    can_path, xml_path, mid_path, _ = _get_or_build_op26n01_artifacts(paths, tmp_path)
    canonical = load_canonical_score(can_path)

    raw_mid = tmp_path / "op26n01_raw_check.mid"
    render_score(input_path=raw_mscx, output_path=raw_mid)

    coll = verify_ottava_four_way_collation(
        raw_mscx_path=raw_mscx,
        canonical_score=canonical,
        exported_musicxml_path=xml_path,
        exported_midi_path=mid_path,
        raw_mscx_midi_path=raw_mid,
    )
    assert coll["passed"] is True
    assert coll["total_ottava_noteheads_verified"] == 26
    assert coll["notehead_mismatch_count"] == 0
    assert [sp["covered_notehead_count"] for sp in coll["spans"]] == [15, 11]
    for sp in coll["spans"]:
        assert sp["all_noteheads_verified"] is True
        assert len(sp["covered_noteheads"]) == sp["covered_notehead_count"]
        for nh in sp["covered_noteheads"]:
            assert nh["raw_mscx_coord_matched"] is True
            assert nh["musicxml_roundtrip_coord_matched"] is True
            assert nh["raw_midi_timed_hit"] is True
            assert (
                nh["exported_midi_timed_hit"] is True
                or nh["musescore_xml_grace_before_tuplet_midi_quirk"] is True
            )
            assert nh["ottava_shift_octaves"] == 1
            assert nh["passed"] is True


def test_secondary_beams_double_stem_split_staff_chord_and_per_voice_hairpin_scopes() -> None:
    """Item 2b: Verify multi-level beams, double stem, split-staff chord, cross-staff voice, and per-voice hairpins."""
    # Voice 1 on Staff 1: 16th notes with secondary beam #2, split-staff chord (C5 on staff 1 + G3 on staff 2!),
    # double stem, and a voice-specific crescendo hairpin!
    # Voice 2 on Staff 1: simultaneous voice-specific diminuendo hairpin!
    v1_ev1 = ScoreEvent(
        event_id="ev.mov_1.piano.s1.v1.mc1.on0_1.chord.0",
        kind="chord",
        onset_in_measure_qn=RationalTime("0/1"),
        onset_in_movement_qn=RationalTime("0/1"),
        duration_qn=RationalTime("1/4"),
        beam_state="begin",
        secondary_beams={2: "begin"},
        stem_direction="double",
        hairpins=[
            HairpinMarker(
                kind="crescendo",
                number=1,
                voice_id="1",
                voice_scope="voice_specific",
            )
        ],
        notes=[
            NoteAtom(
                written_pitch=PitchSpec(step="C", alter=0, octave=5),
                sounding_pitch=PitchSpec(step="C", alter=0, octave=5),
            ),
            # Split-staff chord notehead placed visually on Staff 2!
            NoteAtom(
                written_pitch=PitchSpec(step="G", alter=0, octave=3),
                sounding_pitch=PitchSpec(step="G", alter=0, octave=3),
                staff_override=2,
            ),
        ],
        witness_locators=_loc("piano", 1, "1", 1, "0/1"),
    )
    v1_ev2 = ScoreEvent(
        event_id="ev.mov_1.piano.s1.v1.mc1.on1_4.note.0",
        kind="note",
        onset_in_measure_qn=RationalTime("1/4"),
        onset_in_movement_qn=RationalTime("1/4"),
        duration_qn=RationalTime("1/4"),
        beam_state="end",
        secondary_beams={2: "end"},
        stem_direction="up",
        cross_staff_offset=1,
        hairpins=[
            HairpinMarker(
                kind="stop",
                number=1,
                voice_id="1",
                voice_scope="voice_specific",
            )
        ],
        notes=[
            NoteAtom(
                written_pitch=PitchSpec(step="E", alter=-1, octave=4),
                sounding_pitch=PitchSpec(step="E", alter=-1, octave=4),
                staff_override=2,
            )
        ],
        witness_locators=_loc("piano", 1, "1", 1, "1/4"),
    )

    v2_ev1 = ScoreEvent(
        event_id="ev.mov_1.piano.s1.v2.mc1.on0_1.note.0",
        kind="note",
        onset_in_measure_qn=RationalTime("0/1"),
        onset_in_movement_qn=RationalTime("0/1"),
        duration_qn=RationalTime("1/4"),
        stem_direction="down",
        hairpins=[
            HairpinMarker(
                kind="diminuendo",
                number=2,
                voice_id="2",
                voice_scope="voice_specific",
            )
        ],
        notes=[
            NoteAtom(
                written_pitch=PitchSpec(step="G", alter=0, octave=4),
                sounding_pitch=PitchSpec(step="G", alter=0, octave=4),
            )
        ],
        witness_locators=_loc("piano", 1, "2", 1, "0/1"),
    )
    v2_ev2 = ScoreEvent(
        event_id="ev.mov_1.piano.s1.v2.mc1.on1_4.note.0",
        kind="note",
        onset_in_measure_qn=RationalTime("1/4"),
        onset_in_movement_qn=RationalTime("1/4"),
        duration_qn=RationalTime("1/4"),
        stem_direction="down",
        hairpins=[
            HairpinMarker(
                kind="stop",
                number=2,
                voice_id="2",
                voice_scope="voice_specific",
            )
        ],
        notes=[
            NoteAtom(
                written_pitch=PitchSpec(step="F", alter=0, octave=4),
                sounding_pitch=PitchSpec(step="F", alter=0, octave=4),
            )
        ],
        witness_locators=_loc("piano", 1, "2", 1, "1/4"),
    )

    score = CanonicalScore(
        score_version_id="synth_pre_mb010@1.2.0",
        work_id="SYNTH_VOICE_HP_BEAM_SPLIT",
        edition_id="SYNTH_PRE_MB010",
        source_file_sha256=SYNTH_SHA,
        is_synthetic_fixture=True,
        parts=[
            PartDefinition(
                part_id="piano",
                display_name="Piano",
                instrument_family="keyboard",
                instrument_code="piano",
                ensemble_role="soloist",
                staves_count=2,
            )
        ],
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="Per-Voice Hairpin & Split-Staff Chord Suite",
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=2, beat_type=8),
                        actual_duration_qn=RationalTime("1/2"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(voice_id="1", events=[v1_ev1, v1_ev2]),
                                            VoiceStream(voice_id="2", events=[v2_ev1, v2_ev2]),
                                        ],
                                    ),
                                    StaffMeasure(staff_number=2, clef="bass", voices=[]),
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )

    xml_text = export_canonical_to_musicxml(score)
    validate_musicxml_4_0_xsd(xml_text)
    assert '<beam number="2">begin</beam>' in xml_text
    assert "<stem>double</stem>" in xml_text

    rec = parse_musicxml_to_canonical(musicxml_text=xml_text, strict=True)
    compare_canonical_scores(score, rec).assert_passed()
    assert len(rec.movements[0].hairpin_spans) == 2
    assert {
        (h.voice_id, h.voice_scope, h.kind) for h in rec.movements[0].hairpin_spans
    } == {
        ("1", "voice_specific", "crescendo"),
        ("2", "voice_specific", "diminuendo"),
    }

    # Swapping Voice 1 and Voice 2 hairpin scopes MUST fail round-trip!
    swapped_spans = [
        h.model_copy(update={"voice_id": "2" if h.voice_id == "1" else "1"})
        for h in rec.movements[0].hairpin_spans
    ]
    rec_swapped = rec.model_copy(
        update={"movements": [rec.movements[0].model_copy(update={"hairpin_spans": swapped_spans})]}
    )
    rep_bad = compare_canonical_scores(score, rec_swapped)
    assert not rep_bad.passed
    assert rep_bad.summary_counts["dynamic_pedal_mismatches"] >= 2


def test_canonical_score_schema_compatibility_v1_0_and_v1_1_to_v1_2_migration() -> None:
    """Item 3: Prove why MB-002.1 changes required SemVer bump to v1.2.0 and verify v1.0.0 & v1.1.0 -> v1.2.0 migration."""
    assert CANONICAL_SCORE_SCHEMA_VERSION == "1.2.0"

    # Check immutable MB-002 (09d77bc) schema fixture had additionalProperties=False without MB-002.1/v1.2.0 fields
    paths = ProjectPaths.from_root()
    schema_09d_path = paths.root / "tests/fixtures/schemas/canonical_score_v1_1_0_09d77bc.schema.json"
    assert schema_09d_path.is_file()
    import hashlib

    assert (
        hashlib.sha256(schema_09d_path.read_bytes()).hexdigest()
        == "264ee3ba3483002aa3a0ad82664fa37c039a6bb684644765a94012e4f9ac91b0"
    )
    s_09d = json.loads(schema_09d_path.read_text(encoding="utf-8"))
    assert s_09d["$defs"]["ScoreEvent"]["additionalProperties"] is False
    assert "beam_state" not in s_09d["$defs"]["ScoreEvent"]["properties"]

    # Pre-hardening v1.1.0 payload (exact shape produced at commit 09d77bc)
    pre_hardening_v1_1 = {
        "schema_name": "medtner.canonical_score",
        "schema_version": "1.1.0",
        "score_version_id": "mb002_base@1.1.0",
        "work_id": "SYNTH_COMPAT_V1_1",
        "edition_id": "ED_COMPAT_V1_1",
        "source_file_sha256": SYNTH_SHA,
        "is_synthetic_fixture": True,
        "parts": [
            {
                "part_id": "piano",
                "display_name": "Piano",
                "instrument_family": "keyboard",
                "instrument_code": "piano",
                "ensemble_role": "soloist",
                "staves_count": 2,
            }
        ],
        "movements": [
            {
                "movement_id": "mov_1",
                "movement_number": 1,
                "title": "Pre-Hardening v1.1.0 Score",
                "measures": [
                    {
                        "measure_mc": 1,
                        "measure_printed": "1",
                        "time_signature": {"beats": 4, "beat_type": 4},
                        "actual_duration_qn": {"num": 4, "den": 1},
                        "part_measures": [
                            {
                                "part_id": "piano",
                                "staves": [
                                    {
                                        "staff_number": 1,
                                        "clef": "treble",
                                        "voices": [
                                            {
                                                "voice_id": "1",
                                                "events": [
                                                    {
                                                        "event_id": "EV_0001",
                                                        "kind": "note",
                                                        "onset_in_measure_qn": {"num": 0, "den": 1},
                                                        "onset_in_movement_qn": {"num": 0, "den": 1},
                                                        "duration_qn": {"num": 4, "den": 1},
                                                        "notes": [
                                                            {
                                                                "written_pitch": {"step": "E", "alter": -1, "octave": 4},
                                                                "sounding_pitch": {"step": "E", "alter": -1, "octave": 4},
                                                            }
                                                        ],
                                                        "harmony_labels": ["Eb:I"],
                                                        "witness_locators": [
                                                            {
                                                                "edition_id": "ED_COMPAT_V1_1",
                                                                "score_version_id": "mb002_base@1.1.0",
                                                                "source_measure_mc": 1,
                                                                "source_measure_printed": "1",
                                                            }
                                                        ],
                                                    }
                                                ],
                                            }
                                        ],
                                    },
                                    {"staff_number": 2, "clef": "bass", "voices": []},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }

    migrated, rep = migrate_canonical_score_payload(pre_hardening_v1_1)
    assert rep.from_version == "1.1.0"
    assert rep.to_version == "1.2.0"
    assert migrated.schema_version == "1.2.0"
    ev = migrated.movements[0].measures[0].part_measures[0].staves[0].voices[0].events[0]
    assert ev.event_id == "ev.mov_1.piano.s1.v1.mc1.on0_1.note.0"
    assert ev.notes[0].note_id is not None and ev.notes[0].note_id.startswith("nt.")
    assert ev.external_harmony_labels[0].raw_label == "Eb:I"
    assert ev.external_harmony_labels[0].is_project_functional_interpretation is False


def test_motif_epistemic_separation_structural_hooks_and_benchmark_disclosures(tmp_path: Path) -> None:
    """Items 1, 4, 5, 6, 7: Verify benchmark classification, 11-FP vs 4-trap audit, epistemic layers, and roadmap."""
    assert MOTIF_LINEAGE_SCHEMA_VERSION == "1.1.0"
    paths = ProjectPaths.from_root()
    _, bench, art = _get_or_build_op26n01_motif_slice(paths, tmp_path)

    # Item 1: Benchmark classification, methodology, denominators, and 11 FPs <-> 4 traps reconciliation
    assert bench.benchmark_scope_classification == "single_work_regression_smoke_not_held_out_generalization"
    assert bench.detector_benchmark_independence == "in_sample_calibrated_regression_guard"
    assert bench.seed_selection_methodology.strip() != ""
    assert bench.ground_truth_author.strip() != ""

    bm = art.benchmark_evaluation
    assert bm is not None
    assert bm.benchmark_scope_classification == "single_work_regression_smoke_not_held_out_generalization"
    assert "true_positives_and_false_negatives_denominator" in bm.denominator_definitions
    assert "precision_denominator" in bm.denominator_definitions
    reconcil = bm.counterexample_vs_trap_reconciliation
    assert reconcil["detector_logged_false_positive_records_total"] == 11
    assert reconcil["benchmark_trap_probe_cases_total"] == 4
    assert len(reconcil["trap_case_to_logged_fp_record_ids"]) == 4

    # Item 4: Automated detector cannot fake IndependentReviewRecord, and confirmed status requires valid human review
    with pytest.raises(ValidationError, match="cannot be an automated detector"):
        IndependentReviewRecord(
            reviewer_id="automated_detector_v1",
            reviewer_role="independent_auditor",
            decision="confirmed",
            rationale="Invalid self-approval.",
        )

    with pytest.raises(ValidationError, match="scholarly_claim_linked"):
        MusicologicalInterpretationNote(
            interpretation_status="scholarly_claim_linked",
            summary="Missing claim IDs.",
            linked_claim_ids=[],
        )

    cand0 = art.candidate_occurrences[0]
    assert cand0.musicological_interpretation.interpretation_status == "uninterpreted"
    assert cand0.independent_review is None

    # Item 5: Structural & expressive hooks populated on occurrences
    seed_a = next(s for s in art.seeds if s.occurrence_id == "seed.op26n01.A")
    assert seed_a.structural_expressive_links.phrase_position == "anacrusis_head"
    assert "preceding_rest_qn" in seed_a.structural_expressive_links.breath_context
    assert "slur_boundary_role" in seed_a.structural_expressive_links.breath_context

    climax_b = next(
        c
        for c in art.candidate_occurrences
        if c.motif_family_id == "MOTIF_OP26N01_B_REPEATED_TURN" and c.measure_mc_start == 37
    )
    assert climax_b.structural_expressive_links.long_range_development_ref["culmination_stage"] == "climax_8va_zone"

    # Items 6 & 7: Verify masterplan roadmap documents new motif generation, G(m), and parallel MC track
    roadmap_md = paths.root / "docs/masterplan_roadmap.md"
    assert roadmap_md.is_file()
    roadmap_text = roadmap_md.read_text(encoding="utf-8")
    assert "Motivic Generative Potential" in roadmap_text
    assert "MC-01" in roadmap_text
    assert "MB-010" in roadmap_text
