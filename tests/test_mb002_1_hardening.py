"""MB-002.1 Targeted Hardening verification suite.

Verifies:
1. OttavaSpan preservation & 4-way pitch consistency (staff_notated, ottava_shift, written, transposition, sounding)
   plus Op. 26 No. 1 4-way collation across raw MSCX, CanonicalScore, MusicXML 4.0, and MuseScore MIDI.
2. Functional loss classification removing Beam, Accidental, StemDirection, and staffMove from engraving_only.
3. 33-key MSCX feature inventory reconciliation, active repeat/volta/jump zero proof, and independent ms3 oracle.
4. W3C MusicXML 4.0 XSD offline validation & 13-dimension specification reporting.
5. Endpoint-connectivity slur comparison, effective-scope hairpin comparison, strict grace slash semantics,
   and standard xs:string <voice> with isolated MuseScore integer voice compatibility adapter.
6. CanonicalScore 1.0.0 -> 1.1.0 migration and deterministic stable event_id / chord-internal note_id invariants.
7. Verbatim DCML external harmony preservation strictly separated from project functional analysis.
8. Manual complex-passage collation on Op. 26 No. 1 (mc=1..2, mc=15..16, mc=36..38, mc=45..48).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtner.config import ProjectPaths, find_musescore_bin
from medtner.corpus.pipeline import load_canonical_score, run_vertical_slice_pipeline
from medtner.exceptions import ToolNotFoundError
from medtner.rendering.musescore import render_score
from medtner.score.diagnostics import FUNCTIONAL_ELEMENT_CLASSIFICATION
from medtner.score.inventory import (
    extract_canonical_feature_inventory,
    extract_mscx_feature_inventory,
    reconcile_feature_inventories,
    validate_musicxml_4_0_xsd,
    verify_against_ms3_oracle,
    verify_ottava_four_way_collation,
)
from medtner.score.migration import migrate_canonical_score_payload
from medtner.score.models import (
    AccidentalDisplaySpec,
    CanonicalScore,
    EditionWitnessLocator,
    HairpinMarker,
    Measure,
    Movement,
    NoteAtom,
    OttavaSpan,
    PartDefinition,
    PartMeasure,
    PitchSpec,
    RationalTime,
    ScoreEvent,
    SlurMarker,
    StaffMeasure,
    TimeSignatureSpec,
    TranspositionSpec,
    VoiceStream,
    make_stable_event_id,
    make_stable_note_id,
)
from medtner.score.musicxml_io import (
    convert_musicxml_to_musescore_voice_compat,
    export_canonical_to_musicxml,
    parse_musicxml_to_canonical,
)
from medtner.score.roundtrip import compare_canonical_scores

SYNTH_HASH = "c" * 64


def _musescore_available() -> bool:
    try:
        find_musescore_bin()
        return True
    except ToolNotFoundError:
        return False


def _get_or_build_op26n01_artifacts(
    paths: ProjectPaths, fallback_dir: Path, *, require_midi: bool = False
) -> tuple[Path, Path, Path | None, Path]:
    """Return existing Op. 26 No. 1 derived artifacts or materialize into fallback_dir on clean checkout."""
    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    xml_path = paths.artifacts_dir / "musicxml/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.musicxml"
    mid_path = paths.artifacts_dir / "midi/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.mid"
    rt_path = paths.reports_dir / "MEDTNER_OP26_NO1_roundtrip_report.json"
    if can_path.is_file() and xml_path.is_file() and rt_path.is_file() and (not require_midi or mid_path.is_file()):
        return can_path, xml_path, (mid_path if mid_path.is_file() else None), rt_path

    has_ms = _musescore_available()
    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    t_can = fallback_dir / "op26n01.canonical.json"
    t_xml = fallback_dir / "op26n01.musicxml"
    t_mid: Path | None = (fallback_dir / "op26n01.mid") if (require_midi and has_ms) else None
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


def _witness(part_id: str, staff: int, voice: str, mc: int, mn: str, onset: str) -> EditionWitnessLocator:
    return EditionWitnessLocator(
        edition_id="SYNTH_MB002_1",
        score_version_id="synth_mb002_1@1.1.0",
        source_file_sha256=SYNTH_HASH,
        part_id=part_id,
        staff_number=staff,
        voice_id=voice,
        source_measure_mc=mc,
        source_measure_printed=mn,
        source_onset_in_measure_qn=RationalTime(onset),
    )


def test_four_way_pitch_and_ottava_on_piano_and_transposing_clarinet() -> None:
    """Verify staff_notated_pitch, ottava_shift, written_pitch, transposition, and sounding_pitch independently."""
    # Reject inconsistent staff_notated_pitch vs written_pitch under 8va
    with pytest.raises(ValidationError, match="NoteAtom ottava mismatch"):
        NoteAtom(
            staff_notated_pitch=PitchSpec(step="G", alter=0, octave=6),
            ottava_shift_octaves=1,
            written_pitch=PitchSpec(step="G", alter=0, octave=6),  # Should be G7!
            sounding_pitch=PitchSpec(step="G", alter=0, octave=6),
        )

    # Construct a 2-part score: Piano (8va on Staff 1) + Bb Clarinet (8va on Staff 1: staff_notated C5 -> written C6 -> sounding Bb5!)
    pno_ev_id = make_stable_event_id(
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        measure_mc=1,
        onset_qn=RationalTime("0/1"),
        kind="note",
    )
    cl_ev_id = make_stable_event_id(
        movement_id="mov_1",
        part_id="cl_bb",
        staff_number=1,
        voice_id="1",
        measure_mc=1,
        onset_qn=RationalTime("0/1"),
        kind="note",
    )
    score = CanonicalScore(
        score_version_id="synth_mb002_1@1.1.0",
        work_id="SYNTH_OTTAVA_4WAY",
        edition_id="SYNTH_MB002_1",
        source_file_sha256=SYNTH_HASH,
        is_synthetic_fixture=True,
        parts=[
            PartDefinition(
                part_id="piano",
                display_name="Piano",
                instrument_family="keyboard",
                instrument_code="piano",
                ensemble_role="soloist",
                staves_count=2,
            ),
            PartDefinition(
                part_id="cl_bb",
                display_name="Clarinet in Bb",
                instrument_family="woodwinds",
                instrument_code="clarinet_bb",
                ensemble_role="orchestra_principal",
                staves_count=1,
                transposition=TranspositionSpec(
                    is_transposing=True,
                    chromatic_semitones=-2,
                    diatonic_steps=-1,
                ),
            ),
        ],
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="[SYNTHETIC] 4-Way Ottava & Transposition",
                ottava_spans=[
                    OttavaSpan(
                        span_id="otv.mov_1.piano.s1.1",
                        part_id="piano",
                        staff_number=1,
                        subtype="8va",
                        octave_shift=1,
                        start_measure_mc=1,
                        start_measure_printed="1",
                        start_onset_qn=RationalTime("0/1"),
                        start_movement_onset_qn=RationalTime("0/1"),
                        start_event_id=pno_ev_id,
                        end_measure_mc=1,
                        end_measure_printed="1",
                        end_onset_qn=RationalTime("4/1"),
                        end_movement_onset_qn=RationalTime("4/1"),
                        end_event_id=pno_ev_id,
                    ),
                    OttavaSpan(
                        span_id="otv.mov_1.cl_bb.s1.1",
                        part_id="cl_bb",
                        staff_number=1,
                        subtype="8va",
                        octave_shift=1,
                        start_measure_mc=1,
                        start_measure_printed="1",
                        start_onset_qn=RationalTime("0/1"),
                        start_movement_onset_qn=RationalTime("0/1"),
                        start_event_id=cl_ev_id,
                        end_measure_mc=1,
                        end_measure_printed="1",
                        end_onset_qn=RationalTime("4/1"),
                        end_movement_onset_qn=RationalTime("4/1"),
                        end_event_id=cl_ev_id,
                    ),
                ],
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        key_fifths=0,
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(
                                                voice_id="1",
                                                events=[
                                                    ScoreEvent(
                                                        event_id=pno_ev_id,
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("4/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                note_id=make_stable_note_id(
                                                                    pno_ev_id,
                                                                    0,
                                                                    PitchSpec(step="G", alter=0, octave=7),
                                                                ),
                                                                staff_notated_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=6
                                                                ),
                                                                ottava_shift_octaves=1,
                                                                written_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=7
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=7
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "1", 1, "1", "0/1")
                                                        ],
                                                    )
                                                ],
                                            )
                                        ],
                                    ),
                                    StaffMeasure(
                                        staff_number=2,
                                        clef="bass",
                                        voices=[
                                            VoiceStream(
                                                voice_id="1",
                                                events=[
                                                    ScoreEvent(
                                                        event_id="ev.mov_1.piano.s2.v1.mc1.on0_1.rest.0",
                                                        kind="rest",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("4/1"),
                                                        witness_locators=[
                                                            _witness("piano", 2, "1", 1, "1", "0/1")
                                                        ],
                                                    )
                                                ],
                                            )
                                        ],
                                    ),
                                ],
                            ),
                            PartMeasure(
                                part_id="cl_bb",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(
                                                voice_id="1",
                                                events=[
                                                    ScoreEvent(
                                                        event_id=cl_ev_id,
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("4/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                note_id=make_stable_note_id(
                                                                    cl_ev_id,
                                                                    0,
                                                                    PitchSpec(step="C", alter=0, octave=6),
                                                                ),
                                                                staff_notated_pitch=PitchSpec(
                                                                    step="C", alter=0, octave=5
                                                                ),
                                                                ottava_shift_octaves=1,
                                                                written_pitch=PitchSpec(
                                                                    step="C", alter=0, octave=6
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="B", alter=-1, octave=5
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("cl_bb", 1, "1", 1, "1", "0/1")
                                                        ],
                                                    )
                                                ],
                                            )
                                        ],
                                    )
                                ],
                            ),
                        ],
                    )
                ],
            )
        ],
    )

    xml_str = export_canonical_to_musicxml(score)
    validate_musicxml_4_0_xsd(xml_str)
    rec = parse_musicxml_to_canonical(musicxml_text=xml_str, strict=True)
    rep = compare_canonical_scores(score, rec)
    rep.assert_passed()
    assert len(rec.movements[0].ottava_spans) == 2

    rec_cl_note = rec.movements[0].measures[0].part_measures[1].staves[0].voices[0].events[0].notes[0]
    assert rec_cl_note.staff_notated_pitch is not None
    assert rec_cl_note.staff_notated_pitch.scientific_pitch == "C5"
    assert rec_cl_note.ottava_shift_octaves == 1
    assert rec_cl_note.written_pitch.scientific_pitch == "C6"
    assert rec_cl_note.sounding_pitch.scientific_pitch == "Bb5"

    # Corrupting <octave-shift> removal must fail ottava_or_notated_pitch_mismatches
    no_otv_xml = "\n".join(
        ln for ln in xml_str.splitlines() if "octave-shift" not in ln
    )
    # Remove empty direction wrappers around removed octave-shift
    xml_root = ET.fromstring(no_otv_xml)
    for m_el in xml_root.findall(".//measure"):
        for d_el in list(m_el.findall("direction")):
            dt = d_el.find("direction-type")
            if dt is not None and len(dt) == 0:
                m_el.remove(d_el)
    stripped_xml = ET.tostring(xml_root, encoding="unicode")
    rec_stripped = parse_musicxml_to_canonical(musicxml_text=stripped_xml, strict=True)
    rep_stripped = compare_canonical_scores(score, rec_stripped)
    assert not rep_stripped.passed
    assert rep_stripped.summary_counts["ottava_or_notated_pitch_mismatches"] >= 2


def test_op26n01_ottava_four_way_collation_and_feature_inventory_and_ms3_oracle(tmp_path: Path) -> None:
    """Cross-verify Op. 26 No. 1 across raw MSCX, CanonicalScore, MusicXML 4.0 XSD, ms3 oracle, and MuseScore MIDI."""
    paths = ProjectPaths.from_root()
    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    can_path, xml_path, mid_path, _ = _get_or_build_op26n01_artifacts(
        paths, tmp_path, require_midi=True
    )

    canonical = load_canonical_score(can_path)
    xsd_res = validate_musicxml_4_0_xsd(xml_path)
    assert xsd_res["valid"] is True
    assert xsd_res["error_count"] == 0

    src_inv = extract_mscx_feature_inventory(raw_mscx)
    can_inv = extract_canonical_feature_inventory(canonical)
    reconciliation = reconcile_feature_inventories(src_inv, can_inv)
    assert reconciliation["all_exact_features_matched"] is True
    assert reconciliation["discrepancy_count"] == 0
    # Pre-MB-003 active repeat/volta/jump zero proof
    assert src_inv["active_repeats"] == 0
    assert src_inv["active_voltas"] == 0
    assert src_inv["active_jumps_or_markers"] == 0
    assert reconciliation["contextual_accounting"]["repeat_volta_jump_gate"][
        "has_active_repeats_voltas_or_jumps"
    ] is False

    oracle = verify_against_ms3_oracle(raw_mscx, canonical)
    assert oracle["passed"] is True
    assert oracle["measures_verified"] == 48
    assert oracle["noteheads_verified"] == 1052
    assert oracle["rests_verified"] == 52
    assert oracle["ottava_shifted_noteheads_corrected_over_ms3"] == 26

    if not _musescore_available() or mid_path is None:
        pytest.skip("MuseScore CLI not installed in current runner environment for MIDI collation")

    raw_mid = tmp_path / "op26n01_raw_direct.mid"
    render_score(input_path=raw_mscx, output_path=raw_mid)
    otv_coll = verify_ottava_four_way_collation(
        raw_mscx_path=raw_mscx,
        canonical_score=canonical,
        exported_musicxml_path=xml_path,
        exported_midi_path=mid_path,
        raw_mscx_midi_path=raw_mid,
    )
    assert otv_coll["passed"] is True
    assert otv_coll["max_sounding_midi_raw_mscx"] == 103
    assert otv_coll["max_sounding_midi_canonical"] == 103
    assert otv_coll["max_sounding_midi_exported_musicxml"] == 103


def test_functional_loss_classification_beams_accidentals_stems_cross_staff_and_dcml_harmony_separation(tmp_path: Path) -> None:
    """Ensure Beam, Accidental, StemDirection, and staffMove are preserved_semantic and never engraving_only."""
    for elem in ("Ottava", "Beam", "BeamMode", "Accidental", "StemDirection", "staffMove"):
        assert FUNCTIONAL_ELEMENT_CLASSIFICATION[elem] == "preserved_semantic"
    assert FUNCTIONAL_ELEMENT_CLASSIFICATION["LayoutBreak"] == "layout_pagination_stripped"
    assert FUNCTIONAL_ELEMENT_CLASSIFICATION["offset"] == "pure_graphical_engraving_stripped"

    paths = ProjectPaths.from_root()
    can_path, _, _, _ = _get_or_build_op26n01_artifacts(paths, tmp_path)
    canonical = load_canonical_score(can_path)
    assert canonical.diagnostics is not None
    eng_keys = set(canonical.diagnostics.engraving_only_tag_counts.keys())
    for forbidden in ("Beam", "BeamMode", "Accidental", "StemDirection", "staffMove", "Ottava", "LayoutBreak"):
        assert forbidden not in eng_keys

    # Verify DCML harmony labels are stored verbatim as external annotations, NOT project functional harmonies
    ext_labels = []
    proj_labels = []
    for m in canonical.movements[0].measures:
        for st in m.part_measures[0].staves:
            for ta in st.timed_annotations:
                if ta.kind == "external_harmony":
                    ext_labels.append(ta.value)
            for vc in st.voices:
                for ev in vc.events:
                    for eh in ev.external_harmony_labels:
                        assert eh.is_project_functional_interpretation is False
                        ext_labels.append(eh.raw_label)
                    proj_labels.extend(ev.project_functional_harmonies)
    assert len(ext_labels) == 180
    assert proj_labels == []

    # Verify explicit/cautionary/editorial accidentals + cross-staff staff_override round-trip
    ev1_id = "ev.mov_1.piano.s1.v1.mc1.on0_1.note.0"
    ev2_id = "ev.mov_1.piano.s1.v1.mc1.on1_1.note.0"
    synth_score = CanonicalScore(
        score_version_id="synth_acc@1.1.0",
        work_id="SYNTH_ACC_CROSS_STAFF",
        edition_id="SYNTH_MB002_1",
        source_file_sha256=SYNTH_HASH,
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
                title="Accidental & Cross-Staff Test",
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=2, beat_type=4),
                        actual_duration_qn=RationalTime("2/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(
                                                voice_id="1",
                                                events=[
                                                    ScoreEvent(
                                                        event_id=ev1_id,
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        beam_state="begin",
                                                        stem_direction="up",
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="F", alter=1, octave=4
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="F", alter=1, octave=4
                                                                ),
                                                                accidental_display=AccidentalDisplaySpec(
                                                                    alter_name="sharp",
                                                                    role="cautionary",
                                                                    bracket_style="parentheses",
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "1", 1, "1", "0/1")
                                                        ],
                                                    ),
                                                    ScoreEvent(
                                                        event_id=ev2_id,
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("1/1"),
                                                        onset_in_movement_qn=RationalTime("1/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        beam_state="end",
                                                        stem_direction="down",
                                                        cross_staff_offset=1,
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="B", alter=-2, octave=3
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="B", alter=-2, octave=3
                                                                ),
                                                                staff_override=2,
                                                                accidental_display=AccidentalDisplaySpec(
                                                                    alter_name="flat-flat",
                                                                    role="editorial",
                                                                    bracket_style="brackets",
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "1", 1, "1", "1/1")
                                                        ],
                                                    ),
                                                ],
                                            )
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
    xml_out = export_canonical_to_musicxml(synth_score)
    validate_musicxml_4_0_xsd(xml_out)
    rec_synth = parse_musicxml_to_canonical(musicxml_text=xml_out, strict=True)
    compare_canonical_scores(synth_score, rec_synth).assert_passed()


def test_slur_endpoint_connectivity_hairpin_scope_grace_slash_and_standard_string_voice() -> None:
    """Verify graph/scope semantics for slurs & hairpins, strict grace slash loss, and standard <voice>."""
    score = CanonicalScore(
        score_version_id="synth_sem@1.1.0",
        work_id="SYNTH_SEMANTICS",
        edition_id="SYNTH_MB002_1",
        source_file_sha256=SYNTH_HASH,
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
                title="Slur/Hairpin/Grace/Voice Semantics",
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=2, beat_type=4),
                        actual_duration_qn=RationalTime("2/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(
                                                voice_id="sop_lead",
                                                divisi_group="div_a",
                                                events=[
                                                    ScoreEvent(
                                                        event_id="ev.1",
                                                        kind="grace",
                                                        grace_type="acciaccatura",
                                                        grace_note_type="16th",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("0/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="D", alter=0, octave=5
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="D", alter=0, octave=5
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "sop_lead", 1, "1", "0/1")
                                                        ],
                                                    ),
                                                    ScoreEvent(
                                                        event_id="ev.2",
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="E", alter=-1, octave=5
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="E", alter=-1, octave=5
                                                                ),
                                                            )
                                                        ],
                                                        slurs=[
                                                            SlurMarker(
                                                                slur_id="SL_A", boundary="start", number=1
                                                            )
                                                        ],
                                                        hairpins=[
                                                            HairpinMarker(kind="crescendo", number=1)
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "sop_lead", 1, "1", "0/1")
                                                        ],
                                                    ),
                                                    ScoreEvent(
                                                        event_id="ev.3",
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("1/1"),
                                                        onset_in_movement_qn=RationalTime("1/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=5
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=5
                                                                ),
                                                            )
                                                        ],
                                                        slurs=[
                                                            SlurMarker(
                                                                slur_id="SL_A", boundary="stop", number=1
                                                            )
                                                        ],
                                                        hairpins=[HairpinMarker(kind="stop", number=1)],
                                                        witness_locators=[
                                                            _witness("piano", 1, "sop_lead", 1, "1", "1/1")
                                                        ],
                                                    ),
                                                ],
                                            ),
                                            VoiceStream(
                                                voice_id="alto_inner",
                                                events=[
                                                    ScoreEvent(
                                                        event_id="ev.4",
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("0/1"),
                                                        onset_in_movement_qn=RationalTime("0/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=4
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="G", alter=0, octave=4
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "alto_inner", 1, "1", "0/1")
                                                        ],
                                                    ),
                                                    ScoreEvent(
                                                        event_id="ev.5",
                                                        kind="note",
                                                        onset_in_measure_qn=RationalTime("1/1"),
                                                        onset_in_movement_qn=RationalTime("1/1"),
                                                        duration_qn=RationalTime("1/1"),
                                                        notes=[
                                                            NoteAtom(
                                                                written_pitch=PitchSpec(
                                                                    step="B", alter=-1, octave=4
                                                                ),
                                                                sounding_pitch=PitchSpec(
                                                                    step="B", alter=-1, octave=4
                                                                ),
                                                            )
                                                        ],
                                                        witness_locators=[
                                                            _witness("piano", 1, "alto_inner", 1, "1", "1/1")
                                                        ],
                                                    ),
                                                ],
                                            ),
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

    xml_std = export_canonical_to_musicxml(score)
    # 1. Core MusicXML 4.0 uses standard xs:string <voice>, NOT integer coerced voice
    assert "<voice>S1Vsop_lead__DIV__div_a</voice>" in xml_std
    assert "<voice>S1Valto_inner</voice>" in xml_std
    validate_musicxml_4_0_xsd(xml_std)

    # Isolated MuseScore compatibility layer maps voices to integers without polluting core MusicXML
    xml_ms = convert_musicxml_to_musescore_voice_compat(xml_std)
    assert "<voice>1</voice>" in xml_ms
    assert "<voice>2</voice>" in xml_ms

    # 2. Renumbering slur number="1" -> number="5" with identical endpoints MUST PASS!
    xml_slur_renumbered = xml_std.replace('<slur type="start" number="1" />', '<slur type="start" number="5" />').replace(
        '<slur type="stop" number="1" />', '<slur type="stop" number="5" />'
    )
    rec_renum = parse_musicxml_to_canonical(musicxml_text=xml_slur_renumbered, strict=True)
    compare_canonical_scores(score, rec_renum).assert_passed()

    # Dropping slur stop MUST FAIL slur_mismatches!
    xml_slur_broken = xml_std.replace('<slur type="stop" number="1" />', "")
    rec_broken_slur = parse_musicxml_to_canonical(musicxml_text=xml_slur_broken, strict=True)
    rep_bs = compare_canonical_scores(score, rec_broken_slur)
    assert not rep_bs.passed
    assert rep_bs.summary_counts["slur_mismatches"] >= 1

    # 3. Moving <wedge type="stop"/> to simultaneous voice on same staff & beat (onset 1/1) MUST PASS!
    rec_base = parse_musicxml_to_canonical(musicxml_text=xml_std, strict=True)
    v1_evs = list(rec_base.movements[0].measures[0].part_measures[0].staves[0].voices[0].events)
    v2_evs = list(rec_base.movements[0].measures[0].part_measures[0].staves[0].voices[1].events)
    v1_evs[2] = v1_evs[2].model_copy(update={"hairpins": []})
    v2_evs[1] = v2_evs[1].model_copy(update={"hairpins": [HairpinMarker(kind="stop", number=1)]})
    # Force re-derivation from event markers
    shifted_mov = rec_base.movements[0].model_copy(
        update={
            "hairpin_spans": [],
            "measures": [
                rec_base.movements[0].measures[0].model_copy(
                    update={
                        "part_measures": [
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        clef="treble",
                                        voices=[
                                            VoiceStream(
                                                voice_id="sop_lead",
                                                divisi_group="div_a",
                                                events=v1_evs,
                                            ),
                                            VoiceStream(voice_id="alto_inner", events=v2_evs),
                                        ],
                                    ),
                                    StaffMeasure(staff_number=2, clef="bass", voices=[]),
                                ],
                            )
                        ]
                    }
                )
            ],
        }
    )
    shifted_carrier_score = rec_base.model_copy(update={"movements": [shifted_mov]})
    compare_canonical_scores(score, shifted_carrier_score).assert_passed()

    # 4. Dropping slash="yes" (or changing to slash="no") on grace note MUST FAIL ornament_grace_mismatches!
    xml_grace_corrupted = xml_std.replace('<grace slash="yes" />', '<grace slash="no" />')
    rec_grace_bad = parse_musicxml_to_canonical(musicxml_text=xml_grace_corrupted, strict=True)
    rep_grace = compare_canonical_scores(score, rec_grace_bad)
    assert not rep_grace.passed
    assert rep_grace.summary_counts["ornament_grace_mismatches"] >= 1


def test_canonical_score_v1_0_to_v1_1_migration_and_stable_event_note_ids() -> None:
    """Verify v1.0.0 -> v1.1.0 migration preserves deterministic event_id, chord note_id, and span endpoints."""
    legacy_v1_0 = {
        "schema_name": "medtner.canonical_score",
        "schema_version": "1.0.0",
        "score_version_id": "legacy_op_test@1.0.0",
        "work_id": "SYNTH_MIGRATION_V1",
        "edition_id": "ED_MIGRATION_V1",
        "source_file_sha256": SYNTH_HASH,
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
                "title": "Legacy v1.0 Score",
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
                                                        "event_id": "EV_OLD_0001",
                                                        "kind": "chord",
                                                        "onset_in_measure_qn": {"num": 0, "den": 1},
                                                        "onset_in_movement_qn": {"num": 0, "den": 1},
                                                        "duration_qn": {"num": 2, "den": 1},
                                                        "notes": [
                                                            {
                                                                "written_pitch": {
                                                                    "step": "E",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                                "sounding_pitch": {
                                                                    "step": "E",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                                "tie": "start",
                                                            },
                                                            {
                                                                "written_pitch": {
                                                                    "step": "B",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                                "sounding_pitch": {
                                                                    "step": "B",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                            },
                                                        ],
                                                        "slurs": [
                                                            {
                                                                "slur_id": "SL_LEG",
                                                                "boundary": "start",
                                                                "number": 1,
                                                            }
                                                        ],
                                                        "hairpins": [
                                                            {"kind": "crescendo", "number": 1}
                                                        ],
                                                        "harmony_labels": ["I"],
                                                        "witness_locators": [
                                                            {
                                                                "edition_id": "ED_MIGRATION_V1",
                                                                "score_version_id": "legacy_op_test@1.0.0",
                                                                "source_measure_mc": 1,
                                                                "source_measure_printed": "1",
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "event_id": "EV_OLD_0002",
                                                        "kind": "note",
                                                        "onset_in_measure_qn": {"num": 2, "den": 1},
                                                        "onset_in_movement_qn": {"num": 2, "den": 1},
                                                        "duration_qn": {"num": 2, "den": 1},
                                                        "notes": [
                                                            {
                                                                "written_pitch": {
                                                                    "step": "E",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                                "sounding_pitch": {
                                                                    "step": "E",
                                                                    "alter": -1,
                                                                    "octave": 4,
                                                                },
                                                                "tie": "stop",
                                                            }
                                                        ],
                                                        "slurs": [
                                                            {
                                                                "slur_id": "SL_LEG",
                                                                "boundary": "stop",
                                                                "number": 1,
                                                            }
                                                        ],
                                                        "hairpins": [{"kind": "stop", "number": 1}],
                                                        "witness_locators": [
                                                            {
                                                                "edition_id": "ED_MIGRATION_V1",
                                                                "score_version_id": "legacy_op_test@1.0.0",
                                                                "source_measure_mc": 1,
                                                                "source_measure_printed": "1",
                                                            }
                                                        ],
                                                    },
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

    migrated, mig_report = migrate_canonical_score_payload(legacy_v1_0)
    assert migrated.schema_version == "1.2.0"
    assert mig_report.events_migrated == 2
    assert mig_report.notes_migrated == 3
    assert mig_report.slur_spans_reconstructed == 1
    assert mig_report.hairpin_spans_reconstructed == 1

    evs_m = migrated.movements[0].measures[0].part_measures[0].staves[0].voices[0].events
    expected_ev0_id = "ev.mov_1.piano.s1.v1.mc1.on0_1.chord.0"
    expected_ev1_id = "ev.mov_1.piano.s1.v1.mc1.on2_1.note.0"
    assert evs_m[0].event_id == expected_ev0_id
    assert evs_m[1].event_id == expected_ev1_id
    assert [n.note_locator.note_index_in_chord for n in evs_m[0].notes if n.note_locator] == [0, 1]

    # Export to MusicXML and re-parse -> event_ids, chord note_ids, tie_target_note_id, and span endpoints stay identical!
    xml_str = export_canonical_to_musicxml(migrated)
    reconstructed = parse_musicxml_to_canonical(musicxml_text=xml_str, strict=True)
    evs_r = reconstructed.movements[0].measures[0].part_measures[0].staves[0].voices[0].events
    assert [e.event_id for e in evs_r] == [expected_ev0_id, expected_ev1_id]
    assert [n.note_id for n in evs_r[0].notes] == [n.note_id for n in evs_m[0].notes]
    assert evs_r[0].notes[0].tie_target_note_id == evs_r[1].notes[0].note_id
    assert reconstructed.movements[0].slur_spans[0].start_event_id == expected_ev0_id
    assert reconstructed.movements[0].slur_spans[0].end_event_id == expected_ev1_id
    assert reconstructed.movements[0].hairpin_spans[0].start_event_id == expected_ev0_id


def test_manual_collation_of_op26n01_complex_passages(tmp_path: Path) -> None:
    """Manual spot-check of Op. 26 No. 1 complex passages (mc=1..2, 15..16, 37..38, 45..46) against raw source."""
    paths = ProjectPaths.from_root()
    can_path, _, _, rt_path = _get_or_build_op26n01_artifacts(paths, tmp_path)
    score = load_canonical_score(can_path)
    measures = score.movements[0].measures

    # 1. Opening pickup (mc=1, mn="0") & bar 1 (mc=2, mn="1"): Eb4+Bb4 open fifth call over triplet bass
    m1 = measures[0]
    assert m1.measure_mc == 1 and m1.measure_printed == "0" and m1.is_anacrusis is True
    assert m1.actual_duration_qn == RationalTime("1/2")
    m1_s1v1 = m1.part_measures[0].staves[0].voices[0].events
    assert [n.written_pitch.scientific_pitch for n in m1_s1v1[0].notes] == ["Eb4", "Bb4"]

    m2 = measures[1]
    m2_s2v1 = m2.part_measures[0].staves[1].voices[0].events
    assert [e.notes[0].written_pitch.scientific_pitch for e in m2_s2v1[:6]] == [
        "Eb2",
        "Bb2",
        "G3",
        "Ab3",
        "Bb3",
        "C4",
    ]
    assert [e.beam_state for e in m2_s2v1[:3]] == ["begin", "continue", "end"]

    # 2. Measure 15..16 (mn=14..15): Triple grace16 + dotted-triplet subdivision (1/2, 1/6, 1/3) + 2-voice polyphony
    m15_s1v1 = measures[14].part_measures[0].staves[0].voices[0].events
    assert [e.grace_type for e in m15_s1v1[:3]] == ["grace16", "grace16", "grace16"]
    assert [e.notes[0].written_pitch.scientific_pitch for e in m15_s1v1[:6]] == [
        "Bb4",
        "D5",
        "G5",
        "F5",
        "Eb5",
        "D5",
    ]
    assert [e.duration_qn.to_compact_str() for e in m15_s1v1[3:6]] == ["1/2", "1/6", "1/3"]

    m16_s1 = measures[15].part_measures[0].staves[0].voices
    assert len(m16_s1) == 2  # Soprano melody + inner repeated Bb4 voice

    # 3. Measure 38 (mn=37): Double-flat enharmonic spelling Bbb3 with explicit flat-flat accidental
    m38_s1v2 = measures[37].part_measures[0].staves[0].voices[1].events
    last_n_38 = m38_s1v2[-1].notes[0]
    assert last_n_38.written_pitch.scientific_pitch == "Bbb3"
    assert last_n_38.accidental_display is not None
    assert last_n_38.accidental_display.alter_name == "flat-flat"

    # 4. Measure 45..46 (mn=44..45): 3 simultaneous treble voices + 8va climax G7 (MIDI 103, staff_notated G6)
    m45_s1 = measures[44].part_measures[0].staves[0].voices
    assert len(m45_s1) == 3
    # Voice 2 at beat 4 (onset 3/1) is inside the 8va span starting at 7/3!
    m45_v2_last = m45_s1[1].events[-1].notes[0]
    assert m45_v2_last.ottava_shift_octaves == 1
    assert m45_v2_last.staff_notated_pitch is not None
    assert m45_v2_last.staff_notated_pitch.scientific_pitch == "Eb4"
    assert m45_v2_last.written_pitch.scientific_pitch == "Eb5"

    m46_s1v1 = measures[45].part_measures[0].staves[0].voices[0].events
    climax_note = m46_s1v1[1].notes[0]
    assert climax_note.staff_notated_pitch is not None
    assert climax_note.staff_notated_pitch.scientific_pitch == "G6"
    assert climax_note.written_pitch.scientific_pitch == "G7"
    assert climax_note.sounding_pitch.midi_number == 103

    # Verify 13 formal dimension specifications are emitted in round-trip report
    rt_report_json = json.loads(rt_path.read_text(encoding="utf-8"))
    assert len(rt_report_json["dimension_specifications"]) == 13
    assert all(d["mismatch_count"] == 0 for d in rt_report_json["dimension_specifications"])
