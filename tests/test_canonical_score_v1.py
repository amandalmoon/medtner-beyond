"""Tests for versioned concerto/symphony-ready CanonicalScore v1.0.0 (Modification #3)."""

from __future__ import annotations

import json

import jsonschema
import pytest
from pydantic import ValidationError

from medtner import CANONICAL_SCORE_SCHEMA_VERSION
from medtner.knowledge.loader import generate_json_schemas
from medtner.score.models import (
    CanonicalScore,
    EditionWitnessLocator,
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
    TranspositionSpec,
    TupletRatio,
    VoiceStream,
)


def _witness(mc: int, mn: str) -> list[EditionWitnessLocator]:
    return [
        EditionWitnessLocator(
            edition_id="SYNTH_ORCH_ED_01",
            score_version_id="synth_orch@1.0.0",
            source_measure_mc=mc,
            source_measure_printed=mn,
            source_page=1,
        )
    ]


def test_orchestral_transposing_divisi_and_rational_tuplet_score_validates_against_json_schema() -> None:
    parts = [
        PartDefinition(
            part_id="solo_vln",
            display_name="Solo Violin",
            abbreviation="Vln. Solo",
            instrument_family="strings",
            instrument_code="violin_solo",
            ensemble_role="soloist",
            staves_count=1,
        ),
        PartDefinition(
            part_id="cl_bb_1",
            display_name="Clarinet in Bb 1",
            abbreviation="Cl. 1",
            instrument_family="woodwinds",
            instrument_code="clarinet_bb",
            ensemble_role="orchestra_principal",
            staves_count=1,
            # Sounding is a major 2nd (-2 semitones, -1 diatonic step) below written
            transposition=TranspositionSpec(
                is_transposing=True,
                chromatic_semitones=-2,
                diatonic_steps=-1,
            ),
        ),
        PartDefinition(
            part_id="hn_f_1",
            display_name="Horn in F 1",
            abbreviation="Hn. 1",
            instrument_family="brass",
            instrument_code="horn_f",
            ensemble_role="orchestra_principal",
            staves_count=1,
            # Sounding is a perfect 5th (-7 semitones, -4 diatonic steps) below written
            transposition=TranspositionSpec(
                is_transposing=True,
                chromatic_semitones=-7,
                diatonic_steps=-4,
            ),
        ),
        PartDefinition(
            part_id="vln_i",
            display_name="Violins I",
            abbreviation="Vlns. I",
            instrument_family="strings",
            instrument_code="violin_section",
            ensemble_role="orchestra_section",
            staves_count=1,
        ),
    ]

    # Measure mc=1 is a 1-beat anacrusis (printed "0"), followed by Measure mc=2 in 3/4 (printed "1")
    m1 = Measure(
        measure_mc=1,
        measure_printed="0",
        is_anacrusis=True,
        time_signature=TimeSignatureSpec(beats=3, beat_type=4),
        actual_duration_qn=RationalTime("1/1"),
        key_fifths=-1,
        tempo_text="Allegro risoluto",
        part_measures=[
            PartMeasure(
                part_id="solo_vln",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="treble",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    # Playable fifth double-stop D4 + A4
                                    ScoreEvent(
                                        event_id="EV_ANACRUSIS_SOLO",
                                        kind="chord",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="D", alter=0, octave=4),
                                                sounding_pitch=PitchSpec(step="D", alter=0, octave=4),
                                                string_number=3,
                                                bowing="up",
                                            ),
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="A", alter=0, octave=4),
                                                sounding_pitch=PitchSpec(step="A", alter=0, octave=4),
                                                string_number=2,
                                                bowing="up",
                                            ),
                                        ],
                                        dynamic_context="f",
                                        playing_technique="arco",
                                        witness_locators=_witness(1, "0"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )

    # Measure mc=2 starts at movement offset 1/1; Clarinet plays triplet (duration 2/3 + 2/3 + 2/3 = 2/1) + 1/1
    m2 = Measure(
        measure_mc=2,
        measure_printed="1",
        is_anacrusis=False,
        time_signature=TimeSignatureSpec(beats=3, beat_type=4),
        actual_duration_qn=RationalTime("3/1"),
        part_measures=[
            PartMeasure(
                part_id="cl_bb_1",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="treble",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    # Written G#4 -> Sounding F#4 (-2 semitones, -1 diatonic step G->F)
                                    ScoreEvent(
                                        event_id="EV_CL_TRIPLET_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("2/3"),
                                        tuplet_stack=[TupletRatio(actual_notes=3, normal_notes=2)],
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=1, octave=4),
                                                sounding_pitch=PitchSpec(step="F", alter=1, octave=4),
                                            )
                                        ],
                                        witness_locators=_witness(2, "1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            PartMeasure(
                part_id="hn_f_1",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="treble",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    # Written C5 -> Sounding F4 (-7 semitones, -4 diatonic steps C5->F4)
                                    ScoreEvent(
                                        event_id="EV_HN_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="F", alter=0, octave=4),
                                            )
                                        ],
                                        witness_locators=_witness(2, "1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            PartMeasure(
                part_id="vln_i",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="treble",
                        voices=[
                            VoiceStream(
                                voice_id="div_1",
                                divisi_group="div_a2_upper",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_VLN_DIV_UPPER",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="A", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="A", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_witness(2, "1"),
                                    )
                                ],
                            ),
                            VoiceStream(
                                voice_id="div_2",
                                divisi_group="div_a2_lower",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_VLN_DIV_LOWER",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="F", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_witness(2, "1"),
                                    )
                                ],
                            ),
                        ],
                    )
                ],
            ),
        ],
    )

    score = CanonicalScore(
        score_version_id="synth_orch@1.0.0",
        work_id="SYNTH_CONCERTO_01",
        edition_id="SYNTH_ORCH_ED_01",
        is_synthetic_fixture=True,
        parts=parts,
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="I. Allegro",
                attacca_next=True,
                measures=[m1, m2],
            )
        ],
    )

    # Validate serialized payload against Draft 2020-12 JSON Schema
    schemas = generate_json_schemas()
    payload = json.loads(score.model_dump_json())
    jsonschema.Draft202012Validator(schemas["canonical_score.schema.json"]).validate(payload)
    assert payload["schema_version"] == CANONICAL_SCORE_SCHEMA_VERSION


def test_transposing_enharmonic_mismatch_is_rejected() -> None:
    """Clarinet in Bb written D5 must sound C5, never enharmonic B#4."""
    cl_part = PartDefinition(
        part_id="cl_bb",
        display_name="Clarinet in Bb",
        instrument_family="woodwinds",
        instrument_code="clarinet_bb",
        ensemble_role="orchestra_principal",
        transposition=TranspositionSpec(
            is_transposing=True,
            chromatic_semitones=-2,
            diatonic_steps=-1,
        ),
    )

    # B#4 has MIDI 72 (same as C5!), so chromatic diff is -2, but diatonic step diff is -2 instead of -1!
    with pytest.raises(ValidationError, match="enharmonic spelling"):
        CanonicalScore(
            score_version_id="synth@1.0.0",
            work_id="SYNTH_W",
            edition_id="SYNTH_E",
            is_synthetic_fixture=True,
            parts=[cl_part],
            movements=[
                Movement(
                    movement_id="mov_1",
                    movement_number=1,
                    title="I",
                    measures=[
                        Measure(
                            measure_mc=1,
                            measure_printed="1",
                            time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                            actual_duration_qn=RationalTime("4/1"),
                            part_measures=[
                                PartMeasure(
                                    part_id="cl_bb",
                                    staves=[
                                        StaffMeasure(
                                            staff_number=1,
                                            voices=[
                                                VoiceStream(
                                                    voice_id="1",
                                                    events=[
                                                        ScoreEvent(
                                                            event_id="EV_BAD_ENHARMONIC",
                                                            kind="note",
                                                            onset_in_measure_qn=RationalTime("0/1"),
                                                            onset_in_movement_qn=RationalTime("0/1"),
                                                            duration_qn=RationalTime("4/1"),
                                                            notes=[
                                                                NoteAtom(
                                                                    written_pitch=PitchSpec(
                                                                        step="D", alter=0, octave=5
                                                                    ),
                                                                    sounding_pitch=PitchSpec(
                                                                        step="B", alter=1, octave=4
                                                                    ),
                                                                )
                                                            ],
                                                            witness_locators=_witness(1, "1"),
                                                        )
                                                    ],
                                                )
                                            ],
                                        )
                                    ],
                                )
                            ],
                        )
                    ],
                )
            ],
        )
