"""Semantic round-trip tests covering all 11 complex musical elements and loss-detection guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from medtner.config import ProjectPaths, find_musescore_bin
from medtner.exceptions import MusicologicalLossError, RoundTripMismatchError, ToolNotFoundError
from medtner.rendering.musescore import render_score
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
    SlurMarker,
    StaffMeasure,
    TimeSignatureSpec,
    TranspositionSpec,
    TupletRatio,
    VoiceStream,
)
from medtner.score.musicxml_io import export_canonical_to_musicxml, parse_musicxml_to_canonical
from medtner.score.roundtrip import compare_canonical_scores

SYNTH_SHA = "a" * 64


def _loc(part_id: str, staff: int, voice: str, mc: int, mn: str, onset: str) -> list[EditionWitnessLocator]:
    return [
        EditionWitnessLocator(
            edition_id="SYNTH_ED_COMPLEX",
            score_version_id="synth_complex@1.1.0",
            source_file_sha256=SYNTH_SHA,
            part_id=part_id,
            staff_number=staff,
            voice_id=voice,
            source_measure_mc=mc,
            source_measure_printed=mn,
            source_onset_in_measure_qn=RationalTime(onset),
        )
    ]


def _build_complex_11_elements_score() -> CanonicalScore:
    """Construct a synthetic score exercising all 11 required musical constructs."""
    parts = [
        PartDefinition(
            part_id="piano",
            display_name="Piano",
            abbreviation="Pno.",
            instrument_family="keyboard",
            instrument_code="piano",
            ensemble_role="soloist",
            staves_count=2,
        ),
        PartDefinition(
            part_id="cl_bb",
            display_name="Clarinet in Bb",
            abbreviation="Cl.",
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
        PartDefinition(
            part_id="cb",
            display_name="Contrabass",
            abbreviation="Cb.",
            instrument_family="strings",
            instrument_code="contrabass",
            ensemble_role="orchestra_section",
            staves_count=1,
            transposition=TranspositionSpec(
                is_transposing=True,
                chromatic_semitones=-12,
                diatonic_steps=-7,
            ),
        ),
    ]

    # Measure 1 (mc=1, mn="0"): Anacrusis 1/1 qn in 3/4, key -3 (Eb major / c minor)
    # Includes acciaccatura grace dyad, appoggiatura,enharmonics (F#4 vs Gb4), outer slur #1 start, partial chord tie start
    m1 = Measure(
        measure_mc=1,
        measure_printed="0",
        is_anacrusis=True,
        time_signature=TimeSignatureSpec(beats=3, beat_type=4),
        actual_duration_qn=RationalTime("1/1"),
        key_fifths=-3,
        key_mode="minor",
        tempo_text="Allegro appassionato",
        tempo_bpm_qn=112.0,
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
                                        event_id="EV_M1_GRACE_1",
                                        kind="grace",
                                        grace_type="acciaccatura",
                                        grace_note_type="16th",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("0/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=2, octave=4),
                                                sounding_pitch=PitchSpec(step="F", alter=2, octave=4),
                                            ),
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="B", alter=-2, octave=4),
                                                sounding_pitch=PitchSpec(step="B", alter=-2, octave=4),
                                            ),
                                        ],
                                        slurs=[SlurMarker(slur_id="SL_OUTER", boundary="start", number=1)],
                                        witness_locators=_loc("piano", 1, "1", 1, "0", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M1_CHORD_TIE",
                                        kind="chord",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=0, octave=4),
                                                sounding_pitch=PitchSpec(step="G", alter=0, octave=4),
                                                tie="none",
                                            ),
                                            # Inner chord note tied across barline!
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                tie="start",
                                            ),
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=-1, octave=5),
                                                sounding_pitch=PitchSpec(step="G", alter=-1, octave=5),
                                                tie="none",
                                            ),
                                        ],
                                        articulations=["accent", "tenuto"],
                                        ornaments=["mordent"],
                                        arpeggiated=True,
                                        dynamic_context="mf",
                                        hairpins=[HairpinMarker(kind="crescendo", number=1)],
                                        pedal_state="down",
                                        witness_locators=_loc("piano", 1, "1", 1, "0", "0/1"),
                                    ),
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
                                        event_id="EV_M1_BASS_REST",
                                        kind="rest",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("1/1"),
                                        witness_locators=_loc("piano", 2, "1", 1, "0", "0/1"),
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
                                    # Written A4 -> Sounding G4
                                    ScoreEvent(
                                        event_id="EV_M1_CL",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="A", alter=0, octave=4),
                                                sounding_pitch=PitchSpec(step="G", alter=0, octave=4),
                                            )
                                        ],
                                        articulations=["staccato"],
                                        witness_locators=_loc("cl_bb", 1, "1", 1, "0", "0/1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            PartMeasure(
                part_id="cb",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="bass",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    # Written C3 -> Sounding C2 (-12 semitones, -7 diatonic)
                                    ScoreEvent(
                                        event_id="EV_M1_CB",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("0/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=0, octave=3),
                                                sounding_pitch=PitchSpec(step="C", alter=0, octave=2),
                                            )
                                        ],
                                        playing_technique="pizzicato",
                                        witness_locators=_loc("cb", 1, "1", 1, "0", "0/1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )

    # Measure 2 (mc=2, mn="1"): Full 3/4 bar (movement start = 1/1 qn)
    # Piano Staff 1 Voice 1: beat 1 resolves partial tie ("continue" on C#5!), Beat 2 has NESTED tuplet (5:4 outer, 3:2 inner!), Beat 3 closes outer slur.
    # Piano Staff 1 Voice 2 (INNER VOICE): enters at offset 1/1 qn via <forward> with nested slur #2!
    # Piano Staff 2 Voice 1: 3:2 triplet quarter notes across the whole 3/4 bar (polyrhythm against 5:4 & inner voice!).
    nested_ts = [
        TupletRatio(actual_notes=5, normal_notes=4, normal_type="16th"),
        TupletRatio(actual_notes=3, normal_notes=2, normal_type="16th"),
    ]
    quin_only = [TupletRatio(actual_notes=5, normal_notes=4, normal_type="16th")]
    # Inside 1 beat (1/1 qn) under 5:4 quintuplet of 16ths (each 1/5 qn):
    # First 2 quintuplet slots (duration 2/5 qn) are subdivided into 3 nested triplet notes of 2/15 qn each (3 * 2/15 = 2/5 qn),
    # followed by 3 regular quintuplet 16ths of 1/5 qn each (2/5 + 3/5 = 1/1 qn exact!).
    m2 = Measure(
        measure_mc=2,
        measure_printed="1",
        is_anacrusis=False,
        time_signature=TimeSignatureSpec(beats=3, beat_type=4),
        actual_duration_qn=RationalTime("3/1"),
        key_fifths=-3,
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
                                        event_id="EV_M2_S1V1_B1",
                                        kind="chord",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="A", alter=-1, octave=4),
                                                sounding_pitch=PitchSpec(step="A", alter=-1, octave=4),
                                                tie="none",
                                            ),
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                tie="continue",
                                            ),
                                        ],
                                        pedal_state="change",
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "0/1"),
                                    ),
                                    # Nested tuplet: 3 notes of 2/15 qn
                                    ScoreEvent(
                                        event_id="EV_M2_NEST_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("1/1"),
                                        onset_in_movement_qn=RationalTime("2/1"),
                                        duration_qn=RationalTime("2/15"),
                                        tuplet_stack=nested_ts,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="C", alter=1, octave=5),
                                                tie="stop",
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "1/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_NEST_2",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("17/15"),
                                        onset_in_movement_qn=RationalTime("32/15"),
                                        duration_qn=RationalTime("2/15"),
                                        tuplet_stack=nested_ts,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="D", alter=-1, octave=5),
                                                sounding_pitch=PitchSpec(step="D", alter=-1, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "17/15"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_NEST_3",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("19/15"),
                                        onset_in_movement_qn=RationalTime("34/15"),
                                        duration_qn=RationalTime("2/15"),
                                        tuplet_stack=nested_ts,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="E", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="E", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "19/15"),
                                    ),
                                    # Remaining 3 quintuplet 16ths of 1/5 qn each
                                    ScoreEvent(
                                        event_id="EV_M2_QUIN_4",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("7/5"),
                                        onset_in_movement_qn=RationalTime("12/5"),
                                        duration_qn=RationalTime("1/5"),
                                        tuplet_stack=quin_only,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="F", alter=1, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "7/5"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_QUIN_5",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("8/5"),
                                        onset_in_movement_qn=RationalTime("13/5"),
                                        duration_qn=RationalTime("1/5"),
                                        tuplet_stack=quin_only,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=-1, octave=5),
                                                sounding_pitch=PitchSpec(step="G", alter=-1, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "8/5"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_QUIN_6",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("9/5"),
                                        onset_in_movement_qn=RationalTime("14/5"),
                                        duration_qn=RationalTime("1/5"),
                                        tuplet_stack=quin_only,
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="A", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="A", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "9/5"),
                                    ),
                                    # Beat 3 with appoggiatura + trill + outer slur stop + hairpin stop
                                    ScoreEvent(
                                        event_id="EV_M2_APPOGG",
                                        kind="grace",
                                        grace_type="appoggiatura",
                                        grace_note_type="eighth",
                                        onset_in_measure_qn=RationalTime("2/1"),
                                        onset_in_movement_qn=RationalTime("3/1"),
                                        duration_qn=RationalTime("0/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="B", alter=1, octave=4),
                                                sounding_pitch=PitchSpec(step="B", alter=1, octave=4),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "2/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_S1V1_B3",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("2/1"),
                                        onset_in_movement_qn=RationalTime("3/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="C", alter=0, octave=5),
                                            )
                                        ],
                                        articulations=["strong_accent"],
                                        ornaments=["trill", "turn"],
                                        hairpins=[HairpinMarker(kind="stop", number=1)],
                                        slurs=[SlurMarker(slur_id="SL_OUTER", boundary="stop", number=1)],
                                        pedal_state="up",
                                        witness_locators=_loc("piano", 1, "1", 2, "1", "2/1"),
                                    ),
                                ],
                            ),
                            # INNER ALTO VOICE on Staff 1 (Voice 2) entering mid-measure at onset 1/1!
                            VoiceStream(
                                voice_id="2",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_M2_INNER_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("1/1"),
                                        onset_in_movement_qn=RationalTime("2/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="E", alter=1, octave=4),
                                                sounding_pitch=PitchSpec(step="E", alter=1, octave=4),
                                            )
                                        ],
                                        slurs=[SlurMarker(slur_id="SL_INNER", boundary="start", number=2)],
                                        witness_locators=_loc("piano", 1, "2", 2, "1", "1/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_INNER_2",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("2/1"),
                                        onset_in_movement_qn=RationalTime("3/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=1, octave=4),
                                                sounding_pitch=PitchSpec(step="F", alter=1, octave=4),
                                            )
                                        ],
                                        slurs=[SlurMarker(slur_id="SL_INNER", boundary="stop", number=2)],
                                        witness_locators=_loc("piano", 1, "2", 2, "1", "2/1"),
                                    ),
                                ],
                            ),
                        ],
                    ),
                    # Staff 2: 3:2 quarter-note triplets (each 2/3 qn -> 3 * 2/3 = 2/1 qn) + quarter note (1/1 qn)
                    StaffMeasure(
                        staff_number=2,
                        clef="bass",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_M2_LH_T1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("2/3"),
                                        tuplet_stack=[TupletRatio(actual_notes=3, normal_notes=2, normal_type="quarter")],
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=0, octave=3),
                                                sounding_pitch=PitchSpec(step="C", alter=0, octave=3),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 2, "1", 2, "1", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_LH_T2",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("2/3"),
                                        onset_in_movement_qn=RationalTime("5/3"),
                                        duration_qn=RationalTime("2/3"),
                                        tuplet_stack=[TupletRatio(actual_notes=3, normal_notes=2, normal_type="quarter")],
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=0, octave=3),
                                                sounding_pitch=PitchSpec(step="G", alter=0, octave=3),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 2, "1", 2, "1", "2/3"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_LH_T3",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("4/3"),
                                        onset_in_movement_qn=RationalTime("7/3"),
                                        duration_qn=RationalTime("2/3"),
                                        tuplet_stack=[TupletRatio(actual_notes=3, normal_notes=2, normal_type="quarter")],
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="E", alter=-1, octave=4),
                                                sounding_pitch=PitchSpec(step="E", alter=-1, octave=4),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 2, "1", 2, "1", "4/3"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M2_LH_B3",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("2/1"),
                                        onset_in_movement_qn=RationalTime("3/1"),
                                        duration_qn=RationalTime("1/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="C", alter=0, octave=2),
                                                sounding_pitch=PitchSpec(step="C", alter=0, octave=2),
                                            )
                                        ],
                                         witness_locators=_loc("piano", 2, "1", 2, "1", "2/1"),
                                    ),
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
                                    # Written F#5 -> Sounding E5
                                    ScoreEvent(
                                        event_id="EV_M2_CL_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="E", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("cl_bb", 1, "1", 2, "1", "0/1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            PartMeasure(
                part_id="cb",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="bass",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_M2_CB_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("1/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="G", alter=0, octave=2),
                                                sounding_pitch=PitchSpec(step="G", alter=0, octave=1),
                                            )
                                        ],
                                        witness_locators=_loc("cb", 1, "1", 2, "1", "0/1"),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )

    # Measure 3 (mc=3, mn="2"): KEY & TIME SIGNATURE CHANGE to 5/4 and +2 (D major)!
    m3 = Measure(
        measure_mc=3,
        measure_printed="2",
        is_anacrusis=False,
        time_signature=TimeSignatureSpec(beats=5, beat_type=4),
        actual_duration_qn=RationalTime("5/1"),
        key_fifths=2,
        key_mode="major",
        barline_right="light-heavy",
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
                                        event_id="EV_M3_P1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("4/1"),
                                        duration_qn=RationalTime("3/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="F", alter=1, octave=5),
                                                sounding_pitch=PitchSpec(step="F", alter=1, octave=5),
                                            )
                                        ],
                                        dynamic_context="ff",
                                        witness_locators=_loc("piano", 1, "1", 3, "2", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M3_P2",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("3/1"),
                                        onset_in_movement_qn=RationalTime("7/1"),
                                        duration_qn=RationalTime("2/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="D", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="D", alter=0, octave=5),
                                            )
                                        ],
                                        fermata="inverted",
                                        witness_locators=_loc("piano", 1, "1", 3, "2", "3/1"),
                                    ),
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
                                        event_id="EV_M3_LH_1",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("4/1"),
                                        duration_qn=RationalTime("4/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="D", alter=0, octave=2),
                                                sounding_pitch=PitchSpec(step="D", alter=0, octave=2),
                                            )
                                        ],
                                        witness_locators=_loc("piano", 2, "1", 3, "2", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M3_LH_2",
                                        kind="rest",
                                        onset_in_measure_qn=RationalTime("4/1"),
                                        onset_in_movement_qn=RationalTime("8/1"),
                                        duration_qn=RationalTime("1/1"),
                                        witness_locators=_loc("piano", 2, "1", 3, "2", "4/1"),
                                    ),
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
                                    # Written E5 -> Sounding D5 in new D-major section
                                    ScoreEvent(
                                        event_id="EV_M3_CL",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("4/1"),
                                        duration_qn=RationalTime("4/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="E", alter=0, octave=5),
                                                sounding_pitch=PitchSpec(step="D", alter=0, octave=5),
                                            )
                                        ],
                                        witness_locators=_loc("cl_bb", 1, "1", 3, "2", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M3_CL_R",
                                        kind="rest",
                                        onset_in_measure_qn=RationalTime("4/1"),
                                        onset_in_movement_qn=RationalTime("8/1"),
                                        duration_qn=RationalTime("1/1"),
                                        witness_locators=_loc("cl_bb", 1, "1", 3, "2", "4/1"),
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            ),
            PartMeasure(
                part_id="cb",
                staves=[
                    StaffMeasure(
                        staff_number=1,
                        clef="bass",
                        voices=[
                            VoiceStream(
                                voice_id="1",
                                events=[
                                    ScoreEvent(
                                        event_id="EV_M3_CB",
                                        kind="note",
                                        onset_in_measure_qn=RationalTime("0/1"),
                                        onset_in_movement_qn=RationalTime("4/1"),
                                        duration_qn=RationalTime("4/1"),
                                        notes=[
                                            NoteAtom(
                                                written_pitch=PitchSpec(step="D", alter=0, octave=3),
                                                sounding_pitch=PitchSpec(step="D", alter=0, octave=2),
                                            )
                                        ],
                                        witness_locators=_loc("cb", 1, "1", 3, "2", "0/1"),
                                    ),
                                    ScoreEvent(
                                        event_id="EV_M3_CB_R",
                                        kind="rest",
                                        onset_in_measure_qn=RationalTime("4/1"),
                                        onset_in_movement_qn=RationalTime("8/1"),
                                        duration_qn=RationalTime("1/1"),
                                        witness_locators=_loc("cb", 1, "1", 3, "2", "4/1"),
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )

    return CanonicalScore(
        score_version_id="synth_complex@1.1.0",
        work_id="SYNTH_COMPLEX_SUITE",
        edition_id="SYNTH_ED_COMPLEX",
        source_file_sha256=SYNTH_SHA,
        source_format="synthetic",
        is_synthetic_fixture=True,
        parts=parts,
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="[SYNTHETIC] 11-Element Semantic Round-Trip Torture Suite",
                measures=[m1, m2, m3],
            )
        ],
    )


def test_all_11_complex_musical_elements_semantic_roundtrip_and_cli_render() -> None:
    paths = ProjectPaths.from_root()
    original = _build_complex_11_elements_score()

    xml_text = export_canonical_to_musicxml(original)
    xml_out = paths.synthetic_smoke_dir / "complex_11_elements.musicxml"
    xml_out.write_text(xml_text, encoding="utf-8", newline="\n")

    reconstructed = parse_musicxml_to_canonical(musicxml_path=xml_out, strict=True)
    report = compare_canonical_scores(original, reconstructed, require_source_sha256=True)
    report.assert_passed()

    assert report.summary_counts["unexplained_pitch_changes"] == 0
    assert report.summary_counts["enharmonic_spelling_mismatches"] == 0
    assert report.summary_counts["unexplained_duration_changes"] == 0
    assert report.summary_counts["voice_mismatches"] == 0
    assert report.summary_counts["tie_mismatches"] == 0
    assert report.summary_counts["slur_mismatches"] == 0
    assert report.summary_counts["tuplet_mismatches"] == 0
    assert report.summary_counts["articulation_accent_mismatches"] == 0
    assert report.summary_counts["ornament_grace_mismatches"] == 0
    assert report.summary_counts["dynamic_pedal_mismatches"] == 0
    assert report.summary_counts["missing_source_locators"] == 0

    # Also verify MuseScore 4.6.5 renders this complex orchestral/polyrhythmic MusicXML without error when installed
    try:
        find_musescore_bin()
    except ToolNotFoundError:
        return
    pdf_res = render_score(
        input_path=xml_out,
        output_path=paths.synthetic_smoke_dir / "complex_11_elements.pdf",
    )
    assert pdf_res.output_path.read_bytes().startswith(b"%PDF-")


def test_comparator_and_parser_reject_silent_enharmonic_voice_and_repeat_losses(tmp_path: Path) -> None:
    original = _build_complex_11_elements_score()
    xml_text = export_canonical_to_musicxml(original)

    # 1. Corrupt enharmonic spelling F#5 -> Gb5 (same MIDI pitch 78!) in Measure 3
    enharmonic_corrupted_xml = xml_text.replace(
        "<step>F</step>\n          <alter>1</alter>\n          <octave>5</octave>",
        "<step>G</step>\n          <alter>-1</alter>\n          <octave>5</octave>",
        1,
    )
    rec_enh = parse_musicxml_to_canonical(musicxml_text=enharmonic_corrupted_xml, strict=True)
    rep_enh = compare_canonical_scores(original, rec_enh, require_source_sha256=True)
    assert not rep_enh.passed
    assert rep_enh.summary_counts["enharmonic_spelling_mismatches"] >= 1
    with pytest.raises(RoundTripMismatchError):
        rep_enh.assert_passed()

    # 2. Corrupt inner voice assignment <voice>S1V2</voice> -> <voice>S1V4</voice> on Staff 1
    assert "<voice>S1V2</voice>" in xml_text
    voice_corrupted_xml = xml_text.replace("<voice>S1V2</voice>", "<voice>S1V4</voice>")
    rec_vc = parse_musicxml_to_canonical(musicxml_text=voice_corrupted_xml, strict=True)
    rep_vc = compare_canonical_scores(original, rec_vc, require_source_sha256=True)
    assert not rep_vc.passed
    assert rep_vc.summary_counts["voice_mismatches"] >= 1
    assert rep_vc.voice_mismatch_report["mismatch_count"] >= 1

    # 3. Inject un-unfolded repeat barline into MusicXML -> strict=True must raise MusicologicalLossError!
    repeat_xml = xml_text.replace(
        "<bar-style>light-heavy</bar-style>",
        "<bar-style>light-heavy</bar-style><repeat direction='backward'/>",
    )
    with pytest.raises(MusicologicalLossError, match="UNSUPPORTED_MUSICXML_REPEAT_OR_VOLTA"):
        parse_musicxml_to_canonical(musicxml_text=repeat_xml, strict=True)
