"""Versioned CanonicalScore schema (v1.1.0) with 4-way pitch, spans, beams, accidentals, and stable IDs."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtner import CANONICAL_SCORE_SCHEMA_VERSION
from medtner.score.diagnostics import ConversionDiagnostics

SEMVER_PATTERN = r"^\d+\.\d+\.\d+$"
ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"
SHA256_PATTERN = r"^[a-f0-9]{64}$"

STEP_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
STEP_TO_DIATONIC_INDEX: dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}
DIATONIC_INDEX_TO_STEP: tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
ALTER_SYMBOLS: dict[int, str] = {
    -2: "bb",
    -1: "b",
    0: "",
    1: "#",
    2: "##",
}

InstrumentFamily = Literal[
    "keyboard",
    "strings",
    "woodwinds",
    "brass",
    "percussion",
    "harp_plucked",
    "voice",
]

EnsembleRole = Literal[
    "soloist",
    "orchestra_section",
    "orchestra_principal",
    "chamber",
    "accompaniment",
]

GraceType = Literal[
    "none",
    "acciaccatura",
    "appoggiatura",
    "grace16",
    "grace32",
    "grace",
]

BeamState = Literal[
    "none",
    "auto",
    "begin",
    "continue",
    "end",
    "no_beam",
]

OttavaSubtype = Literal["8va", "8vb", "15ma", "15mb"]

OTTAVA_SUBTYPE_TO_OCTAVES: dict[str, int] = {
    "8va": 1,
    "8vb": -1,
    "15ma": 2,
    "15mb": -2,
}


class ScoreStrictModel(BaseModel):
    """Strict immutable base model for symbolic score representations."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RationalTime(ScoreStrictModel):
    """Exact rational quarter-note duration or offset (never floating point)."""

    num: int
    den: int = Field(gt=0)

    def __init__(self, value: str | int | Fraction | None = None, **data: Any) -> None:
        if value is not None and not data:
            coerced = self._coerce_rational(value)
            if isinstance(coerced, dict):
                super().__init__(**coerced)
                return
        super().__init__(**data)

    @model_validator(mode="before")
    @classmethod
    def _coerce_rational(cls, value: Any) -> Any:
        if isinstance(value, RationalTime):
            return {"num": value.num, "den": value.den}
        if isinstance(value, Fraction):
            return {"num": value.numerator, "den": value.denominator}
        if isinstance(value, int):
            return {"num": value, "den": 1}
        if isinstance(value, str):
            parts = value.strip().split("/")
            if len(parts) == 1:
                return {"num": int(parts[0]), "den": 1}
            if len(parts) == 2:
                frac = Fraction(int(parts[0]), int(parts[1]))
                return {"num": frac.numerator, "den": frac.denominator}
            raise ValueError(f"Invalid RationalTime string: {value!r}")
        if isinstance(value, dict) and "num" in value and "den" in value:
            frac = Fraction(int(value["num"]), int(value["den"]))
            return {"num": frac.numerator, "den": frac.denominator}
        return value

    def as_fraction(self) -> Fraction:
        return Fraction(self.num, self.den)

    def to_compact_str(self) -> str:
        return f"{self.num}/{self.den}"


class PitchSpec(ScoreStrictModel):
    """Exact enharmonically spelled musical pitch."""

    step: Literal["C", "D", "E", "F", "G", "A", "B"]
    alter: int = Field(default=0, ge=-2, le=2)
    octave: int = Field(ge=-1, le=10)

    @property
    def midi_number(self) -> int:
        return (self.octave + 1) * 12 + STEP_TO_SEMITONE[self.step] + self.alter

    @property
    def diatonic_number(self) -> int:
        return self.octave * 7 + STEP_TO_DIATONIC_INDEX[self.step]

    @property
    def enharmonic_spelling(self) -> str:
        return f"{self.step}{ALTER_SYMBOLS[self.alter]}"

    @property
    def scientific_pitch(self) -> str:
        return f"{self.enharmonic_spelling}{self.octave}"

    def transpose(self, *, diatonic_steps: int, chromatic_semitones: int) -> PitchSpec:
        """Compute exact enharmonic transposition by diatonic steps and chromatic semitones."""
        if diatonic_steps == 0 and chromatic_semitones == 0:
            return self
        target_diatonic = self.diatonic_number + diatonic_steps
        target_octave, step_idx = divmod(target_diatonic, 7)
        target_step = DIATONIC_INDEX_TO_STEP[step_idx]
        target_midi = self.midi_number + chromatic_semitones
        natural_midi = (target_octave + 1) * 12 + STEP_TO_SEMITONE[target_step]
        target_alter = target_midi - natural_midi
        if target_alter < -2 or target_alter > 2:
            raise ValueError(
                f"Transposing {self.scientific_pitch} by (diatonic={diatonic_steps}, "
                f"chromatic={chromatic_semitones}) yields out-of-range alter={target_alter}."
            )
        return PitchSpec(step=target_step, alter=target_alter, octave=target_octave)


def make_stable_event_id(
    *,
    movement_id: str,
    part_id: str,
    staff_number: int,
    voice_id: str,
    measure_mc: int,
    onset_qn: RationalTime,
    kind: str,
    ordinal_at_onset: int = 0,
) -> str:
    """Build a coordinate-addressed deterministic event ID invariant under re-serialization."""
    safe_v = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in voice_id)
    onset_tok = f"{onset_qn.num}_{onset_qn.den}"
    return (
        f"ev.{movement_id}.{part_id}.s{staff_number}.v{safe_v}."
        f"mc{measure_mc}.on{onset_tok}.{kind}.{ordinal_at_onset}"
    )


def make_stable_note_id(event_id: str, atom_index: int, written_pitch: PitchSpec) -> str:
    """Build a deterministic chord-internal note ID."""
    alt_tok = (
        f"p{written_pitch.alter}"
        if written_pitch.alter > 0
        else f"m{abs(written_pitch.alter)}"
        if written_pitch.alter < 0
        else "n0"
    )
    oct_tok = f"o{written_pitch.octave}" if written_pitch.octave >= 0 else f"om{abs(written_pitch.octave)}"
    return f"nt.{event_id}.i{atom_index}.{written_pitch.step}{alt_tok}{oct_tok}"


class AccidentalDisplaySpec(ScoreStrictModel):
    """Explicit, cautionary, or editorial accidental notation preserved from the source score."""

    alter_name: str = Field(min_length=1)
    role: Literal["explicit", "cautionary", "editorial"] = "explicit"
    bracket_style: Literal["none", "parentheses", "brackets"] = "none"


class ExternalHarmonyAnnotation(ScoreStrictModel):
    """Verbatim external corpus harmony annotation separated from project functional analysis."""

    corpus_source: str = Field(min_length=1)
    raw_label: str = Field(min_length=1)
    is_project_functional_interpretation: Literal[False] = False


class TranspositionSpec(ScoreStrictModel):
    """Exact chromatic and diatonic transposition (sounding minus written)."""

    is_transposing: bool = False
    chromatic_semitones: int = 0
    diatonic_steps: int = 0

    @model_validator(mode="after")
    def _validate_transposition(self) -> TranspositionSpec:
        if not self.is_transposing and (
            self.chromatic_semitones != 0 or self.diatonic_steps != 0
        ):
            raise ValueError(
                "Non-transposing instrument must have chromatic_semitones=0 and diatonic_steps=0."
            )
        if self.is_transposing and self.chromatic_semitones == 0 and self.diatonic_steps == 0:
            raise ValueError(
                "Transposing instrument must specify non-zero transposition intervals."
            )
        return self


class PartDefinition(ScoreStrictModel):
    """Instrument or vocal part definition supporting orchestral scores."""

    part_id: str = Field(pattern=ID_PATTERN)
    display_name: str = Field(min_length=1)
    abbreviation: str = ""
    instrument_family: InstrumentFamily
    instrument_code: str = Field(min_length=1)
    ensemble_role: EnsembleRole
    staves_count: int = Field(default=1, ge=1, le=4)
    transposition: TranspositionSpec = Field(default_factory=TranspositionSpec)


class EditionWitnessLocator(ScoreStrictModel):
    """Full provenance link from a canonical event/note to source hash, edition, part, voice, measure, and time."""

    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    part_id: str | None = None
    staff_number: int | None = Field(default=None, ge=1)
    voice_id: str | None = None
    source_measure_mc: int = Field(ge=1)
    source_measure_printed: str = Field(min_length=1)
    source_onset_in_measure_qn: RationalTime | None = None
    note_index_in_chord: int | None = Field(default=None, ge=0)
    source_page: int | None = Field(default=None, ge=1)
    source_system: int | None = Field(default=None, ge=1)
    source_bbox: tuple[float, float, float, float] | None = None
    extraction_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TupletRatio(ScoreStrictModel):
    """Tuplet time-modification ratio (e.g., 3:2 triplet, 5:4 quintuplet, or nested tuplets)."""

    actual_notes: int = Field(ge=1)
    normal_notes: int = Field(ge=1)
    normal_type: str | None = None
    tuplet_id: str | None = None


class SlurMarker(ScoreStrictModel):
    """Event-attached slur boundary marker."""

    slur_id: str = Field(min_length=1)
    boundary: Literal["start", "stop"]
    number: int = Field(default=1, ge=1, le=16)


class HairpinMarker(ScoreStrictModel):
    """Dynamic wedge (crescendo/diminuendo) boundary with explicit staff vs per-voice scope."""

    kind: Literal["crescendo", "diminuendo", "stop"]
    number: int = Field(default=1, ge=1, le=8)
    span_id: str | None = None
    voice_id: str | None = None
    voice_scope: Literal["staff", "voice_specific"] = "staff"


class PedalMarker(ScoreStrictModel):
    """Explicit pedal boundary marker preserving 1:1 source pedal starts/changes/stops."""

    kind: Literal["start", "change", "stop"]
    placement: Literal["before", "after"] = "after"
    span_id: str | None = None


class OttavaSpan(ScoreStrictModel):
    """Lossless Ottava (8va/8vb/15ma/15mb) span with exact measure/onset and event endpoints."""

    span_id: str = Field(pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    subtype: OttavaSubtype
    octave_shift: int = Field(ge=-2, le=2)
    start_measure_mc: int = Field(ge=1)
    start_measure_printed: str = Field(min_length=1)
    start_onset_qn: RationalTime
    start_movement_onset_qn: RationalTime
    start_event_id: str | None = None
    end_measure_mc: int = Field(ge=1)
    end_measure_printed: str = Field(min_length=1)
    end_onset_qn: RationalTime
    end_movement_onset_qn: RationalTime
    end_event_id: str | None = None

    @model_validator(mode="after")
    def _validate_ottava_span(self) -> OttavaSpan:
        expected_shift = OTTAVA_SUBTYPE_TO_OCTAVES[self.subtype]
        if self.octave_shift != expected_shift:
            raise ValueError(
                f"OttavaSpan {self.span_id!r} subtype={self.subtype!r} requires "
                f"octave_shift={expected_shift}, got {self.octave_shift}."
            )
        if self.end_movement_onset_qn.as_fraction() < self.start_movement_onset_qn.as_fraction():
            raise ValueError(f"OttavaSpan {self.span_id!r} ends before it starts.")
        return self


class SlurSpan(ScoreStrictModel):
    """Paired slur connectivity span independent of MusicXML slur slot number."""

    slur_id: str = Field(pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    start_staff: int = Field(ge=1)
    start_voice: str = Field(min_length=1)
    start_measure_mc: int = Field(ge=1)
    start_onset_qn: RationalTime
    start_event_id: str | None = None
    end_staff: int = Field(ge=1)
    end_voice: str = Field(min_length=1)
    end_measure_mc: int = Field(ge=1)
    end_onset_qn: RationalTime
    end_event_id: str | None = None


class HairpinSpan(ScoreStrictModel):
    """Paired dynamic wedge effective scope supporting both staff-wide and voice-specific hairpins."""

    span_id: str = Field(pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str | None = None
    voice_scope: Literal["staff", "voice_specific"] = "staff"
    kind: Literal["crescendo", "diminuendo"]
    start_measure_mc: int = Field(ge=1)
    start_onset_qn: RationalTime
    start_event_id: str | None = None
    end_measure_mc: int = Field(ge=1)
    end_onset_qn: RationalTime
    end_event_id: str | None = None


class PedalSpan(ScoreStrictModel):
    """Paired damper pedal span with exact start and release coordinates."""

    span_id: str = Field(pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    start_measure_mc: int = Field(ge=1)
    start_onset_qn: RationalTime
    start_event_id: str | None = None
    end_measure_mc: int = Field(ge=1)
    end_onset_qn: RationalTime
    end_event_id: str | None = None


class NoteAtom(ScoreStrictModel):
    """Individual notehead verifying 4-way pitch consistency (staff_notated -> written -> sounding)."""

    note_id: str | None = Field(default=None, pattern=ID_PATTERN)
    staff_notated_pitch: PitchSpec | None = None
    ottava_shift_octaves: int = Field(default=0, ge=-3, le=3)
    written_pitch: PitchSpec
    sounding_pitch: PitchSpec
    accidental_display: AccidentalDisplaySpec | None = None
    tie: Literal["none", "start", "continue", "stop"] = "none"
    tie_target_note_id: str | None = None
    fingering: str | None = None
    string_number: int | None = Field(default=None, ge=1, le=7)
    bowing: Literal["none", "up", "down"] = "none"
    staff_override: int | None = Field(default=None, ge=1, le=4)
    note_locator: EditionWitnessLocator | None = None

    @model_validator(mode="after")
    def _validate_ottava_pitch_relation(self) -> NoteAtom:
        if self.staff_notated_pitch is not None:
            expected_written = self.staff_notated_pitch.transpose(
                diatonic_steps=7 * self.ottava_shift_octaves,
                chromatic_semitones=12 * self.ottava_shift_octaves,
            )
            if expected_written != self.written_pitch:
                raise ValueError(
                    f"NoteAtom ottava mismatch: staff_notated_pitch={self.staff_notated_pitch.scientific_pitch} "
                    f"with ottava_shift_octaves={self.ottava_shift_octaves} implies "
                    f"written_pitch={expected_written.scientific_pitch}, got {self.written_pitch.scientific_pitch}."
                )
        elif self.ottava_shift_octaves != 0:
            raise ValueError(
                "NoteAtom with non-zero ottava_shift_octaves must record staff_notated_pitch."
            )
        return self


class ScoreEvent(ScoreStrictModel):
    """Canonical symbolic event in a polyphonic voice stream."""

    event_id: str = Field(pattern=ID_PATTERN)
    kind: Literal["note", "chord", "rest", "grace"]
    onset_in_measure_qn: RationalTime
    onset_in_movement_qn: RationalTime
    duration_qn: RationalTime
    notes: list[NoteAtom] = Field(default_factory=list)
    grace_type: GraceType = "none"
    grace_note_type: str | None = None
    tuplet_stack: list[TupletRatio] = Field(default_factory=list)
    beam_state: BeamState = "none"
    secondary_beams: dict[int, str] = Field(default_factory=dict)
    stem_direction: Literal["none", "up", "down", "double"] = "none"
    cross_staff_offset: int = 0
    articulations: list[str] = Field(default_factory=list)
    ornaments: list[str] = Field(default_factory=list)
    fermata: Literal["none", "upright", "inverted"] = "none"
    arpeggiated: bool = False
    dynamic_context: str | None = None
    hairpins: list[HairpinMarker] = Field(default_factory=list)
    slur_ids: list[str] = Field(default_factory=list)
    slurs: list[SlurMarker] = Field(default_factory=list)
    pedal_state: Literal["none", "down", "change", "up", "half"] = "none"
    pedal_markers: list[PedalMarker] = Field(default_factory=list)
    playing_technique: str | None = None
    staff_text: list[str] = Field(default_factory=list)
    external_harmony_labels: list[ExternalHarmonyAnnotation] = Field(default_factory=list)
    project_functional_harmonies: list[str] = Field(default_factory=list)
    harmony_labels: list[str] = Field(default_factory=list)
    witness_locators: list[EditionWitnessLocator] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_event_kind_and_durations(self) -> ScoreEvent:
        onset_m = self.onset_in_measure_qn.as_fraction()
        onset_mov = self.onset_in_movement_qn.as_fraction()
        dur = self.duration_qn.as_fraction()
        if onset_m < 0 or onset_mov < 0:
            raise ValueError(f"Event {self.event_id!r} cannot have negative onset.")

        if self.kind == "grace":
            if dur != 0:
                raise ValueError(
                    f"Grace event {self.event_id!r} must have symbolic grid duration_qn=0/1."
                )
            if len(self.notes) < 1:
                raise ValueError(f"Grace event {self.event_id!r} requires at least one NoteAtom.")
        else:
            if dur <= 0:
                raise ValueError(
                    f"Non-grace event {self.event_id!r} must have positive duration_qn."
                )
            if self.kind == "rest" and self.notes:
                raise ValueError(f"Rest event {self.event_id!r} cannot contain NoteAtoms.")
            if self.kind == "note" and len(self.notes) != 1:
                raise ValueError(
                    f"Single-note event {self.event_id!r} must have exactly 1 NoteAtom."
                )
            if self.kind == "chord" and len(self.notes) < 2:
                raise ValueError(f"Chord event {self.event_id!r} must have >= 2 NoteAtoms.")
        return self


class VoiceStream(ScoreStrictModel):
    """Independent polyphonic voice or orchestral divisi sub-stream within a staff."""

    voice_id: str = Field(min_length=1)
    divisi_group: str | None = None
    events: list[ScoreEvent] = Field(default_factory=list)


class TimedStaffAnnotation(ScoreStrictModel):
    """Staff-level timed direction/harmony/text occurring at an exact rational onset without requiring a coinciding note onset."""

    kind: Literal["dynamic", "external_harmony", "staff_text"]
    onset_in_measure_qn: RationalTime
    value: str = Field(min_length=1)
    corpus_source: str | None = None


class StaffMeasure(ScoreStrictModel):
    """Single staff slice inside one measure of a part."""

    staff_number: int = Field(ge=1)
    clef: str | None = None
    voices: list[VoiceStream] = Field(default_factory=list)
    timed_annotations: list[TimedStaffAnnotation] = Field(default_factory=list)


class PartMeasure(ScoreStrictModel):
    """All staves of one instrument part within a measure."""

    part_id: str = Field(pattern=ID_PATTERN)
    staves: list[StaffMeasure] = Field(min_length=1)


class TimeSignatureSpec(ScoreStrictModel):
    """Notated meter specification."""

    beats: int = Field(ge=1)
    beat_type: int = Field(ge=1)

    @field_validator("beat_type")
    @classmethod
    def _power_of_two(cls, v: int) -> int:
        if v & (v - 1) != 0:
            raise ValueError(f"beat_type must be a power of 2, got {v}")
        return v

    @property
    def nominal_duration_qn(self) -> Fraction:
        return Fraction(self.beats * 4, self.beat_type)


class Measure(ScoreStrictModel):
    """Measure slice distinguishing monotonic measure count (mc) from printed number (mn)."""

    measure_mc: int = Field(ge=1)
    measure_printed: str = Field(min_length=1)
    is_anacrusis: bool = False
    time_signature: TimeSignatureSpec
    actual_duration_qn: RationalTime
    key_fifths: int | None = Field(default=None, ge=-7, le=7)
    key_mode: Literal["major", "minor"] | None = None
    tempo_text: str | None = None
    tempo_bpm_qn: float | None = Field(default=None, gt=0)
    system_texts: list[str] = Field(default_factory=list)
    barline_right: str | None = None
    part_measures: list[PartMeasure] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_positive_measure_duration(self) -> Measure:
        if self.actual_duration_qn.as_fraction() <= 0:
            raise ValueError(f"Measure mc={self.measure_mc} must have positive actual_duration_qn.")
        return self


class Movement(ScoreStrictModel):
    """Movement container supporting cyclic multi-movement, spans, and attacca structures."""

    movement_id: str = Field(pattern=ID_PATTERN)
    movement_number: int = Field(ge=1)
    title: str = Field(min_length=1)
    attacca_next: bool = False
    measures: list[Measure] = Field(min_length=1)
    ottava_spans: list[OttavaSpan] = Field(default_factory=list)
    slur_spans: list[SlurSpan] = Field(default_factory=list)
    hairpin_spans: list[HairpinSpan] = Field(default_factory=list)
    pedal_spans: list[PedalSpan] = Field(default_factory=list)


class CanonicalScore(ScoreStrictModel):
    """Top-level versioned canonical symbolic score representation."""

    schema_name: Literal["medtner.canonical_score"] = "medtner.canonical_score"
    schema_version: str = Field(default=CANONICAL_SCORE_SCHEMA_VERSION, pattern=SEMVER_PATTERN)
    score_version_id: str = Field(min_length=1)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_relpath: str | None = None
    source_format: Literal["mscx", "musicxml", "canonical_json", "synthetic"] | None = None
    is_synthetic_fixture: bool = False
    parts: list[PartDefinition] = Field(min_length=1)
    movements: list[Movement] = Field(min_length=1)
    diagnostics: ConversionDiagnostics | None = None

    @model_validator(mode="after")
    def _validate_score_invariants(self) -> CanonicalScore:
        parts_map: dict[str, PartDefinition] = {}
        for part in self.parts:
            if part.part_id in parts_map:
                raise ValueError(f"Duplicate part_id {part.part_id!r} in CanonicalScore.")
            parts_map[part.part_id] = part

        seen_event_ids: set[str] = set()
        seen_note_ids: set[str] = set()
        for mov in self.movements:
            mov_event_ids: set[str] = set()
            cumulative_qn = Fraction(0, 1)
            expected_mc = 1
            for measure in mov.measures:
                if measure.measure_mc != expected_mc:
                    raise ValueError(
                        f"Movement {mov.movement_id!r} expected monotonic measure_mc={expected_mc}, "
                        f"got {measure.measure_mc}."
                    )
                expected_mc += 1
                m_dur = measure.actual_duration_qn.as_fraction()

                for pm in measure.part_measures:
                    part_def = parts_map.get(pm.part_id)
                    if part_def is None:
                        raise ValueError(
                            f"Measure mc={measure.measure_mc} references undeclared part_id {pm.part_id!r}."
                        )
                    trans = part_def.transposition
                    for staff in pm.staves:
                        if staff.staff_number > part_def.staves_count:
                            raise ValueError(
                                f"Part {part_def.part_id!r} declares {part_def.staves_count} staves, "
                                f"but measure mc={measure.measure_mc} uses staff {staff.staff_number}."
                            )
                        for voice in staff.voices:
                            for ev in voice.events:
                                if ev.event_id in seen_event_ids:
                                    raise ValueError(f"Duplicate event_id {ev.event_id!r} in score.")
                                seen_event_ids.add(ev.event_id)
                                mov_event_ids.add(ev.event_id)

                                onset_m = ev.onset_in_measure_qn.as_fraction()
                                onset_mov = ev.onset_in_movement_qn.as_fraction()
                                ev_dur = ev.duration_qn.as_fraction()

                                if onset_mov != cumulative_qn + onset_m:
                                    raise ValueError(
                                        f"Event {ev.event_id!r} onset_in_movement_qn={onset_mov} "
                                        f"does not equal measure start ({cumulative_qn}) + "
                                        f"onset_in_measure_qn ({onset_m})."
                                    )
                                if onset_m + ev_dur > m_dur:
                                    raise ValueError(
                                        f"Event {ev.event_id!r} overflows measure mc={measure.measure_mc}: "
                                        f"{onset_m} + {ev_dur} > {m_dur}."
                                    )

                                for note in ev.notes:
                                    if note.note_id is not None:
                                        if note.note_id in seen_note_ids:
                                            raise ValueError(f"Duplicate note_id {note.note_id!r}.")
                                        seen_note_ids.add(note.note_id)

                                    semitone_diff = (
                                        note.sounding_pitch.midi_number
                                        - note.written_pitch.midi_number
                                    )
                                    diatonic_diff = (
                                        note.sounding_pitch.diatonic_number
                                        - note.written_pitch.diatonic_number
                                    )
                                    if semitone_diff != trans.chromatic_semitones:
                                        raise ValueError(
                                            f"Event {ev.event_id!r} in part {part_def.part_id!r}: "
                                            f"sounding-written semitone diff ({semitone_diff}) != "
                                            f"transposition chromatic_semitones ({trans.chromatic_semitones})."
                                        )
                                    if diatonic_diff != trans.diatonic_steps:
                                        raise ValueError(
                                            f"Event {ev.event_id!r} in part {part_def.part_id!r}: "
                                            f"sounding-written diatonic diff ({diatonic_diff}) != "
                                            f"transposition diatonic_steps ({trans.diatonic_steps}). "
                                            "Check enharmonic spelling."
                                        )
                cumulative_qn += m_dur

            # Validate span endpoint event references belong to this movement when populated
            for sp in [*mov.ottava_spans, *mov.slur_spans, *mov.hairpin_spans, *mov.pedal_spans]:
                if sp.start_event_id is not None and sp.start_event_id not in mov_event_ids:
                    raise ValueError(
                        f"Span start_event_id {sp.start_event_id!r} not found in movement {mov.movement_id!r}."
                    )
                if sp.end_event_id is not None and sp.end_event_id not in mov_event_ids:
                    raise ValueError(
                        f"Span end_event_id {sp.end_event_id!r} not found in movement {mov.movement_id!r}."
                    )
        return self
