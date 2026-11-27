"""Versioned CanonicalScore schema (v1.1.0) supporting solo, chamber, concerto, and symphonic scores."""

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
    """Full provenance link from a canonical event to source hash, edition, part, voice, measure, and time."""

    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    part_id: str | None = None
    staff_number: int | None = Field(default=None, ge=1)
    voice_id: str | None = None
    source_measure_mc: int = Field(ge=1)
    source_measure_printed: str = Field(min_length=1)
    source_onset_in_measure_qn: RationalTime | None = None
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
    """Explicit slur start/stop boundary supporting nested/overlapping slurs via number."""

    slur_id: str = Field(min_length=1)
    boundary: Literal["start", "stop"]
    number: int = Field(default=1, ge=1, le=16)


class HairpinMarker(ScoreStrictModel):
    """Dynamic wedge (crescendo/diminuendo) boundary."""

    kind: Literal["crescendo", "diminuendo", "stop"]
    number: int = Field(default=1, ge=1, le=8)


class NoteAtom(ScoreStrictModel):
    """Individual notehead inside a single note, grace note, or multi-note chord/double-stop."""

    written_pitch: PitchSpec
    sounding_pitch: PitchSpec
    tie: Literal["none", "start", "continue", "stop"] = "none"
    fingering: str | None = None
    string_number: int | None = Field(default=None, ge=1, le=7)
    bowing: Literal["none", "up", "down"] = "none"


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
    articulations: list[str] = Field(default_factory=list)
    ornaments: list[str] = Field(default_factory=list)
    fermata: Literal["none", "upright", "inverted"] = "none"
    arpeggiated: bool = False
    dynamic_context: str | None = None
    hairpins: list[HairpinMarker] = Field(default_factory=list)
    slur_ids: list[str] = Field(default_factory=list)
    slurs: list[SlurMarker] = Field(default_factory=list)
    pedal_state: Literal["none", "down", "change", "up", "half"] = "none"
    playing_technique: str | None = None
    staff_text: list[str] = Field(default_factory=list)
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


class StaffMeasure(ScoreStrictModel):
    """Single staff slice inside one measure of a part."""

    staff_number: int = Field(ge=1)
    clef: str | None = None
    voices: list[VoiceStream] = Field(default_factory=list)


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
    barline_right: str | None = None
    part_measures: list[PartMeasure] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_positive_measure_duration(self) -> Measure:
        if self.actual_duration_qn.as_fraction() <= 0:
            raise ValueError(f"Measure mc={self.measure_mc} must have positive actual_duration_qn.")
        return self


class Movement(ScoreStrictModel):
    """Movement container supporting cyclic multi-movement and attacca structures."""

    movement_id: str = Field(pattern=ID_PATTERN)
    movement_number: int = Field(ge=1)
    title: str = Field(min_length=1)
    attacca_next: bool = False
    measures: list[Measure] = Field(min_length=1)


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
        for mov in self.movements:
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
        return self
