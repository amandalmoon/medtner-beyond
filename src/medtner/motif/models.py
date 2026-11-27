"""Pydantic schemas for motif occurrences, musical contexts, transformations, and false-positive records."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtner import MOTIF_LINEAGE_SCHEMA_VERSION
from medtner.score.models import ID_PATTERN, SEMVER_PATTERN, SHA256_PATTERN, RationalTime

DetectionSource = Literal["manual_seed", "automated_detector", "independent_human_review"]

ReviewStatus = Literal[
    "curated_seed",
    "candidate",
    "human_reviewed_confirmed",
    "rejected_false_positive",
]

TransformationType = Literal[
    "exact_recurrence",
    "exact_transposition",
    "tonal_diatonic_transposition",
    "registral_octave_shift",
    "modal_inflection",
    "inversion",
    "rhythmic_augmentation",
    "rhythmic_diminution",
    "metric_displacement",
    "voice_exchange_inner_voice",
    "fragmentation",
    "contour_variant",
]

FalsePositiveCategory = Literal[
    "accompaniment_figuration_collision",
    "generic_scalar_passage",
    "non_thematic_chordal_repetition",
    "cross_phrase_boundary_artifact",
]


class MotifStrictModel(BaseModel):
    """Strict immutable base model for motif lineage artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MotifSeedSpec(MotifStrictModel):
    """Curated seed specification anchored to stable CanonicalScore event_ids."""

    seed_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    family_name: str = Field(min_length=1)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    event_ids: list[str] = Field(min_length=3)
    note_ids: list[str] = Field(default_factory=list)
    analytical_description: str = Field(min_length=1)
    min_composite_similarity: float = Field(default=0.72, ge=0.5, le=1.0)


class MotifContext(MotifStrictModel):
    """Comprehensive pitch, interval, rhythm, meter, voice, staff, harmony, slur, beam, and register context."""

    written_pitches: list[str] = Field(min_length=1)
    sounding_pitches: list[str] = Field(min_length=1)
    staff_notated_pitches: list[str] = Field(min_length=1)
    midi_pitches: list[int] = Field(min_length=1)
    ottava_shifts: list[int] = Field(min_length=1)
    chromatic_intervals: list[int] = Field(default_factory=list)
    diatonic_intervals: list[int] = Field(default_factory=list)
    contour_parsons: list[int] = Field(default_factory=list)
    durations_qn: list[str] = Field(min_length=1)
    normalized_duration_ratios: list[str] = Field(min_length=1)
    ioi_qn: list[str] = Field(default_factory=list)
    time_signature: str = Field(min_length=1)
    metric_onset_in_measure_qn: str = Field(min_length=1)
    spans_barline: bool = False
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    register_min_midi: int
    register_max_midi: int
    register_span_semitones: int = Field(ge=0)
    external_dcml_harmony_context: list[str] = Field(default_factory=list)
    active_slur_ids: list[str] = Field(default_factory=list)
    phrase_slur_coverage_ratio: float = Field(ge=0.0, le=1.0)
    articulations: list[str] = Field(default_factory=list)
    beam_states: list[str] = Field(default_factory=list)
    stem_directions: list[str] = Field(default_factory=list)


class MotifOccurrence(MotifStrictModel):
    """Single motif seed or candidate occurrence anchored to stable event_ids, note_ids, and source locators."""

    occurrence_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    detection_source: DetectionSource
    review_status: ReviewStatus
    event_ids: list[str] = Field(min_length=1)
    note_ids: list[str] = Field(min_length=1)
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    measure_printed_start: str = Field(min_length=1)
    measure_printed_end: str = Field(min_length=1)
    onset_start_in_measure_qn: RationalTime
    onset_start_in_movement_qn: RationalTime
    end_in_movement_qn: RationalTime
    context: MotifContext
    analytical_note: str = ""

    @model_validator(mode="after")
    def _enforce_epistemic_review_gate(self) -> MotifOccurrence:
        if self.measure_mc_end < self.measure_mc_start:
            raise ValueError(
                f"Occurrence {self.occurrence_id!r} measure_mc_end < measure_mc_start."
            )
        if len(self.event_ids) != len(self.note_ids):
            raise ValueError(
                f"Occurrence {self.occurrence_id!r} must align 1:1 melodic note_ids ({len(self.note_ids)}) "
                f"with event_ids ({len(self.event_ids)})."
            )
        if self.detection_source == "automated_detector" and self.review_status not in (
            "candidate",
            "rejected_false_positive",
        ):
            raise ValueError(
                f"Epistemic gate violation on {self.occurrence_id!r}: automated_detector output "
                f"cannot set review_status={self.review_status!r}; must remain 'candidate' or "
                "'rejected_false_positive' until independent human review."
            )
        if self.detection_source == "manual_seed" and self.review_status != "curated_seed":
            raise ValueError(
                f"Manual seed {self.occurrence_id!r} must have review_status='curated_seed'."
            )
        return self


class TransformationEdge(MotifStrictModel):
    """Directed parent -> child developmental lineage edge with explicit evidence and candidate status."""

    edge_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    parent_occurrence_id: str = Field(pattern=ID_PATTERN)
    child_occurrence_id: str = Field(pattern=ID_PATTERN)
    transformation_types: list[TransformationType] = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    similarity_scores: dict[str, float] = Field(default_factory=dict)
    detection_source: DetectionSource = "automated_detector"
    review_status: ReviewStatus = "candidate"
    evidence_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _enforce_edge_epistemic_gate(self) -> TransformationEdge:
        if self.parent_occurrence_id == self.child_occurrence_id:
            raise ValueError(f"Self-loop forbidden on edge {self.edge_id!r}.")
        if self.detection_source == "automated_detector" and self.review_status not in (
            "candidate",
            "rejected_false_positive",
        ):
            raise ValueError(
                f"Epistemic gate violation on edge {self.edge_id!r}: automated_detector cannot "
                f"promote lineage edge to {self.review_status!r} without independent review."
            )
        return self


class MotifFalsePositiveRecord(MotifStrictModel):
    """Explicit counterexample / false-positive record preventing accompaniment or scale over-claiming."""

    record_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    parent_seed_occurrence_id: str = Field(pattern=ID_PATTERN)
    category: FalsePositiveCategory
    review_status: Literal["rejected_false_positive"] = "rejected_false_positive"
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    measure_printed_start: str = Field(min_length=1)
    measure_printed_end: str = Field(min_length=1)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    event_ids: list[str] = Field(min_length=1)
    note_ids: list[str] = Field(min_length=1)
    matched_surface_features: dict[str, Any] = Field(default_factory=dict)
    rejection_rationale: str = Field(min_length=1)


class MotifBenchmarkCase(MotifStrictModel):
    """Labeled positive recurrence or negative false-positive trap for precision/recall evaluation."""

    case_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    expected_label: Literal["positive_candidate", "false_positive_trap"]
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    anchor_start_event_id: str = Field(pattern=ID_PATTERN)
    expected_transformations: list[TransformationType] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class MotifBenchmarkSet(MotifStrictModel):
    """Curated ground-truth evaluation benchmark scoped to a specific work and edition."""

    benchmark_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str = Field(pattern=SHA256_PATTERN)
    seeds: list[MotifSeedSpec] = Field(min_length=1)
    cases: list[MotifBenchmarkCase] = Field(min_length=1)


class BenchmarkEvaluationMetrics(MotifStrictModel):
    """Precision, recall, F1, and trap-rejection metrics against a labeled benchmark."""

    benchmark_id: str = Field(pattern=ID_PATTERN)
    evaluated_candidates_count: int = Field(ge=0)
    ground_truth_positive_count: int = Field(ge=0)
    labeled_false_positive_trap_count: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    traps_correctly_rejected: int = Field(ge=0)
    traps_leaked_as_candidates: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    matched_case_ids: list[str] = Field(default_factory=list)
    missed_positive_case_ids: list[str] = Field(default_factory=list)
    leaked_trap_case_ids: list[str] = Field(default_factory=list)


class MotifLineageArtifact(MotifStrictModel):
    """Deterministic serialized motif lineage graph artifact with strict scope and provenance guards."""

    schema_name: Literal["medtner.motif_lineage"] = "medtner.motif_lineage"
    schema_version: str = Field(default=MOTIF_LINEAGE_SCHEMA_VERSION, pattern=SEMVER_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    canonical_score_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    active_repeat_volta_jump_count: int = Field(default=0, ge=0)
    applicability_scope: dict[str, Any]
    seeds: list[MotifOccurrence] = Field(min_length=1)
    candidate_occurrences: list[MotifOccurrence] = Field(default_factory=list)
    transformation_edges: list[TransformationEdge] = Field(default_factory=list)
    false_positives_and_counterexamples: list[MotifFalsePositiveRecord] = Field(
        default_factory=list
    )
    graph_topology_summary: dict[str, Any]
    benchmark_evaluation: BenchmarkEvaluationMetrics | None = None
    four_way_sample_collation: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_scope_and_referential_integrity(self) -> MotifLineageArtifact:
        if self.active_repeat_volta_jump_count != 0:
            raise ValueError(
                "MotifLineageArtifact refuses analysis on scores with active un-unfolded repeats/voltas/jumps."
            )
        if self.applicability_scope.get("generalization_to_medtner_corpus_permitted") is not False:
            raise ValueError(
                "Epistemic scope violation: MotifLineageArtifact must set "
                "generalization_to_medtner_corpus_permitted=False."
            )
        scoped_works = self.applicability_scope.get("work_ids") or []
        if scoped_works != [self.work_id]:
            raise ValueError(
                f"MotifLineageArtifact applicability_scope.work_ids must be strictly [{self.work_id!r}], "
                f"got {scoped_works!r}."
            )

        all_occ_ids = {s.occurrence_id for s in self.seeds} | {
            c.occurrence_id for c in self.candidate_occurrences
        }
        if len(all_occ_ids) != len(self.seeds) + len(self.candidate_occurrences):
            raise ValueError("Duplicate occurrence_id in MotifLineageArtifact.")

        for cand in self.candidate_occurrences:
            if cand.review_status != "candidate":
                raise ValueError(
                    f"Candidate occurrence {cand.occurrence_id!r} must have review_status='candidate', "
                    f"got {cand.review_status!r}."
                )

        for edge in self.transformation_edges:
            if edge.parent_occurrence_id not in all_occ_ids:
                raise ValueError(
                    f"Edge {edge.edge_id!r} references unknown parent {edge.parent_occurrence_id!r}."
                )
            if edge.child_occurrence_id not in all_occ_ids:
                raise ValueError(
                    f"Edge {edge.edge_id!r} references unknown child {edge.child_occurrence_id!r}."
                )
        return self
