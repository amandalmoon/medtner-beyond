"""Pydantic schemas for motif lineage v1.1.0 with separated epistemic layers and structural/expressive hooks."""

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

BenchmarkScopeClassification = Literal[
    "single_work_regression_smoke_not_held_out_generalization",
    "multi_work_held_out_benchmark",
]

DetectorBenchmarkIndependence = Literal[
    "in_sample_calibrated_regression_guard",
    "blind_held_out_independent",
]


class MotifStrictModel(BaseModel):
    """Strict immutable base model for motif lineage artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MusicologicalInterpretationNote(MotifStrictModel):
    """Analytical interpretation layer explicitly separated from raw algorithmic motif detection."""

    interpretation_status: Literal[
        "uninterpreted",
        "project_hypothesis",
        "scholarly_claim_linked",
    ] = "uninterpreted"
    summary: str = ""
    linked_claim_ids: list[str] = Field(default_factory=list)
    is_established_medtner_principle: Literal[False] = False

    @model_validator(mode="after")
    def _check_claim_links(self) -> MusicologicalInterpretationNote:
        if self.interpretation_status == "scholarly_claim_linked" and not self.linked_claim_ids:
            raise ValueError(
                "scholarly_claim_linked interpretation requires at least one linked_claim_id."
            )
        return self


class IndependentReviewRecord(MotifStrictModel):
    """Independent human/reviewer adjudication separated from automated detector outputs."""

    reviewer_id: str = Field(min_length=1)
    reviewer_role: Literal["musicologist", "composer_theorist", "independent_auditor"]
    decision: Literal["pending", "confirmed", "rejected", "needs_revision"]
    reviewed_at: str | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _forbid_automated_self_review(self) -> IndependentReviewRecord:
        if "automated" in self.reviewer_id.lower() or "detector" in self.reviewer_id.lower():
            raise ValueError(
                f"IndependentReviewRecord reviewer_id {self.reviewer_id!r} cannot be an automated detector."
            )
        return self


class MotifStructuralExpressiveLinks(MotifStrictModel):
    """Extensible hooks connecting motif occurrences to harmony, phrase, form, breath, expression, affect, and long-range arcs."""

    project_harmonic_function_ref: str | None = None
    local_tonal_region: str | None = None
    cadential_role: Literal[
        "none",
        "pre_cadential",
        "cadential_arrival",
        "post_cadential_extension",
        "deceptive_deferral",
        "unspecified",
    ] = "unspecified"
    phrase_id: str | None = None
    phrase_position: Literal[
        "anacrusis_head",
        "initiation",
        "continuation",
        "climax_apex",
        "cadential_tail",
        "codetta",
        "unspecified",
    ] = "unspecified"
    formal_section_id: str | None = None
    formal_role: Literal[
        "primary_theme",
        "secondary_theme",
        "transition",
        "developmental_episode",
        "retransition",
        "recapitulation",
        "culmination",
        "coda",
        "unspecified",
    ] = "unspecified"
    local_dynamic: str | None = None
    hairpin_trajectory: list[str] = Field(default_factory=list)
    expression_markings: list[str] = Field(default_factory=list)
    breath_context: dict[str, Any] = Field(default_factory=dict)
    affective_trajectory_ref: dict[str, Any] = Field(default_factory=dict)
    long_range_development_ref: dict[str, Any] = Field(default_factory=dict)


class MotifSeedSpec(MotifStrictModel):
    """Curated seed specification anchored to stable CanonicalScore event_ids."""

    seed_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    family_name: str = Field(min_length=1)
    movement_id: str | None = Field(default=None, pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    event_ids: list[str] = Field(min_length=3)
    note_ids: list[str] = Field(default_factory=list)
    analytical_description: str = Field(min_length=1)
    min_composite_similarity: float = Field(default=0.72, ge=0.5, le=1.0)


class MotifContext(MotifStrictModel):
    """Comprehensive pitch, interval, rhythm, meter, voice, staff, harmony, slur, beam, and register context."""

    movement_id: str = Field(default="mov_1", pattern=ID_PATTERN)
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
    """Single motif seed or candidate occurrence separating detection, interpretation, and review."""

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
    structural_expressive_links: MotifStructuralExpressiveLinks = Field(
        default_factory=MotifStructuralExpressiveLinks
    )
    musicological_interpretation: MusicologicalInterpretationNote = Field(
        default_factory=MusicologicalInterpretationNote
    )
    independent_review: IndependentReviewRecord | None = None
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
        if self.review_status == "human_reviewed_confirmed":
            if (
                self.independent_review is None
                or self.independent_review.decision != "confirmed"
            ):
                raise ValueError(
                    f"Epistemic gate violation on {self.occurrence_id!r}: human_reviewed_confirmed "
                    "requires a populated IndependentReviewRecord with decision='confirmed'."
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
    """Directed parent -> child developmental lineage edge separating algorithmic match from interpretation/review."""

    edge_id: str = Field(pattern=ID_PATTERN)
    motif_family_id: str = Field(pattern=ID_PATTERN)
    parent_occurrence_id: str = Field(pattern=ID_PATTERN)
    child_occurrence_id: str = Field(pattern=ID_PATTERN)
    transformation_types: list[TransformationType] = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    similarity_scores: dict[str, float] = Field(default_factory=dict)
    developmental_function_hypothesis: str = "unspecified"
    detection_source: DetectionSource = "automated_detector"
    review_status: ReviewStatus = "candidate"
    musicological_interpretation: MusicologicalInterpretationNote = Field(
        default_factory=MusicologicalInterpretationNote
    )
    independent_review: IndependentReviewRecord | None = None
    evidence_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _enforce_edge_epistemic_gate(self) -> TransformationEdge:
        if self.parent_occurrence_id == self.child_occurrence_id:
            raise ValueError(f"Self-loop forbidden on edge {self.edge_id!r}.")
        if self.review_status == "human_reviewed_confirmed" and (
            self.independent_review is None or self.independent_review.decision != "confirmed"
        ):
            raise ValueError(
                f"Epistemic gate violation on edge {self.edge_id!r}: human_reviewed_confirmed "
                "requires a confirmed IndependentReviewRecord."
            )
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
    movement_id: str = Field(default="mov_1", pattern=ID_PATTERN)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    anchor_start_event_id: str = Field(pattern=ID_PATTERN)
    expected_transformations: list[TransformationType] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class MotifBenchmarkSet(MotifStrictModel):
    """Curated evaluation benchmark disclosing scope classification, authorship, and independence."""

    benchmark_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    source_file_sha256: str = Field(pattern=SHA256_PATTERN)
    benchmark_scope_classification: BenchmarkScopeClassification = (
        "single_work_regression_smoke_not_held_out_generalization"
    )
    detector_benchmark_independence: DetectorBenchmarkIndependence = (
        "in_sample_calibrated_regression_guard"
    )
    seed_selection_methodology: str = (
        "Manual score inspection of primary and middle-section thematic entries in CanonicalScore."
    )
    ground_truth_author: str = (
        "Project engineering/analysis curation during MB-003 prototype construction (not external blind panel)."
    )
    seeds: list[MotifSeedSpec] = Field(min_length=1)
    cases: list[MotifBenchmarkCase] = Field(min_length=1)


class BenchmarkEvaluationMetrics(MotifStrictModel):
    """Precision, recall, F1, denominator definitions, and counterexample-to-trap reconciliation."""

    benchmark_id: str = Field(pattern=ID_PATTERN)
    benchmark_scope_classification: BenchmarkScopeClassification = (
        "single_work_regression_smoke_not_held_out_generalization"
    )
    detector_benchmark_independence: DetectorBenchmarkIndependence = (
        "in_sample_calibrated_regression_guard"
    )
    denominator_definitions: dict[str, str] = Field(default_factory=dict)
    counterexample_vs_trap_reconciliation: dict[str, Any] = Field(default_factory=dict)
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
    canonical_semantic_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    repeat_verification_status: Literal[
        "verified_repeat_free",
        "contains_repeat",
        "unknown",
        "unfolded_verified",
    ] = "unknown"
    active_repeat_volta_jump_count: int | None = Field(default=None, ge=0)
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
        if self.repeat_verification_status == "contains_repeat" or (
            self.active_repeat_volta_jump_count is not None
            and self.active_repeat_volta_jump_count != 0
        ):
            raise ValueError(
                "MotifLineageArtifact refuses analysis on scores with active un-unfolded repeats/voltas/jumps."
            )
        if self.repeat_verification_status == "unknown":
            if self.active_repeat_volta_jump_count is not None:
                raise ValueError(
                    "MotifLineageArtifact with repeat_verification_status='unknown' must set "
                    "active_repeat_volta_jump_count=None (never 0)."
                )
            if self.applicability_scope.get("long_range_performance_order_inferred") is True:
                raise ValueError(
                    "MotifLineageArtifact with repeat_verification_status='unknown' cannot claim "
                    "long_range_performance_order_inferred=True."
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
