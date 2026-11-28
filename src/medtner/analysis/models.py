"""Expressive multi-layer analysis graph, memory, choice-study, and capability-honesty schemas (MB-035A/B)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtner import WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION, __version__
from medtner.score.models import ID_PATTERN, SEMVER_PATTERN, SHA256_PATTERN, RationalTime

GateLevel = Literal[
    "MB-035A_schema_and_memory_only",
    "MB-035B_bounded_real_slice",
    "MB-035C_full_integrated",
]

CapabilityStatus = Literal[
    "implemented_deterministic",
    "observable_proxy_only",
    "unimplemented_deferred",
    "not_applicable_for_work",
]

ProvenanceSource = Literal[
    "automated_deterministic",
    "project_curated_reference",
    "external_corpus_annotation",
    "independent_human_review",
]

AnalysisStatus = Literal[
    "analyzed",
    "observed",
    "hypothesis",
    "structural_support_non_thematic",
    "connective_or_ornamental",
    "breath_or_silence",
    "not_applicable",
    "interpretation_deferred",
    "insufficient_sources",
    "unsupported_engine",
]

EpistemicTier = Literal[
    "observed_fact",
    "musicological_interpretation",
    "composer_intent_hypothesis",
    "engineering_principle",
]

AnalyticalFramework = Literal[
    "observable_symbolic_inventory",
    "medtner_center_encirclement",
    "functional_tonal",
    "linear_contrapuntal",
    "motivic_developing_variation",
    "textural_and_registral_agency",
    "sonata_or_ternary_teleological",
    "chromatic_transformational",
    "performance_breath_proxy",
]

RelationDirection = Literal[
    "bottom_up_aggregation",
    "top_down_reinterpretation",
    "long_range_horizontal",
    "overlapping_phrase_elision",
    "simultaneous_vertical_combination",
    "temporal_co_occurrence",
    "cross_movement",
    "cross_work",
]

DerivationStatus = Literal[
    "observed_exact_recurrence_candidate",
    "plausible_derivation_hypothesis",
    "shared_accompaniment_or_genre_idiom",
    "coincidental_surface_match",
    "unassessed",
    "verified_derivation",
]

CompositionalImportance = Literal[
    "candidate_recurring_melodic_material",
    "candidate_subcell_or_fragment",
    "primary_thematic_nucleus",
    "contrasting_episode_nucleus",
    "developmental_bridge_subcell",
    "structural_accompaniment_motor",
    "hand_or_role_inverted_counterpart",
    "cadential_or_harmonic_pillar",
    "connective_or_ornamental",
    "minor_or_none",
]

PassStatus = Literal[
    "not_run",
    "not_applicable_or_empty",
    "completed_bounded",
    "reference_attached_not_auto_generated",
    "review_pending_stale",
    "completed_full",
    "deferred_unimplemented_engine",
    "stale_needs_rerun",
]

ObservableVoiceRole = Literal[
    "recurring_thematic_melody_candidate",
    "melodic_motif_in_lower_staff",
    "inner_voice_thematic_transfer",
    "detached_subcell_bridge",
    "transferred_accompaniment_in_upper_staff",
    "rolling_accompaniment_motor",
    "chordal_or_syncopated_accompaniment",
    "polyphonic_or_harmonic_support",
    "sustained_or_pedal_bass_support",
    "ottava_figural_or_scale_passage",
    "anacrusis_or_breath_silence",
    # Legacy aliases preserved for schema migration compatibility
    "primary_thematic_melody",
    "episode_thematic_melody",
    "retransitional_subcell_bridge",
    "hand_inverted_melody_in_lh",
    "hand_inverted_accompaniment_in_rh",
    "rolling_triplet_accompaniment_motor",
    "syncopated_bell_accompaniment",
    "inner_voice_polyphonic_or_harmonic_support",
    "cadential_or_pedal_bass_pillar",
    "scale_or_arpeggio_dissolution",
]

EntityResponsibilityKind = Literal[
    "coordinate_fact",
    "computed_observation",
    "interpretation",
    "creative_choice",
]

ReviewerType = Literal[
    "automated_verifier",
    "project_curator",
    "independent_human_reviewer",
]

ReanalysisStatus = Literal[
    "current",
    "stale",
    "pending_reanalysis",
]


def _validate_stale_reanalysis_invariant(
    *,
    entity_label: str,
    review_stale: bool,
    reanalysis_status: ReanalysisStatus,
) -> None:
    """Enforce the 6-state review_stale / reanalysis_status truth table (R-01)."""
    if not review_stale and reanalysis_status != "current":
        raise ValueError(
            f"State invariant violation on {entity_label}: review_stale=False forbids "
            f"reanalysis_status={reanalysis_status!r} (must be 'current')."
        )
    if review_stale and reanalysis_status == "current":
        raise ValueError(
            f"State invariant violation on {entity_label}: review_stale=True forbids "
            "reanalysis_status='current' (must be 'stale' or 'pending_reanalysis')."
        )


class AnalysisStrictModel(BaseModel):
    """Strict immutable base model for multi-layer work analysis structures."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def compute_payload_digest(payload: dict[str, Any]) -> str:
    """Compute canonical UTF-8 JSON SHA-256 digest for dependency change detection."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ScoreCoordinateSpan(AnalysisStrictModel):
    """Source-traceable coordinate span supporting non-contiguous events, multi-movement, and cross-work nodes."""

    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    movement_id: str = Field(pattern=ID_PATTERN)
    part_id: str | None = Field(default=None, pattern=ID_PATTERN)
    staff_number: int | None = Field(default=None, ge=1)
    voice_id: str | None = None
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    measure_printed_start: str = Field(min_length=1)
    measure_printed_end: str = Field(min_length=1)
    onset_start_in_movement_qn: RationalTime | None = None
    end_in_movement_qn: RationalTime | None = None
    event_ids: list[str] = Field(default_factory=list)
    note_ids: list[str] = Field(default_factory=list)
    is_discontiguous_event_set: bool = False
    discontiguous_measure_mcs: list[int] = Field(default_factory=list)
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _validate_span_order(self) -> ScoreCoordinateSpan:
        if self.measure_mc_end < self.measure_mc_start:
            raise ValueError(
                f"ScoreCoordinateSpan measure_mc_end ({self.measure_mc_end}) < "
                f"measure_mc_start ({self.measure_mc_start})."
            )
        if (
            self.onset_start_in_movement_qn is not None
            and self.end_in_movement_qn is not None
            and self.end_in_movement_qn.as_fraction()
            < self.onset_start_in_movement_qn.as_fraction()
        ):
            raise ValueError("ScoreCoordinateSpan end_in_movement_qn precedes onset_start_in_movement_qn.")
        for d_mc in self.discontiguous_measure_mcs:
            if not (self.measure_mc_start <= d_mc <= self.measure_mc_end):
                raise ValueError(
                    f"discontiguous_measure_mcs entry {d_mc} lies outside [{self.measure_mc_start}, {self.measure_mc_end}]."
                )
        return self


class AnalyticalWorkUnit(AnalysisStrictModel):
    """Granular sub-opus analysis unit separating opus collections from individual pieces, songs, movements, and witnesses."""

    unit_id: str = Field(pattern=ID_PATTERN)
    parent_work_id: str = Field(pattern=ID_PATTERN)
    unit_kind: Literal[
        "standalone_single_movement_work",
        "cycle_member_piece",
        "multi_movement_member",
        "art_song_or_vocalise",
        "concerto_or_orchestral_sample_slice",
        "edition_or_arrangement_witness",
        "synthetic_test_unit",
    ]
    title: str = Field(min_length=1)
    movement_ids: list[str] = Field(min_length=1)
    primary_edition_id: str = Field(pattern=ID_PATTERN)
    primary_score_version_id: str = Field(default="unspecified", min_length=1)
    compared_edition_ids: list[str] = Field(default_factory=list)
    source_accessibility: Literal[
        "available", "partial", "restricted_archive", "lost", "unknown", "synthetic"
    ]
    sample_research_role: str = ""


class DomainCapabilityRecord(AnalysisStrictModel):
    """Honest disclosure of what is genuinely implemented vs observable-proxy vs deferred per analytical domain."""

    domain: str = Field(min_length=1)
    status: CapabilityStatus
    implemented_features: list[str] = Field(default_factory=list)
    unsupported_or_deferred_features: list[str] = Field(default_factory=list)
    target_ticket: str | None = None


class InterpretiveReading(AnalysisStrictModel):
    """Single analytical reading carrying explicit epistemic tier and pluralistic theoretical framework."""

    reading_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "automated_deterministic"
    epistemic_tier: EpistemicTier
    analytical_framework: AnalyticalFramework
    certainty: Literal["established", "probable", "plausible", "speculative"]
    summary: str = Field(min_length=1)
    supporting_evidence_refs: list[str] = Field(default_factory=list)
    claims_private_composer_intent: Literal[False] = False

    @model_validator(mode="after")
    def _guard_intent_certainty(self) -> InterpretiveReading:
        if self.epistemic_tier == "composer_intent_hypothesis" and self.certainty in (
            "established",
            "probable",
        ):
            raise ValueError(
                f"InterpretiveReading {self.reading_id!r} is a composer_intent_hypothesis "
                f"and cannot claim certainty={self.certainty!r}."
            )
        return self


class RetrospectiveRevisionEntry(AnalysisStrictModel):
    """Pass 6 append-only record showing how a later passage/movement revised an earlier node's interpretation."""

    revision_id: str = Field(pattern=ID_PATTERN)
    triggered_by_node_id: str = Field(pattern=ID_PATTERN)
    pass_number: int = Field(ge=1, le=8)
    provenance_source: ProvenanceSource = "automated_deterministic"
    previous_role_summary: str = Field(min_length=1)
    revised_role_summary: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class IntegratedParameterState(AnalysisStrictModel):
    """Decoupled musical variable state paired with holistic multi-variable interaction assessment."""

    register_band: Literal["low", "middle", "high", "extreme_8va", "wide_multi_register"]
    register_min_midi: int | None = None
    register_max_midi: int | None = None
    dynamic_marking: str | None = None
    hairpin_direction: Literal["none", "crescendo", "diminuendo", "mixed"] = "none"
    external_harmonic_tension_proxy: str = "uncomputed_pending_mb040"
    rhythmic_surface_density_events_per_qn: float = Field(default=0.0, ge=0.0)
    active_voice_count: int = Field(default=1, ge=0)
    character_indication: str | None = None
    interaction_mode: Literal[
        "neutral_equilibrium",
        "reinforcing_outward_intensification",
        "counter_coupled_inward_poetic_apex",
        "preparatory_withholding_or_attenuation",
        "role_inverted_dialogue",
        "potential_monotony_or_saturation_risk",
    ] = "neutral_equilibrium"
    interaction_rationale: str = ""


class AnalyticalNode(AnalysisStrictModel):
    """Expressive multi-layer graph node supporting multi-parent, overlapping, discontiguous, multi-movement, and multi-work spans."""

    node_id: str = Field(pattern=ID_PATTERN)
    layer: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    domain: str = Field(min_length=1)
    label: str = Field(min_length=1)
    provenance_source: ProvenanceSource = "automated_deterministic"
    responsibility_kind: EntityResponsibilityKind = "computed_observation"
    analysis_status: AnalysisStatus
    capability_basis: CapabilityStatus = "implemented_deterministic"
    coordinate_spans: list[ScoreCoordinateSpan] = Field(min_length=1)
    parent_node_ids: list[str] = Field(default_factory=list)
    depends_on_node_ids: list[str] = Field(default_factory=list)
    depends_on_edge_ids: list[str] = Field(default_factory=list)
    observed_facts: dict[str, Any] = Field(default_factory=dict)
    parameter_state: IntegratedParameterState | None = None
    interpretive_readings: list[InterpretiveReading] = Field(default_factory=list)
    retrospective_revisions: list[RetrospectiveRevisionEntry] = Field(default_factory=list)
    content_digest_sha256: str = Field(default="", pattern=r"^([a-f0-9]{64})?$")
    review_stale: bool = False
    reanalysis_status: ReanalysisStatus = "current"
    last_reviewed_upstream_digests: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_node_state_invariants(self) -> AnalyticalNode:
        _validate_stale_reanalysis_invariant(
            entity_label=f"AnalyticalNode {self.node_id!r}",
            review_stale=self.review_stale,
            reanalysis_status=self.reanalysis_status,
        )
        return self

    @property
    def covered_work_ids(self) -> list[str]:
        return list(dict.fromkeys(sp.work_id for sp in self.coordinate_spans))

    @property
    def covered_movement_ids(self) -> list[str]:
        return list(dict.fromkeys(sp.movement_id for sp in self.coordinate_spans))

    def compute_content_digest(self) -> str:
        """Compute deterministic content digest strictly excluding management/review state fields (R-01)."""
        payload = self.model_dump(
            mode="json",
            exclude={
                "content_digest_sha256",
                "review_stale",
                "reanalysis_status",
                "last_reviewed_upstream_digests",
            },
        )
        return compute_payload_digest(payload)

    def with_computed_digest(self) -> AnalyticalNode:
        return self.model_copy(update={"content_digest_sha256": self.compute_content_digest()})


class LayerRelationEdge(AnalysisStrictModel):
    """Directed edge in MultiLayerAnalysisGraph separating statistical similarity, derivation, and compositional importance."""

    edge_id: str = Field(pattern=ID_PATTERN)
    source_node_id: str = Field(pattern=ID_PATTERN)
    target_node_id: str = Field(pattern=ID_PATTERN)
    direction: RelationDirection
    relation_type: str = Field(min_length=1)
    provenance_source: ProvenanceSource = "automated_deterministic"
    statistical_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    context_null_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    derivation_status: DerivationStatus = "unassessed"
    compositional_importance: CompositionalImportance = "minor_or_none"
    review_evidence_id: str | None = None
    coordinate_evidence: list[ScoreCoordinateSpan] = Field(default_factory=list)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_edge_invariants(self) -> LayerRelationEdge:
        if self.source_node_id == self.target_node_id:
            raise ValueError(f"Self-loop forbidden on LayerRelationEdge {self.edge_id!r}.")
        if (
            self.provenance_source == "automated_deterministic"
            and self.derivation_status == "verified_derivation"
            and self.review_evidence_id is None
        ):
            raise ValueError(
                f"Epistemic gate violation on LayerRelationEdge {self.edge_id!r}: "
                "automated_deterministic edge cannot claim verified_derivation without review_evidence_id."
            )
        return self


class EditionCorrespondenceEdge(AnalysisStrictModel):
    """Cross-edition or two-piano-vs-orchestral correspondence relation (supporting early Op. 60 & critical-edition collation)."""

    correspondence_id: str = Field(pattern=ID_PATTERN)
    source_span: ScoreCoordinateSpan
    target_span: ScoreCoordinateSpan
    correspondence_kind: Literal[
        "exact_editorial_alignment",
        "editorial_variant_or_errata",
        "two_piano_to_orchestral_score_mapping",
        "authorial_revision_or_transcription",
        "pending_physical_score_collation",
    ]
    verification_status: Literal["verified_symbolic", "registered_pending_collation"]
    notes: str = Field(min_length=1)


class DependencyInvalidationRecord(AnalysisStrictModel):
    """Audit record emitted when mutating an upstream node/edge marks downstream dependent analyses stale."""

    invalidation_id: str = Field(pattern=ID_PATTERN)
    changed_entity_ids: list[str] = Field(min_length=1)
    previous_digests: dict[str, str] = Field(default_factory=dict)
    new_digests: dict[str, str] = Field(default_factory=dict)
    impacted_node_ids: list[str] = Field(default_factory=list)
    impacted_deep_event_ids: list[str] = Field(default_factory=list)
    impacted_choice_study_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class StaleReviewResolutionRecord(AnalysisStrictModel):
    """Explicit, hash-bound re-evaluation record required to clear review_stale on an impacted entity (FIX-05, R-01)."""

    resolution_id: str = Field(pattern=ID_PATTERN)
    invalidation_id: str = Field(pattern=ID_PATTERN)
    target_entity_kind: Literal["node", "deep_event", "choice_study"]
    target_entity_id: str = Field(pattern=ID_PATTERN)
    target_responsibility_kind: EntityResponsibilityKind
    target_pre_review_digest_sha256: str = Field(pattern=SHA256_PATTERN)
    target_post_review_digest_sha256: str = Field(pattern=SHA256_PATTERN)
    reviewed_upstream_digests: dict[str, str] = Field(min_length=1)
    resolution_method: Literal[
        "coordinate_revalidation",
        "deterministic_reexecution",
        "curator_reassessment",
        "independent_human_review",
    ]
    reviewer_type: ReviewerType
    reviewer_id: str = Field(min_length=1)
    reexecution_function_ref: str | None = None
    reexecution_engine_version: str | None = None
    reexecution_input_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reexecution_score_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reexecution_config_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reexecution_output_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    reexecution_output_payload: dict[str, Any] | None = None
    coordinate_revalidation_verified_spans: int | None = Field(default=None, ge=1)
    review_evidence_ref: str | None = None
    interpretation_unchanged_rationale: str | None = None
    outcome_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_resolution_evidence_and_responsibility(self) -> StaleReviewResolutionRecord:
        if self.resolution_method == "coordinate_revalidation":
            if self.target_responsibility_kind != "coordinate_fact":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: coordinate_revalidation is permitted ONLY for "
                    f"target_responsibility_kind='coordinate_fact', got {self.target_responsibility_kind!r}."
                )
            if self.reviewer_type != "automated_verifier":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: coordinate_revalidation requires reviewer_type='automated_verifier'."
                )
            if not self.coordinate_revalidation_verified_spans or not self.reexecution_score_digest_sha256:
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: coordinate_revalidation requires verified span count "
                    "and reexecution_score_digest_sha256 against CanonicalScore."
                )

        elif self.resolution_method == "deterministic_reexecution":
            if self.target_responsibility_kind != "computed_observation":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: deterministic_reexecution is permitted ONLY for "
                    f"target_responsibility_kind='computed_observation', got {self.target_responsibility_kind!r}."
                )
            if self.reviewer_type != "automated_verifier":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: deterministic_reexecution requires reviewer_type='automated_verifier'."
                )
            missing = [
                fld
                for fld in (
                    "reexecution_function_ref",
                    "reexecution_engine_version",
                    "reexecution_input_digest_sha256",
                    "reexecution_score_digest_sha256",
                    "reexecution_config_digest_sha256",
                    "reexecution_output_digest_sha256",
                )
                if not getattr(self, fld)
            ]
            if missing or self.reexecution_output_payload is None:
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: deterministic_reexecution requires real execution "
                    f"evidence fields {missing} and non-null reexecution_output_payload."
                )
            recomputed = compute_payload_digest(self.reexecution_output_payload)
            if recomputed != self.reexecution_output_digest_sha256:
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: reexecution_output_digest_sha256 "
                    f"({self.reexecution_output_digest_sha256}) != recomputed payload digest ({recomputed})."
                )

        elif self.resolution_method == "curator_reassessment":
            if self.reviewer_type != "project_curator":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: curator_reassessment requires reviewer_type='project_curator'."
                )
            if not self.review_evidence_ref or not self.review_evidence_ref.strip():
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: curator_reassessment requires non-empty review_evidence_ref."
                )

        elif self.resolution_method == "independent_human_review":
            if self.reviewer_type != "independent_human_reviewer":
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: independent_human_review requires "
                    "reviewer_type='independent_human_reviewer'."
                )
            if not self.review_evidence_ref or not self.review_evidence_ref.strip():
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: independent_human_review requires non-empty review_evidence_ref."
                )
            lower_id = self.reviewer_id.lower()
            forbidden_ai_tokens = ("llm", "agent", "auto", "bot", "gpt", "gemini", "claude")
            if any(tok in lower_id for tok in forbidden_ai_tokens):
                raise ValueError(
                    f"Resolution {self.resolution_id!r}: reviewer_id {self.reviewer_id!r} cannot be recorded "
                    "as independent_human_review (automated/LLM self-review is not independent human review)."
                )

        if (
            self.target_responsibility_kind in ("interpretation", "creative_choice")
            and self.target_pre_review_digest_sha256 == self.target_post_review_digest_sha256
            and not (self.interpretation_unchanged_rationale and self.interpretation_unchanged_rationale.strip())
        ):
            raise ValueError(
                f"Resolution {self.resolution_id!r}: unchanged digest on {self.target_responsibility_kind!r} "
                "requires explicit interpretation_unchanged_rationale (matching digest alone does not prove review)."
            )
        return self


class MultiLayerAnalysisGraph(AnalysisStrictModel):
    """General directed relational multigraph across Layers 1..10 (not restricted to a tree)."""

    nodes: list[AnalyticalNode] = Field(default_factory=list)
    edges: list[LayerRelationEdge] = Field(default_factory=list)
    edition_correspondences: list[EditionCorrespondenceEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph_references(self) -> MultiLayerAnalysisGraph:
        node_ids: set[str] = set()
        for n in self.nodes:
            if n.node_id in node_ids:
                raise ValueError(f"Duplicate AnalyticalNode ID {n.node_id!r}.")
            node_ids.add(n.node_id)
        edge_ids: set[str] = set()
        for e in self.edges:
            if e.edge_id in edge_ids:
                raise ValueError(f"Duplicate LayerRelationEdge ID {e.edge_id!r}.")
            edge_ids.add(e.edge_id)
            if e.source_node_id not in node_ids:
                raise ValueError(
                    f"Edge {e.edge_id!r} references unknown source_node_id {e.source_node_id!r}."
                )
            if e.target_node_id not in node_ids:
                raise ValueError(
                    f"Edge {e.edge_id!r} references unknown target_node_id {e.target_node_id!r}."
                )
        for n in self.nodes:
            for pid in n.parent_node_ids:
                if pid not in node_ids:
                    raise ValueError(
                        f"Node {n.node_id!r} references unknown parent_node_id {pid!r}."
                    )
            for did in n.depends_on_node_ids:
                if did not in node_ids:
                    raise ValueError(
                        f"Node {n.node_id!r} depends on unknown node_id {did!r}."
                    )
            for eid in n.depends_on_edge_ids:
                if eid not in edge_ids:
                    raise ValueError(
                        f"Node {n.node_id!r} depends on unknown edge_id {eid!r}."
                    )
        return self

    def find_impacted_dependents(self, changed_ids: set[str]) -> list[str]:
        """Compute deterministic cycle-safe transitive closure of all nodes depending on changed node/edge IDs."""
        reverse_deps: dict[str, set[str]] = {}
        for n in self.nodes:
            for up_n in n.depends_on_node_ids:
                reverse_deps.setdefault(up_n, set()).add(n.node_id)
            for up_p in n.parent_node_ids:
                reverse_deps.setdefault(up_p, set()).add(n.node_id)
            for up_e in n.depends_on_edge_ids:
                reverse_deps.setdefault(up_e, set()).add(n.node_id)
        for e in self.edges:
            reverse_deps.setdefault(e.source_node_id, set()).add(e.target_node_id)

        impacted: set[str] = set()
        visited: set[str] = set(changed_ids)
        frontier = list(sorted(changed_ids))
        while frontier:
            curr = frontier.pop(0)
            for nxt in sorted(reverse_deps.get(curr, ())):
                if nxt not in visited:
                    visited.add(nxt)
                    impacted.add(nxt)
                    frontier.append(nxt)
        return sorted(impacted)


class MeasureVoiceSurveyRecord(AnalysisStrictModel):
    """Exhaustive Pass 2 per-measure, per-voice survey entry accounting bijectively for 100% of score events and noteheads."""

    movement_id: str = Field(pattern=ID_PATTERN)
    measure_mc: int = Field(ge=1)
    measure_printed: str = Field(min_length=1)
    time_signature: str = Field(min_length=1)
    actual_duration_qn: str = Field(min_length=1)
    part_id: str = Field(pattern=ID_PATTERN)
    staff_number: int = Field(ge=1)
    voice_id: str = Field(min_length=1)
    pitched_event_count: int = Field(ge=0)
    grace_event_count: int = Field(ge=0)
    rest_event_count: int = Field(ge=0)
    notehead_count: int = Field(ge=0)
    observable_role: ObservableVoiceRole
    forced_motivic_label_applied: Literal[False] = False
    register_min_midi: int | None = None
    register_max_midi: int | None = None
    dynamic_and_text_markings: list[str] = Field(default_factory=list)
    external_dcml_harmony_labels: list[str] = Field(default_factory=list)
    event_ids: list[str] = Field(default_factory=list)
    note_ids: list[str] = Field(default_factory=list)


class EventDeepAnalysisRecord(AnalysisStrictModel):
    """10-question deep musical event analysis strictly separating fact, interpretation, intent hypothesis, and principle."""

    record_id: str = Field(pattern=ID_PATTERN)
    title: str = Field(min_length=1)
    provenance_source: ProvenanceSource = "project_curated_reference"
    responsibility_kind: EntityResponsibilityKind = "interpretation"
    coordinate_spans: list[ScoreCoordinateSpan] = Field(min_length=1)
    depends_on_node_ids: list[str] = Field(default_factory=list)
    q1_what_happens_in_score_fact: str = Field(min_length=1)
    q2_antecedent_material_links_fact: list[str] = Field(default_factory=list)
    q3_preserved_elements_fact: list[str] = Field(default_factory=list)
    q3_transformed_elements_fact: list[str] = Field(default_factory=list)
    q4_musical_function_interpretation: str = Field(min_length=1)
    q5_why_effective_at_position_interpretation: str = Field(min_length=1)
    q6_cross_domain_interaction_interpretation: str = Field(min_length=1)
    q7_neighboring_phrase_impact_interpretation: str = Field(min_length=1)
    q8_whole_work_arc_connection_interpretation: str = Field(min_length=1)
    q9_alternative_readings_or_choices: list[InterpretiveReading] = Field(default_factory=list)
    composer_intent_hypothesis: str = "not_asserted_no_direct_author_statement_for_measure"
    composer_intent_certainty: Literal["unasserted", "speculative", "corroborated_by_eimc_note"] = (
        "unasserted"
    )
    q10_transferable_principle_candidate: str = Field(min_length=1)
    unimplemented_domains_disclosed: list[str] = Field(default_factory=list)
    review_stale: bool = False
    reanalysis_status: ReanalysisStatus = "current"
    last_reviewed_upstream_digests: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_deep_state_invariants(self) -> EventDeepAnalysisRecord:
        _validate_stale_reanalysis_invariant(
            entity_label=f"EventDeepAnalysisRecord {self.record_id!r}",
            review_stale=self.review_stale,
            reanalysis_status=self.reanalysis_status,
        )
        return self

    def compute_content_digest(self) -> str:
        """Compute deterministic content digest strictly excluding management/review state fields (R-01)."""
        payload = self.model_dump(
            mode="json",
            exclude={"review_stale", "reanalysis_status", "last_reviewed_upstream_digests"},
        )
        return compute_payload_digest(payload)


class CounterfactualAlternative(AnalysisStrictModel):
    """Generated or analytical alternative choice for reverse-engineering observable musical effects (§4)."""

    alternative_id: str = Field(pattern=ID_PATTERN)
    manipulated_dimension: Literal[
        "harmony",
        "melody_or_motif_mutation",
        "rhythm_or_meter",
        "register_or_dynamic_coupling",
        "voice_or_hand_allocation",
        "phrase_breath_or_overlap",
    ]
    description_of_alternative: str = Field(min_length=1)
    predicted_observable_musical_effect: str = Field(min_length=1)
    why_actual_score_choice_differs: str = Field(min_length=1)


class CompositionalChoiceStudy(AnalysisStrictModel):
    """Reverse-analysis of a specific compositional choice via observable effects and counterfactual alternatives."""

    study_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "project_curated_reference"
    responsibility_kind: EntityResponsibilityKind = "creative_choice"
    coordinate_spans: list[ScoreCoordinateSpan] = Field(min_length=1)
    depends_on_node_ids: list[str] = Field(default_factory=list)
    contextual_musical_problem: str = Field(min_length=1)
    actual_score_choice_fact: str = Field(min_length=1)
    pluralistic_perspectives: list[InterpretiveReading] = Field(min_length=1)
    counterfactual_alternatives: list[CounterfactualAlternative] = Field(min_length=1)
    claims_private_composer_intent: Literal[False] = False
    review_stale: bool = False
    reanalysis_status: ReanalysisStatus = "current"
    last_reviewed_upstream_digests: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_study_state_invariants(self) -> CompositionalChoiceStudy:
        _validate_stale_reanalysis_invariant(
            entity_label=f"CompositionalChoiceStudy {self.study_id!r}",
            review_stale=self.review_stale,
            reanalysis_status=self.reanalysis_status,
        )
        return self

    def compute_content_digest(self) -> str:
        """Compute deterministic content digest strictly excluding management/review state fields (R-01)."""
        payload = self.model_dump(
            mode="json",
            exclude={"review_stale", "reanalysis_status", "last_reviewed_upstream_digests"},
        )
        return compute_payload_digest(payload)


class CreativeExplorationHypothesis(AnalysisStrictModel):
    """Experimental compositional hypothesis strictly isolated from historical Medtner claim promotion (§5)."""

    hypothesis_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "project_curated_reference"
    inspired_by_work_ids: list[str] = Field(default_factory=list)
    exploration_mode: Literal[
        "historical_principle_transfer",
        "creative_extrapolation_low_historical_precedent",
        "experimental_multi_variable_combination",
    ]
    historical_claim_promotion_permitted: Literal[False] = False
    statement: str = Field(min_length=1)
    target_creative_context: str = Field(min_length=1)
    controllable_parameters: list[str] = Field(default_factory=list)
    avoid_hazards: list[str] = Field(default_factory=list)
    target_experiment_ids: list[str] = Field(default_factory=list)


class CompetingInterpretationSet(AnalysisStrictModel):
    """Preserves two or more valid competing musicological readings without forced unification."""

    conflict_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "project_curated_reference"
    coordinate_spans: list[ScoreCoordinateSpan] = Field(min_length=1)
    question: str = Field(min_length=1)
    readings: list[InterpretiveReading] = Field(min_length=2)
    resolution_policy: str = "preserve_plural_readings_until_further_edition_or_engine_evidence"


class OpenQuestionRecord(AnalysisStrictModel):
    """Explicit unresolved analytical or editorial question retained in WorkMemoryStore."""

    question_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "project_curated_reference"
    coordinate_spans: list[ScoreCoordinateSpan] = Field(default_factory=list)
    question: str = Field(min_length=1)
    blocking_reason: Literal[
        "awaiting_mb040_harmony_engine",
        "awaiting_mb050_counterpoint_idiom_engine",
        "awaiting_mb070_form_engine",
        "awaiting_mb080_expression_engine",
        "awaiting_mb090_recording_alignment",
        "awaiting_print_edition_collation",
        "genuine_analytical_ambiguity",
    ]


class NullModelEvaluationSummary(AnalysisStrictModel):
    """Symmetric, reproducible Monte Carlo null-model evaluation with post-selection bias accounting (STAT-01..06, R-04b)."""

    match_mode: Literal["exact_diatonic_and_rhythm", "tolerant_seed_similarity"]
    statistical_test_scope: Literal[
        "exploratory_post_selection_adjusted",
        "pre_specified_seed_test",
        "insufficient_stream_length",
    ]
    discovery_mode: Literal["seedless", "curated", "reconciliation"] = "seedless"
    evaluation_split: Literal["in_sample", "development", "held_out"] = "development"
    reference_conditioning: Literal["unconditioned", "conditioned_on_curated_reference"] = (
        "unconditioned"
    )
    max_stat_adjustment_scope: Literal[
        "within_length_exploratory", "cross_length_exploratory", "none"
    ] = "within_length_exploratory"
    trials: int = Field(ge=1)
    rng_seed_hex: str = Field(min_length=8)
    observed_non_overlapping_count: int = Field(ge=0)
    candidate_pool_size: int = Field(default=1, ge=1)
    min_resolvable_p_value: float = Field(gt=0.0, le=1.0)
    iid_expected: float = Field(ge=0.0)
    iid_std: float = Field(ge=0.0)
    iid_p95: float = Field(ge=0.0)
    iid_exceed_count: int = Field(ge=0)
    context_markov_expected: float = Field(ge=0.0)
    context_markov_std: float = Field(ge=0.0)
    context_markov_p95: float = Field(ge=0.0)
    context_markov_exceed_count: int = Field(ge=0)
    unadjusted_p_value: float = Field(gt=0.0, le=1.0)
    familywise_max_stat_p_value: float | None = Field(default=None, gt=0.0, le=1.0)
    preserved_properties: list[str] = Field(default_factory=list)
    destroyed_properties: list[str] = Field(default_factory=list)
    observed_vs_null_aggregation_notes: list[str] = Field(default_factory=list)


class DiscoveredMotifSummary(AnalysisStrictModel):
    """Three-part motif discovery, transformation/subcell search, and symmetric null-model evaluation (MOT-01..14, STAT-01..06)."""

    family_id: str = Field(pattern=ID_PATTERN)
    provenance_source: ProvenanceSource = "automated_deterministic"
    review_evidence_id: str | None = None
    discovery_mode: Literal[
        "seedless_discovered",
        "curated_seed_retrieved",
        "seedless_and_curated_reconciled",
        # Legacy aliases
        "curated_benchmark_verified",
        "seedless_and_benchmark_converged",
    ]
    pattern_class: Literal[
        "thematic_melodic_kernel",
        "structural_accompaniment_motor",
        "detachable_bridge_subcell",
        "introductory_bell_gesture",
    ]
    representative_pitches: list[str] = Field(min_length=1)
    chromatic_intervals: list[int] = Field(default_factory=list)
    diatonic_intervals: list[int] = Field(default_factory=list)
    durations_qn: list[str] = Field(min_length=1)
    occurrence_count: int = Field(ge=1)
    fragment_occurrence_count: int = Field(default=0, ge=0)
    exact_transposition_count: int = Field(ge=0)
    exact_pitch_and_rhythm_transposition_count: int = Field(default=0, ge=0)
    context_adaptive_mutation_count: int = Field(ge=0)
    subcell_split_or_combination_count: int = Field(ge=0)
    inner_voice_or_hand_transfer_count: int = Field(ge=0)
    cross_part_transfer_count: int = Field(default=0, ge=0)
    true_role_exchange_count: int = Field(default=0, ge=0)
    co_occurrence_count: int = Field(default=0, ge=0)
    iid_permutation_null_expected: float = Field(ge=0.0)
    context_preserving_markov_null_expected: float = Field(ge=0.0)
    context_preserving_null_p_value: float = Field(gt=0.0, le=1.0)
    familywise_adjusted_null_p_value: float | None = Field(default=None, gt=0.0, le=1.0)
    statistical_distinctiveness_score: float = Field(ge=0.0, le=1.0)
    derivation_status: DerivationStatus
    compositional_importance: CompositionalImportance
    functional_summary: str = Field(min_length=1)
    earliest_occurrence_span: ScoreCoordinateSpan | None = None
    representative_span: ScoreCoordinateSpan | None = None
    full_occurrences: list[ScoreCoordinateSpan] = Field(default_factory=list)
    fragment_occurrences: list[ScoreCoordinateSpan] = Field(default_factory=list)
    anchor_spans: list[ScoreCoordinateSpan] = Field(min_length=1)
    null_evaluation: NullModelEvaluationSummary | None = None

    @model_validator(mode="after")
    def _enforce_motif_epistemic_and_count_invariants(self) -> DiscoveredMotifSummary:
        if self.full_occurrences and self.occurrence_count != len(self.full_occurrences):
            raise ValueError(
                f"Motif {self.family_id!r} occurrence_count ({self.occurrence_count}) "
                f"mismatches len(full_occurrences) ({len(self.full_occurrences)})."
            )
        if self.fragment_occurrences and self.fragment_occurrence_count != len(
            self.fragment_occurrences
        ):
            raise ValueError(
                f"Motif {self.family_id!r} fragment_occurrence_count ({self.fragment_occurrence_count}) "
                f"mismatches len(fragment_occurrences) ({len(self.fragment_occurrences)})."
            )
        if self.provenance_source == "automated_deterministic" and self.review_evidence_id is None:
            if self.derivation_status == "verified_derivation":
                raise ValueError(
                    f"Epistemic gate violation on {self.family_id!r}: automated_deterministic motif "
                    "cannot claim derivation_status='verified_derivation' without review_evidence_id."
                )
            if self.compositional_importance in (
                "primary_thematic_nucleus",
                "contrasting_episode_nucleus",
            ):
                raise ValueError(
                    f"Epistemic gate violation on {self.family_id!r}: automated_deterministic motif "
                    f"cannot auto-promote compositional_importance={self.compositional_importance!r} without review."
                )
        return self


class PassExecutionRecord(AnalysisStrictModel):
    """Execution ledger entry for Passes 1..8 computed from actual pass outputs (PASS-01)."""

    pass_number: int = Field(ge=1, le=8)
    pass_name: str = Field(min_length=1)
    status: PassStatus
    implemented_scope_summary: str = Field(min_length=1)
    deferred_scope_summary: str = ""
    produced_node_count: int = Field(default=0, ge=0)
    produced_edge_count: int = Field(default=0, ge=0)
    output_digest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class WorkCompletionMatrix(AnalysisStrictModel):
    """Orthogonal work-completion axes (8 core progression stages + 2 calibration/modality axes, §12 & FIX-09)."""

    score_acquisition_and_normalization: Literal[
        "not_acquired",
        "restricted_or_lost",
        "synthetic_fixture_in_memory",
        "normalized_single_edition_verified",
        "multi_edition_and_dual_timeline_verified",
    ] = "not_acquired"
    event_inventory_survey: Literal[
        "not_started", "partial", "all_measures_voices_events_surveyed"
    ] = "not_started"
    local_musicological_analysis: Literal[
        "not_started",
        "bounded_symbolic_and_external_proxy_only",
        "full_multi_domain_analyzed",
    ] = "not_started"
    long_range_relational_analysis: Literal[
        "not_started",
        "motif_and_textural_arcs_mapped_bounded",
        "full_multi_domain_cyclic_verified",
    ] = "not_started"
    independent_interpretive_audit: Literal[
        "not_audited",
        "deterministic_null_and_completeness_audit_only",
        "agent_adversarial_audited_not_human_verified",
        "independent_human_expert_verified",
    ] = "not_audited"
    principle_extraction_and_validation: Literal[
        "none",
        "bounded_choice_and_hypothesis_candidates_only",
        "cross_work_and_counterexample_verified",
    ] = "none"
    composition_engine_implementation: Literal[
        "not_implemented", "prototype_sandbox", "decoupled_and_joint_engine_tested"
    ] = "not_implemented"
    creative_transfer_validation: Literal[
        "untested", "controlled_ab_tested", "new_work_blind_listening_verified"
    ] = "untested"
    detector_calibration_split: Literal[
        "not_applicable", "in_sample_calibrated", "held_out_independent"
    ] = "in_sample_calibrated"
    multimodal_score_and_audio_comprehension_status: Literal[
        "not_verified",
        "symbolic_and_renderer_drift_logged_only",
        "dsp_features_computed_llm_audio_unverified",
        "verified_on_controlled_multimodal_probes",
    ] = "not_verified"


class ReferenceAnalysisAnnotation(AnalysisStrictModel):
    """Externalized project-curated reference analysis separated from generic engine code (FIX-03)."""

    schema_name: Literal["medtner.reference_analysis_annotation"] = (
        "medtner.reference_analysis_annotation"
    )
    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    reference_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    provenance_source: Literal["project_curated_reference", "independent_human_review"] = (
        "project_curated_reference"
    )
    author_note: str = Field(min_length=1)
    reference_nodes: list[AnalyticalNode] = Field(default_factory=list)
    reference_edges: list[LayerRelationEdge] = Field(default_factory=list)
    edition_correspondences: list[EditionCorrespondenceEdge] = Field(default_factory=list)
    deep_event_analyses: list[EventDeepAnalysisRecord] = Field(default_factory=list)
    compositional_choice_studies: list[CompositionalChoiceStudy] = Field(default_factory=list)
    creative_hypotheses: list[CreativeExplorationHypothesis] = Field(default_factory=list)
    competing_interpretations: list[CompetingInterpretationSet] = Field(default_factory=list)
    open_questions: list[OpenQuestionRecord] = Field(default_factory=list)
    expected_automated_landmarks: dict[str, Any] = Field(default_factory=dict)


class WorkAnalysisBundle(AnalysisStrictModel):
    """Top-level canonical analysis artifact for one work/unit under MB-035A/B/C."""

    schema_name: Literal["medtner.work_analysis_bundle"] = "medtner.work_analysis_bundle"
    schema_version: str = Field(
        default=WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION, pattern=SEMVER_PATTERN
    )
    engine_version: str = Field(default=__version__, min_length=1)
    bundle_id: str = Field(pattern=ID_PATTERN)
    gate_level: GateLevel
    work_unit: AnalyticalWorkUnit
    is_synthetic_fixture: bool = False
    source_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    canonical_score_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    canonical_semantic_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    analysis_config: dict[str, Any] = Field(default_factory=dict)
    reference_annotation_mode: Literal[
        "excluded_pure_automated",
        "compared_only_not_merged",
        "attached_with_explicit_provenance",
    ] = "excluded_pure_automated"
    reference_comparison_summary: dict[str, Any] = Field(default_factory=dict)
    generalization_to_medtner_corpus_permitted: Literal[False] = False
    capability_manifest: list[DomainCapabilityRecord] = Field(min_length=1)
    pass_ledger: list[PassExecutionRecord] = Field(min_length=1)
    completion_matrix: WorkCompletionMatrix
    measure_voice_survey: list[MeasureVoiceSurveyRecord] = Field(default_factory=list)
    motif_search_ledger: dict[str, Any] = Field(default_factory=dict)
    discovered_motifs: list[DiscoveredMotifSummary] = Field(default_factory=list)
    co_occurrences: list[dict[str, Any]] = Field(default_factory=list)
    graph: MultiLayerAnalysisGraph = Field(default_factory=MultiLayerAnalysisGraph)
    deep_event_analyses: list[EventDeepAnalysisRecord] = Field(default_factory=list)
    compositional_choice_studies: list[CompositionalChoiceStudy] = Field(default_factory=list)
    creative_hypotheses: list[CreativeExplorationHypothesis] = Field(default_factory=list)
    competing_interpretations: list[CompetingInterpretationSet] = Field(default_factory=list)
    open_questions: list[OpenQuestionRecord] = Field(default_factory=list)
    invalidation_history: list[DependencyInvalidationRecord] = Field(default_factory=list)
    stale_review_resolutions: list[StaleReviewResolutionRecord] = Field(default_factory=list)
    audit_summary: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _enforce_mb035_gate_honesty(self) -> WorkAnalysisBundle:
        # 1. Unique capability domains and complete Pass 1..8 ledger
        cap_domains = [c.domain for c in self.capability_manifest]
        if len(set(cap_domains)) != len(cap_domains):
            raise ValueError(f"Duplicate domain entries in capability_manifest: {cap_domains}")

        pass_nums = [p.pass_number for p in self.pass_ledger]
        if sorted(pass_nums) != [1, 2, 3, 4, 5, 6, 7, 8]:
            raise ValueError(
                f"pass_ledger must contain each pass 1..8 exactly once; got {pass_nums}."
            )

        # 2. Synthetic scores cannot claim verified real-edition acquisition
        if (
            self.is_synthetic_fixture
            and self.completion_matrix.score_acquisition_and_normalization
            in ("normalized_single_edition_verified", "multi_edition_and_dual_timeline_verified")
        ):
            raise ValueError(
                "Honesty gate violation: synthetic fixture bundle cannot claim verified real-edition normalization."
            )

        # 3. Pre-MB-035C honesty gates
        deferred_or_proxy_domains = {
            c.domain
            for c in self.capability_manifest
            if c.status in ("unimplemented_deferred", "observable_proxy_only")
        }
        if self.gate_level != "MB-035C_full_integrated":
            full_passes = [p.pass_number for p in self.pass_ledger if p.status == "completed_full"]
            if full_passes:
                raise ValueError(
                    f"Honesty gate violation: bundle {self.bundle_id!r} at {self.gate_level!r} "
                    f"cannot claim completed_full on passes {full_passes} before MB-035C."
                )
            if self.completion_matrix.local_musicological_analysis == "full_multi_domain_analyzed":
                raise ValueError(
                    "Honesty gate violation: cannot claim full_multi_domain_analyzed before MB-040..MB-080."
                )
        else:
            # Even at MB-035C, cannot mark all passes completed_full if core domains are still deferred!
            unimpl_domains = {
                c.domain for c in self.capability_manifest if c.status == "unimplemented_deferred"
            }
            if unimpl_domains and any(p.status == "completed_full" for p in self.pass_ledger if p.pass_number in (4, 5, 6)):
                raise ValueError(
                    f"Honesty gate violation: MB-035C bundle cannot mark Passes 4-6 completed_full while domains {sorted(unimpl_domains)} remain unimplemented_deferred."
                )

        deferred_domains = {
            c.domain for c in self.capability_manifest if c.status == "unimplemented_deferred"
        }
        for node in self.graph.nodes:
            if (
                node.domain in deferred_domains
                and node.capability_basis == "implemented_deterministic"
                and node.analysis_status == "analyzed"
            ):
                raise ValueError(
                    f"Honesty gate violation: node {node.node_id!r} claims implemented_deterministic "
                    f"analysis on deferred domain {node.domain!r}."
                )

        # Ensure Pass 5 cannot claim completed_bounded when zero deep event / choice study outputs exist
        p5 = next(p for p in self.pass_ledger if p.pass_number == 5)
        if (
            p5.status in ("completed_bounded", "completed_full")
            and not self.deep_event_analyses
            and not self.compositional_choice_studies
        ):
            raise ValueError(
                "Honesty gate violation: Pass 5 cannot claim completed status with zero deep_event_analyses and zero compositional_choice_studies."
            )
        if (
            self.reference_annotation_mode == "excluded_pure_automated"
            and any(
                d.provenance_source == "project_curated_reference"
                for d in self.deep_event_analyses
            )
        ):
            raise ValueError(
                "Provenance violation: curated reference deep_event_analyses present while reference_annotation_mode='excluded_pure_automated'."
            )
        _ = deferred_or_proxy_domains
        return self
