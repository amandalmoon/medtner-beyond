"""Authoritative knowledge-base schemas with orthogonal evidence and coverage models."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtner import KNOWLEDGE_LEDGER_SCHEMA_VERSION
from medtner.exceptions import (
    EvidenceVerificationError,
    SchemaValidationError,
    UnverifiedClaimPromotionError,
)

ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"
SHA256_PATTERN = r"^[a-f0-9]{64}$"

WorkEntityType = Literal[
    "published_original_composition",
    "unpublished_complete_composition",
    "fragment",
    "unfinished_work",
    "lost_work",
    "projected_work",
    "arrangement_by_medtner",
    "transcription_by_medtner",
    "revision_or_alternate_version",
    "posthumous_edition_work",
    "authoritative_manuscript_witness",
]

SourceType = Literal[
    "author_published_writing",
    "author_correspondence",
    "autograph_manuscript",
    "published_score",
    "composer_recording",
    "historical_recording",
    "posthumous_memoir_or_notes",
    "scholarly_publication_or_thesis",
    "annotated_corpus_release",
    "catalogue_or_archive_register",
]

SourceReliability = Literal["high", "medium", "low", "unassessed"]

EditionType = Literal[
    "autograph",
    "first_edition",
    "collected_edition_1959_63",
    "critical_or_modern_edition",
    "digital_scan",
    "dcml_corpus_encoding",
]

EvidenceType = Literal[
    "author_statement",
    "score_observation",
    "performance_observation",
    "scholarly_analysis",
    "project_hypothesis",
    "engineering_construct",
]

ClaimCertainty = Literal[
    "established",
    "probable",
    "plausible",
    "speculative",
    "refuted",
]

EvidenceRole = Literal[
    "supporting",
    "counterexample",
    "qualifying_scope",
]

SourceAccessibility = Literal[
    "available",
    "partial",
    "restricted_archive",
    "lost",
    "unknown",
    "not_applicable",
]

LiteratureVerification = Literal[
    "unverified",
    "hypothesized",
    "partially_supported",
    "verified",
    "not_applicable",
]

ScoreVerification = Literal[
    "unverified",
    "pending_edition_check",
    "partially_verified",
    "verified",
    "not_applicable",
]

CodeImplementation = Literal[
    "not_started",
    "prototype",
    "detector_only",
    "generator_only",
    "detector_and_generator",
]

RegressionVerification = Literal[
    "untested",
    "failing",
    "unit_tested",
    "regression_verified",
]

MaterialForm = Literal[
    "original_print",
    "print_scan",
    "digital_transcription",
    "digital_retypeset",
    "text_extraction_derivative",
    "ocr_text_derivative",
    "metadata_record",
    "archive_register",
    "secondary_study",
    "manuscript",
]

AccessStatus = Literal[
    "acquired_local",
    "fulltext_accessed_not_archived",
    "metadata_only",
    "restricted_archive",
    "not_acquired",
    "unknown",
]

OntologyStatus = Literal[
    "provisional_seed_slot",
    "literature_derived",
    "score_derived",
    "retired",
]

RuleTranslationStatus = Literal[
    "literature_only_no_rule",
    "experiment_pending",
    "score_and_experiment_backed",
]

QuoteCheck = Literal[
    "exact_match_in_registered_text",
    "print_scan_ocr_layer_corroborated",
    "print_scan_image_checked",
]

InterpretationValidity = Literal[
    "supported",
    "partially_supported",
    "weak",
    "unsupported",
]

RussianOriginalStatus = Literal[
    "terms_checked_in_ru_text",
    "not_checked",
    "original_unavailable",
]

TechniqueCategory = Literal[
    "theme_motif",
    "melody",
    "phrase",
    "harmony",
    "tonality",
    "counterpoint",
    "rhythm_meter",
    "form",
    "texture",
    "pianism",
    "violin_idiom",
    "vocal_prosody",
    "expression",
    "orchestration",
    "concerto_dialogue",
    "dramaturgy_narrative",
    "style_period_genre",
]


def _validate_rational_string(value: str | None) -> str | None:
    if value is None:
        return None
    parts = value.split("/")
    if len(parts) != 2:
        raise ValueError(f"Expected rational string 'num/den', got {value!r}")
    num, den = int(parts[0]), int(parts[1])
    if den <= 0:
        raise ValueError(f"Denominator must be positive in {value!r}")
    _ = Fraction(num, den)
    return f"{num}/{den}"


class StrictModel(BaseModel):
    """Base model forbidding undeclared fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ApplicabilityScope(StrictModel):
    """Explicit musical domain where a claim or technique applies."""

    genres: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    instrumentations: list[str] = Field(default_factory=list)
    work_ids: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)


class OrthogonalCoverage(StrictModel):
    """Five independent axes tracking research and engineering status."""

    source_accessibility: SourceAccessibility = "unknown"
    literature_verification: LiteratureVerification = "unverified"
    score_verification: ScoreVerification = "unverified"
    code_implementation: CodeImplementation = "not_started"
    regression_verification: RegressionVerification = "untested"


class SourceRecord(StrictModel):
    """Bibliographical, archival, or score source entry."""

    source_id: str = Field(pattern=ID_PATTERN)
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    source_type: SourceType
    source_reliability: SourceReliability = "unassessed"
    reliability_rationale: str = ""
    url_or_archive: str = Field(min_length=1)
    copyright_jurisdiction: str = Field(min_length=1)
    license: str = Field(min_length=1)
    redistribution_allowed: bool | Literal["unknown"] = "unknown"
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    local_relpath: str | None = None
    retrieved_at: str | None = None
    material_form: MaterialForm | None = None
    derived_from_source_id: str | None = Field(default=None, pattern=ID_PATTERN)
    original_artifact_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    access_status: AccessStatus = "unknown"
    rights_note: str = ""

    @model_validator(mode="after")
    def _check_reliability_rationale(self) -> SourceRecord:
        if self.source_reliability != "unassessed" and not self.reliability_rationale.strip():
            raise ValueError(
                f"Source {self.source_id!r} sets source_reliability={self.source_reliability!r} "
                "but omits reliability_rationale."
            )
        if self.local_relpath is not None and self.sha256 is None:
            raise ValueError(
                f"Source {self.source_id!r} specifies local_relpath without sha256."
            )
        if self.local_relpath is not None and self.access_status not in (
            "acquired_local",
            "unknown",
        ):
            raise ValueError(
                f"Source {self.source_id!r} has local_relpath but access_status="
                f"{self.access_status!r}; expected 'acquired_local'."
            )
        if self.local_relpath is None and self.access_status == "acquired_local":
            raise ValueError(
                f"Source {self.source_id!r} claims access_status='acquired_local' without local_relpath."
            )
        return self


class WorkRecord(StrictModel):
    """Catalogue entry representing a distinct Medtner work entity."""

    work_id: str = Field(pattern=ID_PATTERN)
    title: str = Field(min_length=1)
    opus: str | None = None
    entity_type: WorkEntityType
    genre: str = Field(min_length=1)
    status: str = Field(min_length=1)
    composition_dates: list[str] = Field(default_factory=list)
    source_accessibility: SourceAccessibility = "unknown"
    rights_status: str = "unverified"
    notes: str = ""


class EditionRecord(StrictModel):
    """Specific musical edition or symbolic corpus release of a work."""

    edition_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    source_id: str = Field(pattern=ID_PATTERN)
    edition_type: EditionType
    score_version_id: str = Field(min_length=1)
    editor: str | None = None
    publisher: str | None = None
    pub_year: int | None = None
    is_transposing_score: bool = False
    notes: str = ""


class ScoreLocationRecord(StrictModel):
    """Edition-aware exact location in a score."""

    location_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_version_id: str = Field(min_length=1)
    movement_id: str = Field(min_length=1)
    part_id: str | None = None
    staff_number: int | None = Field(default=None, ge=1)
    voice_id: str | None = None
    measure_mc_start: int = Field(ge=1)
    measure_mc_end: int = Field(ge=1)
    measure_printed_start: str = Field(min_length=1)
    measure_printed_end: str = Field(min_length=1)
    beat_offset_start_qn: str | None = None
    beat_offset_end_qn: str | None = None
    source_page: int | None = Field(default=None, ge=1)
    source_bbox: tuple[float, float, float, float] | None = None

    @field_validator("beat_offset_start_qn", "beat_offset_end_qn")
    @classmethod
    def _validate_beats(cls, v: str | None) -> str | None:
        return _validate_rational_string(v)

    @model_validator(mode="after")
    def _check_measure_order(self) -> ScoreLocationRecord:
        if self.measure_mc_end < self.measure_mc_start:
            raise ValueError(
                f"Location {self.location_id!r}: measure_mc_end ({self.measure_mc_end}) "
                f"< measure_mc_start ({self.measure_mc_start})."
            )
        return self


class RussianTermCheck(StrictModel):
    """Key Russian-original term backing an English rendering used in a claim."""

    ru: str = Field(min_length=2)
    en_rendering: str = Field(min_length=1)
    note: str = ""


class ClaimReview(StrictModel):
    """Separate record of quote fidelity versus interpretive validity for one claim."""

    quote_check: QuoteCheck
    print_scan_pages: list[str] = Field(default_factory=list)
    interpretation_validity: InterpretationValidity
    original_context: str = Field(min_length=1)
    quote_to_claim_link: str = Field(min_length=1)
    scope_limits: str = Field(min_length=1)
    counter_or_qualifying_considerations: str = Field(min_length=1)
    interpretive_uncertainty: str = Field(min_length=1)
    russian_original_status: RussianOriginalStatus = "not_checked"
    russian_source_id: str | None = Field(default=None, pattern=ID_PATTERN)
    russian_terms: list[RussianTermCheck] = Field(default_factory=list)
    reviewer: str = "agent_assisted_not_independently_human_reviewed"

    @model_validator(mode="after")
    def _check_scan_and_russian_consistency(self) -> ClaimReview:
        if self.quote_check == "print_scan_image_checked" and not self.print_scan_pages:
            raise ValueError("quote_check='print_scan_image_checked' requires print_scan_pages.")
        if self.russian_original_status == "terms_checked_in_ru_text" and (
            not self.russian_terms or self.russian_source_id is None
        ):
            raise ValueError(
                "russian_original_status='terms_checked_in_ru_text' requires russian_terms "
                "and russian_source_id."
            )
        return self


class EvidenceClaimRecord(StrictModel):
    """Single musicological, analytical, or engineering claim tied to a source."""

    claim_id: str = Field(pattern=ID_PATTERN)
    source_id: str = Field(pattern=ID_PATTERN)
    source_locator: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    evidence_type: EvidenceType
    claim_certainty: ClaimCertainty
    applicability_scope: ApplicabilityScope = Field(default_factory=ApplicabilityScope)
    score_location_ids: list[str] = Field(default_factory=list)
    notes: str = ""
    cited_via_source_id: str | None = Field(default=None, pattern=ID_PATTERN)
    review: ClaimReview | None = None

    @field_validator("source_locator", "statement")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field cannot be blank or whitespace-only.")
        return v

    @model_validator(mode="after")
    def _validate_claim_consistency(self) -> EvidenceClaimRecord:
        if self.evidence_type == "project_hypothesis" and self.claim_certainty in (
            "established",
            "probable",
        ):
            raise ValueError(
                f"Claim {self.claim_id!r} is a project_hypothesis and cannot have "
                f"claim_certainty={self.claim_certainty!r}."
            )
        if self.evidence_type == "score_observation" and not self.score_location_ids:
            raise ValueError(
                f"Claim {self.claim_id!r} has evidence_type='score_observation' "
                "and must reference at least one score_location_id."
            )
        if (
            self.review is not None
            and self.review.interpretation_validity in ("weak", "unsupported")
            and self.claim_certainty in ("established", "probable")
        ):
            raise ValueError(
                f"Claim {self.claim_id!r} review marks interpretation_validity="
                f"{self.review.interpretation_validity!r} and cannot have "
                f"claim_certainty={self.claim_certainty!r}."
            )
        return self


class CounterexampleRecord(StrictModel):
    """Documented score or textual counterexample qualifying a technique or rule."""

    counterexample_id: str = Field(pattern=ID_PATTERN)
    technique_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_location_id: str = Field(pattern=ID_PATTERN)
    source_id: str = Field(pattern=ID_PATTERN)
    source_locator: str = Field(min_length=1)
    description: str = Field(min_length=1)
    rule_qualification: str = Field(min_length=1)


class RenderingRegressionRecord(StrictModel):
    """Registry entry separating symbolic score exactness from external acoustic renderer timing drift."""

    regression_id: str = Field(pattern=ID_PATTERN)
    work_id: str = Field(pattern=ID_PATTERN)
    edition_id: str = Field(pattern=ID_PATTERN)
    score_location_id: str = Field(pattern=ID_PATTERN)
    symbolic_accuracy_status: Literal["verified_exact", "mismatch"]
    acoustic_render_timing_status: Literal[
        "verified_exact", "renderer_onset_drift_logged", "unassessed"
    ]
    renderer_tool: str = Field(min_length=1)
    observed_onset_drift_qn: str = Field(min_length=1)
    target_evaluation_tickets: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    mitigation_policy: str = Field(min_length=1)

    @field_validator("observed_onset_drift_qn")
    @classmethod
    def _validate_drift_rational(cls, v: str) -> str:
        res = _validate_rational_string(v)
        assert res is not None
        return res


class TechniqueEvidenceLink(StrictModel):
    """Many-to-many link connecting a technique to an evidence claim with an explicit role."""

    claim_id: str = Field(pattern=ID_PATTERN)
    role: EvidenceRole
    scope_note: str = ""


class TechniqueRecord(StrictModel):
    """Extensible compositional or performance technique entry."""

    technique_id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1)
    category: TechniqueCategory
    definition: str = Field(min_length=1)
    is_engineering_construct: bool = False
    applicability_scope: ApplicabilityScope = Field(default_factory=ApplicabilityScope)
    preconditions: list[str] = Field(default_factory=list)
    possible_functions: list[str] = Field(default_factory=list)
    avoid_when: list[str] = Field(default_factory=list)
    evidence_links: list[TechniqueEvidenceLink] = Field(default_factory=list)
    counterexample_ids: list[str] = Field(default_factory=list)
    coverage: OrthogonalCoverage = Field(default_factory=OrthogonalCoverage)
    detector_modules: list[str] = Field(default_factory=list)
    generator_modules: list[str] = Field(default_factory=list)
    test_paths: list[str] = Field(default_factory=list)
    ontology_status: OntologyStatus = "provisional_seed_slot"
    candidate_subtechniques: list[str] = Field(default_factory=list)
    rule_translation_status: RuleTranslationStatus = "literature_only_no_rule"

    @model_validator(mode="after")
    def _validate_engineering_and_code_coverage(self) -> TechniqueRecord:
        cov = self.coverage
        if self.is_engineering_construct and cov.literature_verification == "verified":
            raise ValueError(
                f"Technique {self.technique_id!r} is marked is_engineering_construct=True "
                "and cannot claim historical literature_verification='verified'."
            )
        if cov.code_implementation in ("detector_only", "detector_and_generator"):
            if not self.detector_modules:
                raise ValueError(
                    f"Technique {self.technique_id!r} claims {cov.code_implementation!r} "
                    "without detector_modules."
                )
        if cov.code_implementation in ("generator_only", "detector_and_generator"):
            if not self.generator_modules:
                raise ValueError(
                    f"Technique {self.technique_id!r} claims {cov.code_implementation!r} "
                    "without generator_modules."
                )
        if cov.regression_verification in ("unit_tested", "regression_verified"):
            if not self.test_paths:
                raise ValueError(
                    f"Technique {self.technique_id!r} claims {cov.regression_verification!r} "
                    "without test_paths."
                )
        if cov.code_implementation in ("generator_only", "detector_and_generator"):
            if (
                self.rule_translation_status != "score_and_experiment_backed"
                or cov.score_verification not in ("partially_verified", "verified")
            ):
                raise ValueError(
                    f"Technique {self.technique_id!r} cannot implement a generator rule from "
                    "literature alone: requires rule_translation_status='score_and_experiment_backed' "
                    "and score_verification partially_verified/verified."
                )
        return self


class KnowledgeBundle(StrictModel):
    """Complete canonical SSOT bundle loaded from Git-tracked YAML manifests."""

    schema_name: Literal["medtner.knowledge_ledger"] = "medtner.knowledge_ledger"
    schema_version: str = KNOWLEDGE_LEDGER_SCHEMA_VERSION
    works: list[WorkRecord] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)
    editions: list[EditionRecord] = Field(default_factory=list)
    score_locations: list[ScoreLocationRecord] = Field(default_factory=list)
    claims: list[EvidenceClaimRecord] = Field(default_factory=list)
    counterexamples: list[CounterexampleRecord] = Field(default_factory=list)
    rendering_regressions: list[RenderingRegressionRecord] = Field(default_factory=list)
    techniques: list[TechniqueRecord] = Field(default_factory=list)

    def validate_referential_and_epistemic_integrity(self) -> None:
        """Enforce cross-table FKs and strict anti-hallucination evidence gates."""
        works_by_id = self._unique_map(self.works, "work_id", "works")
        sources_by_id = self._unique_map(self.sources, "source_id", "sources")
        editions_by_id = self._unique_map(self.editions, "edition_id", "editions")
        locations_by_id = self._unique_map(
            self.score_locations, "location_id", "score_locations"
        )
        claims_by_id = self._unique_map(self.claims, "claim_id", "claims")
        counterexamples_by_id = self._unique_map(
            self.counterexamples, "counterexample_id", "counterexamples"
        )
        _ = self._unique_map(
            self.rendering_regressions, "regression_id", "rendering_regressions"
        )
        techniques_by_id = self._unique_map(self.techniques, "technique_id", "techniques")

        for ed in self.editions:
            if ed.work_id not in works_by_id:
                raise SchemaValidationError(
                    f"Edition {ed.edition_id!r} references unknown work_id {ed.work_id!r}."
                )
            if ed.source_id not in sources_by_id:
                raise SchemaValidationError(
                    f"Edition {ed.edition_id!r} references unknown source_id {ed.source_id!r}."
                )

        for loc in self.score_locations:
            if loc.work_id not in works_by_id:
                raise SchemaValidationError(
                    f"ScoreLocation {loc.location_id!r} references unknown work_id {loc.work_id!r}."
                )
            ed = editions_by_id.get(loc.edition_id)
            if ed is None:
                raise SchemaValidationError(
                    f"ScoreLocation {loc.location_id!r} references unknown edition_id {loc.edition_id!r}."
                )
            if ed.work_id != loc.work_id:
                raise SchemaValidationError(
                    f"ScoreLocation {loc.location_id!r} work_id={loc.work_id!r} mismatches "
                    f"edition {ed.edition_id!r} work_id={ed.work_id!r}."
                )

        for src in self.sources:
            if src.derived_from_source_id is not None and src.derived_from_source_id not in sources_by_id:
                raise SchemaValidationError(
                    f"Source {src.source_id!r} derives from unknown source "
                    f"{src.derived_from_source_id!r}."
                )
            if src.source_type == "posthumous_memoir_or_notes":
                if src.source_reliability == "high":
                    raise EvidenceVerificationError(
                        f"Posthumous source {src.source_id!r} cannot claim source_reliability='high'; "
                        "editorial or student mediation must cap reliability at 'medium' or lower."
                    )
                rationale_lower = src.reliability_rationale.lower()
                if "posthumous" not in rationale_lower or not any(
                    kw in rationale_lower
                    for kw in ("editorial", "compiled", "never sanctioned", "mediated")
                ):
                    raise EvidenceVerificationError(
                        f"Posthumous source {src.source_id!r} must explicitly record posthumous "
                        "editorial mediation in reliability_rationale."
                    )

        for claim in self.claims:
            if claim.source_id not in sources_by_id:
                raise SchemaValidationError(
                    f"Claim {claim.claim_id!r} references unknown source_id {claim.source_id!r}."
                )
            claim_src = sources_by_id[claim.source_id]
            if claim.cited_via_source_id is not None:
                via_src = sources_by_id.get(claim.cited_via_source_id)
                if via_src is None:
                    raise SchemaValidationError(
                        f"Claim {claim.claim_id!r} cites unknown cited_via_source_id "
                        f"{claim.cited_via_source_id!r}."
                    )
                if (
                    via_src.source_type == "posthumous_memoir_or_notes"
                    and claim.claim_certainty == "established"
                ):
                    raise EvidenceVerificationError(
                        f"Claim {claim.claim_id!r} is cited via posthumous mediated source "
                        f"{via_src.source_id!r} and cannot have claim_certainty='established'."
                    )
            if claim.review is not None and claim.review.russian_source_id is not None:
                if claim.review.russian_source_id not in sources_by_id:
                    raise SchemaValidationError(
                        f"Claim {claim.claim_id!r} review references unknown russian_source_id "
                        f"{claim.review.russian_source_id!r}."
                    )
            if (
                claim_src.source_type == "posthumous_memoir_or_notes"
                and claim.claim_certainty == "established"
            ):
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} cites posthumous mediated source "
                    f"{claim.source_id!r} and cannot have claim_certainty='established'."
                )
            for loc_id in claim.score_location_ids:
                if loc_id not in locations_by_id:
                    raise SchemaValidationError(
                        f"Claim {claim.claim_id!r} references unknown score_location_id {loc_id!r}."
                    )

        for cx in self.counterexamples:
            if cx.technique_id not in techniques_by_id:
                raise SchemaValidationError(
                    f"Counterexample {cx.counterexample_id!r} references unknown technique_id {cx.technique_id!r}."
                )
            if cx.work_id not in works_by_id:
                raise SchemaValidationError(
                    f"Counterexample {cx.counterexample_id!r} references unknown work_id {cx.work_id!r}."
                )
            if cx.edition_id not in editions_by_id:
                raise SchemaValidationError(
                    f"Counterexample {cx.counterexample_id!r} references unknown edition_id {cx.edition_id!r}."
                )
            if cx.score_location_id not in locations_by_id:
                raise SchemaValidationError(
                    f"Counterexample {cx.counterexample_id!r} references unknown score_location_id {cx.score_location_id!r}."
                )
            if cx.source_id not in sources_by_id:
                raise SchemaValidationError(
                    f"Counterexample {cx.counterexample_id!r} references unknown source_id {cx.source_id!r}."
                )

        for reg in self.rendering_regressions:
            if reg.work_id not in works_by_id:
                raise SchemaValidationError(
                    f"RenderingRegression {reg.regression_id!r} references unknown work_id {reg.work_id!r}."
                )
            if reg.edition_id not in editions_by_id:
                raise SchemaValidationError(
                    f"RenderingRegression {reg.regression_id!r} references unknown edition_id {reg.edition_id!r}."
                )
            if reg.score_location_id not in locations_by_id:
                raise SchemaValidationError(
                    f"RenderingRegression {reg.regression_id!r} references unknown score_location_id {reg.score_location_id!r}."
                )

        for tech in self.techniques:
            for cx_id in tech.counterexample_ids:
                cx = counterexamples_by_id.get(cx_id)
                if cx is None:
                    raise SchemaValidationError(
                        f"Technique {tech.technique_id!r} references unknown counterexample_id {cx_id!r}."
                    )
                if cx.technique_id != tech.technique_id:
                    raise SchemaValidationError(
                        f"Counterexample {cx_id!r} belongs to {cx.technique_id!r}, not {tech.technique_id!r}."
                    )

            supporting_claims: list[EvidenceClaimRecord] = []
            for link in tech.evidence_links:
                claim = claims_by_id.get(link.claim_id)
                if claim is None:
                    raise SchemaValidationError(
                        f"Technique {tech.technique_id!r} links to unknown claim_id {link.claim_id!r}."
                    )
                if link.role == "supporting":
                    supporting_claims.append(claim)

            lit_state = tech.coverage.literature_verification
            if lit_state in ("partially_supported", "verified"):
                lit_claims = [
                    c
                    for c in supporting_claims
                    if c.evidence_type
                    in ("author_statement", "scholarly_analysis", "performance_observation")
                ]
                if not lit_claims:
                    raise UnverifiedClaimPromotionError(
                        f"Technique {tech.technique_id!r} has literature_verification={lit_state!r} "
                        "without any non-hypothesis supporting literature/author claim."
                    )
                if lit_state == "verified":
                    strong_lit = [
                        c
                        for c in lit_claims
                        if c.claim_certainty in ("established", "probable")
                        and sources_by_id[c.source_id].source_reliability in ("high", "medium")
                        and sources_by_id[c.source_id].access_status
                        not in ("metadata_only", "restricted_archive", "not_acquired")
                        and (c.review is None or c.review.interpretation_validity == "supported")
                    ]
                    if not strong_lit:
                        raise UnverifiedClaimPromotionError(
                            f"Technique {tech.technique_id!r} cannot set literature_verification='verified' "
                            "without at least one acquired supporting claim of certainty established/probable "
                            "and supported interpretation_validity from a high/medium reliability source."
                        )

            score_state = tech.coverage.score_verification
            if score_state in ("partially_verified", "verified"):
                score_claims = [
                    c
                    for c in supporting_claims
                    if c.evidence_type == "score_observation" and c.score_location_ids
                ]
                if not score_claims:
                    raise UnverifiedClaimPromotionError(
                        f"Technique {tech.technique_id!r} has score_verification={score_state!r} "
                        "without a supporting score_observation claim tied to edition score_locations."
                    )
                if score_state == "verified":
                    strong_score = [
                        c
                        for c in score_claims
                        if c.claim_certainty in ("established", "probable")
                    ]
                    if not strong_score:
                        raise UnverifiedClaimPromotionError(
                            f"Technique {tech.technique_id!r} cannot set score_verification='verified' "
                            "without an established/probable supporting score_observation."
                        )

    @staticmethod
    def _unique_map(items: list, key_attr: str, label: str) -> dict[str, object]:
        mapping: dict[str, object] = {}
        for item in items:
            item_id = getattr(item, key_attr)
            if item_id in mapping:
                raise SchemaValidationError(f"Duplicate ID {item_id!r} in {label}.")
            mapping[item_id] = item
        return mapping
