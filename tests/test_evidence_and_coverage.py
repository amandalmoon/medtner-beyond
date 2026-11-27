"""Tests for orthogonal evidence separation, many-to-many claims/counterexamples, and 5-axis coverage."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from medtner.exceptions import SchemaValidationError, UnverifiedClaimPromotionError
from medtner.knowledge.models import (
    ApplicabilityScope,
    CounterexampleRecord,
    EditionRecord,
    EvidenceClaimRecord,
    KnowledgeBundle,
    OrthogonalCoverage,
    ScoreLocationRecord,
    SourceRecord,
    TechniqueEvidenceLink,
    TechniqueRecord,
    WorkRecord,
)


def _base_fixtures() -> dict:
    work = WorkRecord(
        work_id="SYNTH_OP_X",
        title="Synthetic Study Work",
        opus="X",
        entity_type="published_original_composition",
        genre="sonata",
        status="published",
    )
    src_primary = SourceRecord(
        source_id="SRC_AUTHOR_BOOK",
        title="Author Treatise Fixture",
        authors=["Author"],
        year=1935,
        source_type="author_published_writing",
        source_reliability="high",
        reliability_rationale="Directly published by author during lifetime.",
        url_or_archive="archive://book",
        copyright_jurisdiction="EU",
        license="Public-Domain",
        redistribution_allowed=True,
    )
    src_memoir = SourceRecord(
        source_id="SRC_POSTHUMOUS_NOTES",
        title="Posthumous Student Notes Fixture",
        authors=["Student Editor"],
        year=1963,
        source_type="posthumous_memoir_or_notes",
        source_reliability="medium",
        reliability_rationale="Compiled posthumously by students without author's final editorial sign-off.",
        url_or_archive="archive://notes",
        copyright_jurisdiction="UK",
        license="Restricted",
        redistribution_allowed=False,
    )
    src_score = SourceRecord(
        source_id="SRC_SCORE_ED",
        title="Critical Edition Score Fixture",
        authors=["Editor"],
        year=1961,
        source_type="published_score",
        source_reliability="high",
        reliability_rationale="Critical edition collated against autograph.",
        url_or_archive="archive://score",
        copyright_jurisdiction="US",
        license="Verify-Per-Jurisdiction",
        redistribution_allowed="unknown",
    )
    edition = EditionRecord(
        edition_id="ED_SYNTH_1961",
        work_id="SYNTH_OP_X",
        source_id="SRC_SCORE_ED",
        edition_type="collected_edition_1959_63",
        score_version_id="collected_1961@v1",
    )
    loc_support = ScoreLocationRecord(
        location_id="LOC_SUPPORT_01",
        work_id="SYNTH_OP_X",
        edition_id="ED_SYNTH_1961",
        score_version_id="collected_1961@v1",
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        measure_mc_start=12,
        measure_mc_end=16,
        measure_printed_start="11",
        measure_printed_end="15",
        beat_offset_start_qn="0/1",
        beat_offset_end_qn="4/1",
    )
    loc_counter = ScoreLocationRecord(
        location_id="LOC_COUNTER_01",
        work_id="SYNTH_OP_X",
        edition_id="ED_SYNTH_1961",
        score_version_id="collected_1961@v1",
        movement_id="mov_1",
        measure_mc_start=88,
        measure_mc_end=90,
        measure_printed_start="87",
        measure_printed_end="89",
    )
    return {
        "works": [work],
        "sources": [src_primary, src_memoir, src_score],
        "editions": [edition],
        "score_locations": [loc_support, loc_counter],
    }


def test_unreferenced_or_hypothesis_backed_technique_promotion_fails() -> None:
    """Acceptance #5: Unreferenced technique claim or unbacked 'verified' status must fail."""
    fx = _base_fixtures()

    # 1. Claim without valid source_locator fails immediately
    with pytest.raises(ValidationError):
        EvidenceClaimRecord(
            claim_id="CL_BAD_LOC",
            source_id="SRC_AUTHOR_BOOK",
            source_locator="   ",
            statement="Missing page locator.",
            evidence_type="author_statement",
            claim_certainty="established",
        )

    # 2. Hypothesis claiming 'established' certainty fails
    with pytest.raises(ValidationError):
        EvidenceClaimRecord(
            claim_id="CL_BAD_HYP",
            source_id="SRC_AUTHOR_BOOK",
            source_locator="notes",
            statement="Speculative hypothesis.",
            evidence_type="project_hypothesis",
            claim_certainty="established",
        )

    # 3. Technique claiming literature_verification='verified' with zero evidence fails
    tech_unbacked = TechniqueRecord(
        technique_id="theme.unbacked_rule",
        name="Unbacked Rule",
        category="theme_motif",
        definition="Attempted promotion without evidence.",
        coverage=OrthogonalCoverage(literature_verification="verified"),
    )
    bundle_unbacked = KnowledgeBundle(**fx, claims=[], techniques=[tech_unbacked])
    with pytest.raises(UnverifiedClaimPromotionError):
        bundle_unbacked.validate_referential_and_epistemic_integrity()

    # 4. Claim referencing non-existent source_id fails referential check
    orphan_claim = EvidenceClaimRecord(
        claim_id="CL_ORPHAN",
        source_id="NON_EXISTENT_SRC",
        source_locator="p. 10",
        statement="Orphan source reference.",
        evidence_type="scholarly_analysis",
        claim_certainty="probable",
    )
    bundle_orphan = KnowledgeBundle(**fx, claims=[orphan_claim], techniques=[])
    with pytest.raises(SchemaValidationError, match="NON_EXISTENT_SRC"):
        bundle_orphan.validate_referential_and_epistemic_integrity()


def test_many_to_many_evidence_counterexamples_and_orthogonal_coverage() -> None:
    """Modifications #1 & #2: Multiple claims, counterexamples, scope, and independent 5-axis coverage."""
    fx = _base_fixtures()

    cl_treatise = EvidenceClaimRecord(
        claim_id="CL_TREATISE_01",
        source_id="SRC_AUTHOR_BOOK",
        source_locator="Part I, p. 43",
        statement="Thematic nucleus governs subsequent formal unfolding.",
        evidence_type="author_statement",
        claim_certainty="established",
        applicability_scope=ApplicabilityScope(
            genres=["sonata", "piano_concerto"],
            periods=["middle", "late"],
        ),
    )
    cl_memoir = EvidenceClaimRecord(
        claim_id="CL_MEMOIR_02",
        source_id="SRC_POSTHUMOUS_NOTES",
        source_locator="Section 4, p. 112",
        statement="Student-recorded remark qualifying tempo flexibility during thematic recall.",
        evidence_type="author_statement",
        claim_certainty="plausible",
        applicability_scope=ApplicabilityScope(conditions=["lyrical_second_subject"]),
    )
    cl_score_obs = EvidenceClaimRecord(
        claim_id="CL_SCORE_03",
        source_id="SRC_SCORE_ED",
        source_locator="mm. 11-15 (mc 12-16)",
        statement="Augmentation of initial 4-note kernel in inner tenor voice.",
        evidence_type="score_observation",
        claim_certainty="established",
        score_location_ids=["LOC_SUPPORT_01"],
    )

    cx = CounterexampleRecord(
        counterexample_id="CX_01",
        technique_id="theme.motivic_augmentation_test",
        work_id="SYNTH_OP_X",
        edition_id="ED_SYNTH_1961",
        score_location_id="LOC_COUNTER_01",
        source_id="SRC_SCORE_ED",
        source_locator="mm. 87-89",
        description="Abrupt compression rather than augmentation used at cadential stretto.",
        rule_qualification="Avoid augmentation when local phrase momentum demands stretto compression.",
    )

    # Notice orthogonal coverage: literature & score are verified, while code_implementation
    # is detector_only and regression_verification is unit_tested (not forced into a linear ladder).
    tech = TechniqueRecord(
        technique_id="theme.motivic_augmentation_test",
        name="Contextual Motivic Augmentation",
        category="theme_motif",
        definition="Temporal expansion of a motive preserving intervallic identity.",
        applicability_scope=ApplicabilityScope(genres=["sonata"]),
        evidence_links=[
            TechniqueEvidenceLink(claim_id="CL_TREATISE_01", role="supporting"),
            TechniqueEvidenceLink(claim_id="CL_SCORE_03", role="supporting"),
            TechniqueEvidenceLink(
                claim_id="CL_MEMOIR_02",
                role="qualifying_scope",
                scope_note="Posthumous student compilation treated with medium source reliability.",
            ),
        ],
        counterexample_ids=["CX_01"],
        coverage=OrthogonalCoverage(
            source_accessibility="available",
            literature_verification="verified",
            score_verification="verified",
            code_implementation="detector_only",
            regression_verification="unit_tested",
        ),
        detector_modules=["medtner.motif.detectors"],
        test_paths=["tests/test_evidence_and_coverage.py"],
    )

    bundle = KnowledgeBundle(
        **fx,
        claims=[cl_treatise, cl_memoir, cl_score_obs],
        counterexamples=[cx],
        techniques=[tech],
    )
    bundle.validate_referential_and_epistemic_integrity()
    assert len(bundle.techniques[0].evidence_links) == 3
    assert bundle.techniques[0].counterexample_ids == ["CX_01"]
