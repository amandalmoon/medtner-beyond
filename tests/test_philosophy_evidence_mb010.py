"""Tests for MB-010 (including 10-point musicological & epistemic hardening)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtner.config import ProjectPaths
from medtner.evidence.cli import main as evidence_cli_main
from medtner.evidence.verifier import (
    query_technique_evidence_profile,
    verify_knowledge_evidence_integrity,
)
from medtner.exceptions import EvidenceVerificationError, UnverifiedClaimPromotionError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import build_coverage_summary, compute_knowledge_tree_sha256, load_knowledge_bundle
from medtner.knowledge.models import (
    EvidenceClaimRecord,
    KnowledgeBundle,
    RussianTermCheck,
    SourceRecord,
    TechniqueEvidenceLink,
    TechniqueRecord,
)


def test_mb010_canonical_philosophy_evidence_verifies_scan_russian_karpeyev_and_calibration() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    summary = verify_knowledge_evidence_integrity(bundle, paths.raw_dir)

    assert summary["passed"] is True
    assert summary["sources_registered"] == 17
    assert set(summary["local_sources_sha256_verified"]) == {
        "SRC_DCML_TALES_V2_3_OP26N01",
        "SRC_KARPEYEV_2014_APPENDIX2_ILES_NOTES_TEXT",
        "SRC_KARPEYEV_2014_EIMC_THESIS",
        "SRC_KARPEYEV_2014_THESIS_TEXT",
        "SRC_MEDTNER_MUSE_FASHION_1951_SWAN",
        "SRC_MEDTNER_MUZA_I_MODA_RU_TEXT",
        "SRC_MUSE_1951_PRINT_SCAN_MEDTNER_ORG_UK",
        "SRC_MUSE_1951_PRINT_SCAN_OCR_PAGES",
    }
    assert summary["posthumous_mediated_sources_count"] == 1
    assert summary["unacquired_or_metadata_sources_count"] == 6  # RSL Daily Work + Hsu 2012 + 1959-63 Collected Ed + 3 archives
    assert len(summary["non_redistributable_local_sources"]) == 7  # all local literature files blocked from external redistribution
    assert summary["claims_registered"] == 21
    assert summary["verbatim_text_quotes_verified"] == 21
    assert summary["print_scan_collated_claims_count"] == 16
    assert summary["russian_terms_verified_count"] >= 24
    assert summary["ajs_translator_footnotes_indexed"] >= 10
    assert summary["rendering_regressions_registered"] == 1

    # Calibrated 5-axis check after Directive #5 review (theme, melody, texture downgraded to partially_supported):
    assert summary["literature_verification_axis"] == {
        "not_applicable": 1,
        "partially_supported": 7,
        "unverified": 3,
        "verified": 7,
    }
    assert summary["score_verification_axis"] == {
        "not_applicable": 1,
        "unverified": 17,
    }

    # Directive #6 & #7: open ontology & no direct literature-to-rule shortcut
    cov_summary = build_coverage_summary(bundle, compute_knowledge_tree_sha256(paths.knowledge_dir))
    assert cov_summary["technique_ontology_closed"] is False
    assert summary["rule_translation_status_counts"] == {
        "experiment_pending": 1,
        "literature_only_no_rule": 17,
    }


def test_mb010_tampered_verbatim_quote_or_wrong_line_range_fails_closed() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)

    target_claim = bundle.claims[0]
    tampered_claim = target_claim.model_copy(
        update={
            "notes": target_claim.notes.replace(
                "common gravitation towards the centre",
                "common attraction towards the periphery",
            )
        }
    )
    tampered_bundle = bundle.model_copy(update={"claims": [tampered_claim, *bundle.claims[1:]]})
    with pytest.raises(EvidenceVerificationError, match="Verbatim excerpt verification failed"):
        verify_knowledge_evidence_integrity(tampered_bundle, paths.raw_dir)

    wrong_lines_claim = target_claim.model_copy(
        update={"source_locator": "Preface, p. 3 (lines L10-L30)"}
    )
    wrong_lines_bundle = bundle.model_copy(
        update={"claims": [wrong_lines_claim, *bundle.claims[1:]]}
    )
    with pytest.raises(EvidenceVerificationError, match="Verbatim excerpt verification failed"):
        verify_knowledge_evidence_integrity(wrong_lines_bundle, paths.raw_dir)


def test_mb010_ajs_translator_footnote_and_fake_russian_term_are_rejected() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    base_claim = bundle.claims[3]  # CLM_MUSE_MELODY_OF_FORM_AND_GENRE_BREVITY_004

    # 1. Attempting to pass Alfred J. Swan's [A.J.S.] Waldstein footnote (L846-L852) as Medtner's author_statement fails!
    swan_claim = base_claim.model_copy(
        update={
            "source_locator": "Introductory Part, p. 17 (lines L846-L852)",
            "notes": "verbatim_excerpt: Whoever has heard him play the first movement of the Waldstein Sonata of Beethoven",
        }
    )
    swan_bundle = bundle.model_copy(
        update={
            "claims": [
                swan_claim if c.claim_id == base_claim.claim_id else c for c in bundle.claims
            ]
        }
    )
    with pytest.raises(EvidenceVerificationError, match="translator footnote"):
        verify_knowledge_evidence_integrity(swan_bundle, paths.raw_dir)

    # 2. Attempting to register a Russian term absent from Muza i moda fails!
    assert base_claim.review is not None
    bad_review = base_claim.review.model_copy(
        update={
            "russian_terms": [
                RussianTermCheck(ru="несуществующийтермин1999", en_rendering="fake term")
            ]
        }
    )
    bad_ru_claim = base_claim.model_copy(update={"review": bad_review})
    bad_ru_bundle = bundle.model_copy(
        update={
            "claims": [
                bad_ru_claim if c.claim_id == base_claim.claim_id else c for c in bundle.claims
            ]
        }
    )
    with pytest.raises(EvidenceVerificationError, match="Russian original term"):
        verify_knowledge_evidence_integrity(bad_ru_bundle, paths.raw_dir)


def test_mb010_posthumous_unacquired_and_rule_shortcut_guards_fail_closed() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)

    # 1. Posthumous *Daily Work* cannot be rated 'high' reliability.
    mutated_sources: list[SourceRecord] = [
        s.model_copy(update={"source_reliability": "high"})
        if s.source_id == "SRC_MEDTNER_DAILY_WORK_1963"
        else s
        for s in bundle.sources
    ]
    bad_source_bundle = KnowledgeBundle(
        works=bundle.works,
        sources=mutated_sources,
        editions=bundle.editions,
        score_locations=bundle.score_locations,
        claims=bundle.claims,
        counterexamples=bundle.counterexamples,
        rendering_regressions=bundle.rendering_regressions,
        techniques=bundle.techniques,
    )
    with pytest.raises(EvidenceVerificationError, match="Posthumous source"):
        verify_knowledge_evidence_integrity(bad_source_bundle, paths.raw_dir)

    # 2. Unacquired metadata-only source (e.g. Hsu 2012) cannot be cited without cited_via_source_id or promote concerto_dialogue to verified.
    base_claim = bundle.claims[-1]
    assert base_claim.review is not None
    unacquired_claim = EvidenceClaimRecord(
        claim_id="CLM_UNACQUIRED_HSU_TEST",
        source_id="SRC_HSU_2012_CONCERTO3_THESIS",
        source_locator="Ch. III, p. 45",
        statement="Hypothetical uncollated claim on Op. 60.",
        evidence_type="scholarly_analysis",
        claim_certainty="probable",
        review=base_claim.review,
    )
    unacquired_bundle = KnowledgeBundle(
        works=bundle.works,
        sources=bundle.sources,
        editions=bundle.editions,
        score_locations=bundle.score_locations,
        claims=[*bundle.claims, unacquired_claim],
        counterexamples=bundle.counterexamples,
        rendering_regressions=bundle.rendering_regressions,
        techniques=[
            t.model_copy(
                update={
                    "evidence_links": [
                        TechniqueEvidenceLink(claim_id="CLM_UNACQUIRED_HSU_TEST", role="supporting")
                    ],
                    "coverage": t.coverage.model_copy(update={"literature_verification": "verified"}),
                }
            )
            if t.technique_id == "concerto_dialogue.material_exchange_state_transitions"
            else t
            for t in bundle.techniques
        ],
    )
    with pytest.raises((EvidenceVerificationError, UnverifiedClaimPromotionError)):
        verify_knowledge_evidence_integrity(unacquired_bundle, paths.raw_dir)

    # 3. Directive #7: Cannot implement generator_only or detector_and_generator from literature alone without score & experiment backing!
    harmony_tech = next(
        t for t in bundle.techniques if t.technique_id == "harmony.chromatic_voice_leading_and_pedal"
    )
    with pytest.raises(ValidationError, match="cannot implement a generator rule from literature alone"):
        TechniqueRecord.model_validate(
            {
                **harmony_tech.model_dump(mode="json"),
                "generator_modules": ["medtner.harmony.fake_gen"],
                "coverage": {
                    **harmony_tech.coverage.model_dump(mode="json"),
                    "code_implementation": "generator_only",
                },
            }
        )


def test_mb010_sqlite_join_rendering_regression_and_cli_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = ProjectPaths.from_root()
    sqlite_tmp = tmp_path / "medtner_index.sqlite"
    bundle, _ = rebuild_sqlite_index(
        knowledge_dir=paths.knowledge_dir,
        sqlite_path=sqlite_tmp,
        annotations_dir=paths.annotations_dir,
        experiments_dir=paths.experiments_dir,
    )

    reader = KnowledgeIndexReader(sqlite_path=sqlite_tmp, knowledge_dir=paths.knowledge_dir)
    rows = reader.query_all(
        """
        SELECT tel.role, e.claim_id, e.evidence_type, e.claim_certainty, s.source_reliability
        FROM technique_evidence_links tel
        JOIN evidence e ON e.claim_id = tel.claim_id
        JOIN sources s ON s.source_id = e.source_id
        WHERE tel.technique_id = ?
        ORDER BY tel.role, e.claim_id;
        """,
        ("harmony.chromatic_voice_leading_and_pedal",),
    )
    assert len(rows) == 4

    # Directive #8: Rendering timing regression registered in SQLite separating symbolic vs acoustic timing
    reg_rows = reader.query_all(
        "SELECT regression_id, symbolic_accuracy_status, acoustic_render_timing_status, observed_onset_drift_qn FROM rendering_regressions;"
    )
    assert reg_rows == [
        {
            "regression_id": "REG_AUDIO_TIMING_MS4_GRACE_BEFORE_TUPLET_OP26N01_MC37",
            "symbolic_accuracy_status": "verified_exact",
            "acoustic_render_timing_status": "renderer_onset_drift_logged",
            "observed_onset_drift_qn": "1/4",
        }
    ]

    profile = query_technique_evidence_profile(bundle, "eng.motivic_generative_potential_vector")
    assert profile["is_engineering_construct"] is True
    assert profile["coverage"]["literature_verification"] == "not_applicable"

    rc = evidence_cli_main(["query", "--technique-id", "pianism.polyphonic_hand_distribution"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "CLM_KARPEYEV_2014_PEDALLING_PRINCIPLES_EIMC_020" in captured


def test_mb010_evidence_package_is_platform_independent() -> None:
    paths = ProjectPaths.from_root()
    ev_dir = paths.root / "src/medtner/evidence"
    for py_file in sorted(ev_dir.glob("*.py")):
        source_text = py_file.read_text(encoding="utf-8")
        assert ".agents" not in source_text
        assert "antigravity" not in source_text.lower()
        tree = ast.parse(source_text, filename=str(py_file))
        assert tree is not None
