"""Tests for MB-010 (including 10-point musicological & epistemic hardening)."""

from __future__ import annotations

import ast
import os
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
from medtner.registry.ingest import compute_file_sha256


def _has_local_literature_corpus(paths: ProjectPaths) -> bool:
    return (paths.raw_dir / "literature/medtner_muse_and_fashion_1951_swan.txt").is_file()


def test_mb010_canonical_philosophy_evidence_verifies_scan_russian_karpeyev_and_calibration() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    summary = verify_knowledge_evidence_integrity(bundle, paths.raw_dir)

    assert summary["passed"] is True
    assert summary["sources_registered"] == 17
    if _has_local_literature_corpus(paths) or os.environ.get("MEDTNER_PUBLIC_CHECKOUT") != "1":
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
        assert summary["verbatim_text_quotes_verified"] == 21
        assert summary["print_scan_collated_claims_count"] == 16
        assert summary["russian_terms_verified_count"] >= 24
        assert summary["ajs_translator_footnotes_indexed"] >= 10
    else:
        assert summary["local_sources_sha256_verified"] == ["SRC_DCML_TALES_V2_3_OP26N01"]
        assert len(summary["omitted_in_public_checkout_sources"]) == 7

    assert summary["posthumous_mediated_sources_count"] == 1
    assert summary["unacquired_or_metadata_sources_count"] == 6  # RSL Daily Work + Hsu 2012 + 1959-63 Collected Ed + 3 archives
    assert len(summary["non_redistributable_local_sources"]) == 7  # all local literature files blocked from external redistribution
    assert summary["claims_registered"] == 21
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
    if os.environ.get("MEDTNER_PUBLIC_CHECKOUT") == "1" and not _has_local_literature_corpus(paths):
        pytest.skip("Local-only non-redistributable literature text omitted in public checkout")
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
    if os.environ.get("MEDTNER_PUBLIC_CHECKOUT") == "1" and not _has_local_literature_corpus(paths):
        pytest.skip("Local-only non-redistributable literature text omitted in public checkout")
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


def test_mb010_synthetic_witness_quote_ajs_and_russian_guards_run_in_any_checkout(tmp_path: Path) -> None:
    """Self-contained synthetic witness test ensuring quote, [A.J.S.], and Cyrillic verifiers run in public CI."""
    synth_raw = tmp_path / "raw"
    (synth_raw / "lit").mkdir(parents=True)
    en_path = synth_raw / "lit/en.txt"
    en_path.write_text(
        "Line one header\n"
        "Authorial prose stating unity of musical form across movements.\n\n"
        "*1) Editorial note added by translator on performance history. [A.J.S.]\n",
        encoding="utf-8",
    )
    ru_path = synth_raw / "lit/ru.txt"
    ru_path.write_text("Авторский текст: единство музыкальной формы.\n", encoding="utf-8")
    en_sha, _ = compute_file_sha256(en_path)
    ru_sha, _ = compute_file_sha256(ru_path)

    paths = ProjectPaths.from_root()
    base_bundle = load_knowledge_bundle(paths.knowledge_dir)
    src_en = SourceRecord(
        source_id="SRC_MEDTNER_MUSE_FASHION_1951_SWAN",
        title="Synthetic Witness EN",
        authors=["Test"],
        year=1951,
        source_type="author_published_writing",
        source_reliability="high",
        reliability_rationale="Synthetic unit-test text witness.",
        url_or_archive="local-test://en",
        copyright_jurisdiction="Test",
        license="Public-Domain-Test",
        redistribution_allowed=True,
        sha256=en_sha,
        local_relpath="lit/en.txt",
        material_form="digital_transcription",
        access_status="acquired_local",
        rights_note="Synthetic unit-test witness only.",
    )
    src_ru = SourceRecord(
        source_id="SRC_SYNTH_RU",
        title="Synthetic Witness RU",
        authors=["Test"],
        year=1935,
        source_type="author_published_writing",
        source_reliability="high",
        reliability_rationale="Synthetic unit-test Russian witness.",
        url_or_archive="local-test://ru",
        copyright_jurisdiction="Test",
        license="Public-Domain-Test",
        redistribution_allowed=True,
        sha256=ru_sha,
        local_relpath="lit/ru.txt",
        material_form="text_extraction_derivative",
        access_status="acquired_local",
        rights_note="Synthetic unit-test witness only.",
    )
    assert base_bundle.claims[0].review is not None
    valid_review = base_bundle.claims[0].review.model_copy(
        update={
            "print_scan_pages": ["leaf 1, p. 1"],
            "russian_original_status": "terms_checked_in_ru_text",
            "russian_source_id": "SRC_SYNTH_RU",
            "russian_terms": [RussianTermCheck(ru="единство музыкальной формы", en_rendering="unity of musical form")],
        }
    )
    valid_claim = EvidenceClaimRecord(
        claim_id="CLM_SYNTH_OK",
        source_id="SRC_MEDTNER_MUSE_FASHION_1951_SWAN",
        source_locator="p. 1 (lines L1-L2)",
        statement="Synthetic test statement.",
        evidence_type="author_statement",
        claim_certainty="probable",
        notes="verbatim_excerpt: Authorial prose stating unity of musical form across movements.",
        review=valid_review,
    )
    synth_bundle = KnowledgeBundle(
        works=[],
        sources=[src_en, src_ru],
        editions=[],
        score_locations=[],
        claims=[valid_claim],
        counterexamples=[],
        rendering_regressions=[],
        techniques=[],
    )
    res = verify_knowledge_evidence_integrity(
        synth_bundle, synth_raw, allow_missing_non_redistributable=False
    )
    assert res["verbatim_text_quotes_verified"] == 1
    assert res["russian_terms_verified_count"] == 1

    ajs_claim = valid_claim.model_copy(
        update={
            "source_locator": "p. 1 (lines L4-L4)",
            "notes": "verbatim_excerpt: Editorial note added by translator on performance history.",
        }
    )
    with pytest.raises(EvidenceVerificationError, match="translator footnote"):
        verify_knowledge_evidence_integrity(
            synth_bundle.model_copy(update={"claims": [ajs_claim]}),
            synth_raw,
            allow_missing_non_redistributable=False,
        )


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
