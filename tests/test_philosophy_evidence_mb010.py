"""Tests for MB-010: Primary & Scholarly Philosophy Evidence Extraction and Anti-Hallucination Guards."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from medtner.config import ProjectPaths
from medtner.evidence.cli import main as evidence_cli_main
from medtner.evidence.verifier import (
    query_technique_evidence_profile,
    verify_knowledge_evidence_integrity,
)
from medtner.exceptions import EvidenceVerificationError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import load_knowledge_bundle
from medtner.knowledge.models import (
    EvidenceClaimRecord,
    KnowledgeBundle,
    SourceRecord,
)


def test_mb010_canonical_philosophy_evidence_verifies_verbatim_quotes_and_coverage() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    summary = verify_knowledge_evidence_integrity(bundle, paths.raw_dir)

    assert summary["passed"] is True
    assert summary["sources_registered"] == 7
    assert set(summary["local_sources_sha256_verified"]) == {
        "SRC_DCML_TALES_V2_3_OP26N01",
        "SRC_KARPEYEV_2014_EIMC_THESIS",
        "SRC_MEDTNER_MUSE_FASHION_1951_SWAN",
    }
    assert summary["posthumous_mediated_sources_count"] == 1
    assert len(summary["archival_backlog_sources"]) == 3
    assert summary["claims_registered"] == 19
    assert summary["verbatim_text_quotes_verified"] == 18

    # Orthogonal 5-axis check: literature advances on backed slots while score_verification stays unverified.
    assert summary["literature_verification_axis"] == {
        "not_applicable": 1,
        "partially_supported": 4,
        "unverified": 3,
        "verified": 10,
    }
    assert summary["score_verification_axis"] == {
        "not_applicable": 1,
        "unverified": 17,
    }


def test_mb010_tampered_verbatim_quote_or_wrong_line_range_fails_closed() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)

    # 1. Mutate a single word inside verbatim_excerpt -> must fail closed.
    target_claim = bundle.claims[0]
    tampered_claim = target_claim.model_copy(
        update={
            "notes": target_claim.notes.replace(
                "common gravitation towards the centre",
                "common attraction towards the periphery",
            )
        }
    )
    tampered_bundle = bundle.model_copy(
        update={"claims": [tampered_claim, *bundle.claims[1:]]}
    )
    with pytest.raises(EvidenceVerificationError, match="Verbatim excerpt verification failed"):
        verify_knowledge_evidence_integrity(tampered_bundle, paths.raw_dir)

    # 2. Point line range to wrong lines where the quote does not appear -> must fail closed.
    wrong_lines_claim = target_claim.model_copy(
        update={"source_locator": "Preface, p. 3 (lines L10-L30)"}
    )
    wrong_lines_bundle = bundle.model_copy(
        update={"claims": [wrong_lines_claim, *bundle.claims[1:]]}
    )
    with pytest.raises(EvidenceVerificationError, match="Verbatim excerpt verification failed"):
        verify_knowledge_evidence_integrity(wrong_lines_bundle, paths.raw_dir)


def test_mb010_posthumous_mediation_guards_block_high_reliability_and_established_certainty() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)

    # 1. Attempting to promote posthumous *Daily Work* (1963) to source_reliability='high' fails closed.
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
        techniques=bundle.techniques,
    )
    with pytest.raises(EvidenceVerificationError, match="Posthumous source"):
        verify_knowledge_evidence_integrity(bad_source_bundle, paths.raw_dir)

    # 2. Attempting to promote a claim citing *Daily Work* to claim_certainty='established' fails closed.
    mutated_claims: list[EvidenceClaimRecord] = [
        c.model_copy(update={"claim_certainty": "established"})
        if c.source_id == "SRC_MEDTNER_DAILY_WORK_1963"
        else c
        for c in bundle.claims
    ]
    bad_claim_bundle = KnowledgeBundle(
        works=bundle.works,
        sources=bundle.sources,
        editions=bundle.editions,
        score_locations=bundle.score_locations,
        claims=mutated_claims,
        counterexamples=bundle.counterexamples,
        techniques=bundle.techniques,
    )
    with pytest.raises(EvidenceVerificationError, match="posthumous mediated source"):
        verify_knowledge_evidence_integrity(bad_claim_bundle, paths.raw_dir)


def test_mb010_sqlite_join_and_cli_query_expose_structured_philosophy_constraints(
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
    roles = [r["role"] for r in rows]
    assert roles.count("supporting") == 3
    assert roles.count("qualifying_scope") == 1

    profile = query_technique_evidence_profile(bundle, "eng.motivic_generative_potential_vector")
    assert profile["is_engineering_construct"] is True
    assert profile["coverage"]["literature_verification"] == "not_applicable"
    assert all(link["role"] == "qualifying_scope" for link in profile["evidence_links"])

    rc = evidence_cli_main(["query", "--technique-id", "theme.motive_kernel_germination"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "CLM_MUSE_THEME_KERNEL_EINFALL_AND_VASSALS_011" in captured


def test_mb010_evidence_package_is_platform_independent() -> None:
    paths = ProjectPaths.from_root()
    ev_dir = paths.root / "src/medtner/evidence"
    for py_file in sorted(ev_dir.glob("*.py")):
        source_text = py_file.read_text(encoding="utf-8")
        assert ".agents" not in source_text
        assert "antigravity" not in source_text.lower()
        tree = ast.parse(source_text, filename=str(py_file))
        assert tree is not None
