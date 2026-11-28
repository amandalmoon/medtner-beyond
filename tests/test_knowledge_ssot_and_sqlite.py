"""Tests for Git YAML SSOT -> Derived Read-Only SQLite Index (Acceptance #3 & Modification #5)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
import yaml

from medtner.config import ProjectPaths
from medtner.exceptions import StaleIndexError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import load_knowledge_bundle


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _seed_isolated_ssot(knowledge_dir: Path) -> None:
    _write_yaml(
        knowledge_dir / "catalogue/works.yaml",
        {
            "works": [
                {
                    "work_id": "SYNTH_WORK_001",
                    "title": "Synthetic Test Piece (Isolated Fixture)",
                    "opus": None,
                    "entity_type": "published_original_composition",
                    "genre": "piano_miniature",
                    "status": "synthetic_fixture",
                    "composition_dates": ["2026"],
                    "source_accessibility": "available",
                    "rights_status": "public_domain_synthetic",
                    "notes": "Isolated test entry inside tmp_path.",
                }
            ]
        },
    )
    _write_yaml(
        knowledge_dir / "catalogue/sources.yaml",
        {
            "sources": [
                {
                    "source_id": "SYNTH_SRC_001",
                    "title": "Synthetic Score Witness",
                    "authors": ["Test Suite"],
                    "year": 2026,
                    "source_type": "annotated_corpus_release",
                    "source_reliability": "high",
                    "reliability_rationale": "Deterministic synthetic test fixture.",
                    "url_or_archive": "local://tests/fixtures/synthetic",
                    "copyright_jurisdiction": "US",
                    "license": "CC0-1.0",
                    "redistribution_allowed": True,
                }
            ]
        },
    )
    _write_yaml(
        knowledge_dir / "catalogue/editions.yaml",
        {
            "editions": [
                {
                    "edition_id": "SYNTH_ED_001",
                    "work_id": "SYNTH_WORK_001",
                    "source_id": "SYNTH_SRC_001",
                    "edition_type": "dcml_corpus_encoding",
                    "score_version_id": "synthetic_corpus@1.0.0",
                    "is_transposing_score": False,
                }
            ]
        },
    )
    _write_yaml(knowledge_dir / "evidence/score_locations.yaml", {"score_locations": []})
    _write_yaml(knowledge_dir / "evidence/claims.yaml", {"claims": []})
    _write_yaml(knowledge_dir / "counterexamples/counterexamples.yaml", {"counterexamples": []})
    _write_yaml(knowledge_dir / "techniques/techniques.yaml", {"techniques": []})


def test_dummy_work_and_source_indexed_and_queried_in_isolation(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    sqlite_path = tmp_path / "registry/medtner_index.sqlite"
    _seed_isolated_ssot(knowledge_dir)

    bundle, tree_sha = rebuild_sqlite_index(
        knowledge_dir=knowledge_dir,
        sqlite_path=sqlite_path,
    )
    assert len(bundle.works) == 1
    assert len(bundle.sources) == 1
    assert len(tree_sha) == 64

    reader = KnowledgeIndexReader(sqlite_path=sqlite_path, knowledge_dir=knowledge_dir)
    works = reader.query_all("SELECT work_id, title, genre FROM works WHERE work_id = ?;", ("SYNTH_WORK_001",))
    sources = reader.query_all(
        "SELECT source_id, license, source_reliability FROM sources WHERE source_id = ?;",
        ("SYNTH_SRC_001",),
    )
    editions = reader.query_all(
        "SELECT edition_id, score_version_id FROM editions WHERE work_id = ?;",
        ("SYNTH_WORK_001",),
    )

    assert works == [
        {
            "work_id": "SYNTH_WORK_001",
            "title": "Synthetic Test Piece (Isolated Fixture)",
            "genre": "piano_miniature",
        }
    ]
    assert sources == [
        {
            "source_id": "SYNTH_SRC_001",
            "license": "CC0-1.0",
            "source_reliability": "high",
        }
    ]
    assert editions == [
        {"edition_id": "SYNTH_ED_001", "score_version_id": "synthetic_corpus@1.0.0"}
    ]


def test_derived_sqlite_reader_is_strictly_readonly_and_detects_ssot_drift(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    sqlite_path = tmp_path / "registry/medtner_index.sqlite"
    _seed_isolated_ssot(knowledge_dir)
    rebuild_sqlite_index(knowledge_dir=knowledge_dir, sqlite_path=sqlite_path)

    reader = KnowledgeIndexReader(sqlite_path=sqlite_path, knowledge_dir=knowledge_dir)

    # Attempting to mutate SQLite via the reader connection must fail at the SQLite engine level.
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        with reader._connect_readonly() as conn:
            conn.execute("DELETE FROM works;")

    # Modifying canonical YAML SSOT without rebuilding SQLite must trigger StaleIndexError.
    _write_yaml(knowledge_dir / "catalogue/works.yaml", {"works": []})
    _write_yaml(knowledge_dir / "catalogue/editions.yaml", {"editions": []})

    with pytest.raises(StaleIndexError):
        reader.query_all("SELECT * FROM sources;")


def test_repository_canonical_knowledge_has_zero_synthetic_records() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)

    public_checkout = os.environ.get("MEDTNER_PUBLIC_CHECKOUT") == "1"
    for w in bundle.works:
        assert "SYNTH" not in w.work_id.upper() and "DUMMY" not in w.work_id.upper()
    for s in bundle.sources:
        assert "SYNTH" not in s.source_id.upper() and "DUMMY" not in s.source_id.upper()
        if s.local_relpath is not None:
            raw_file = paths.raw_dir / s.local_relpath
            if public_checkout and s.redistribution_allowed is not True and not raw_file.is_file():
                assert s.sha256 is not None and len(s.sha256) == 64
            else:
                assert raw_file.is_file(), f"Missing registered local raw file {raw_file}"

    claims_by_id = {c.claim_id: c for c in bundle.claims}
    unbacked_literature_slots = {
        "violin_idiom.bow_breath_and_double_stops",
        "vocal_prosody.declamatory_breath_shaping",
        "concerto_dialogue.material_exchange_state_transitions",
    }
    for tech in bundle.techniques:
        if not tech.is_engineering_construct:
            assert tech.coverage.score_verification == "unverified"
            if tech.technique_id in unbacked_literature_slots:
                assert tech.coverage.literature_verification == "unverified"
            elif tech.coverage.literature_verification in ("partially_supported", "verified"):
                supporting = [
                    claims_by_id[link.claim_id]
                    for link in tech.evidence_links
                    if link.role == "supporting"
                ]
                assert len(supporting) >= 1
                assert all(
                    c.evidence_type
                    in ("author_statement", "scholarly_analysis", "performance_observation")
                    for c in supporting
                )
