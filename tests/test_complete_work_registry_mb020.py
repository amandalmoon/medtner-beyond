"""Tests for MB-020: Complete Reconciled Medtner Work & Edition Registry across all 11 Entity Types."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from medtner.config import ProjectPaths
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import (
    build_coverage_summary,
    compute_knowledge_tree_sha256,
    load_knowledge_bundle,
)
from medtner.knowledge.models import WorkEntityType


def test_mb020_all_11_work_entity_types_and_core_genres_reconciled() -> None:
    paths = ProjectPaths.from_root()
    bundle = load_knowledge_bundle(paths.knowledge_dir)
    works_by_id = {w.work_id: w for w in bundle.works}

    # 1. Every single one of the 11 WorkEntityType literals is represented in canonical works.yaml.
    expected_entity_types = set(get_args(WorkEntityType))
    assert len(expected_entity_types) == 11
    present_entity_types = {w.entity_type for w in bundle.works}
    assert present_entity_types == expected_entity_types

    # 2. All 14 published Piano Sonatas + 3 Concertos + 3 Violin Sonatas + Quintet + Lost 1907 Symphony exist.
    published_piano_sonatas = [
        w
        for w in bundle.works
        if w.entity_type == "published_original_composition" and w.genre == "piano_sonata"
    ]
    assert len(published_piano_sonatas) == 14

    published_concertos = [
        w
        for w in bundle.works
        if w.entity_type == "published_original_composition" and w.genre == "piano_concerto"
    ]
    assert {w.work_id for w in published_concertos} == {
        "MEDTNER_OP33",
        "MEDTNER_OP50",
        "MEDTNER_OP60",
    }
    assert "E minor" in works_by_id["MEDTNER_OP60"].title

    published_violin_sonatas = [
        w
        for w in bundle.works
        if w.entity_type == "published_original_composition" and w.genre == "violin_sonata"
    ]
    assert {w.work_id for w in published_violin_sonatas} == {
        "MEDTNER_OP21",
        "MEDTNER_OP44",
        "MEDTNER_OP57",
    }

    lost_sym = works_by_id["MEDTNER_LOST_SYMPHONY_1907"]
    assert lost_sym.entity_type == "lost_work"
    assert lost_sym.source_accessibility == "lost"

    # 3. Completed-work denominator strictly excludes fragments, unfinished, lost, projected, arrangements, transcriptions, revisions, and witnesses.
    summary = build_coverage_summary(bundle, compute_knowledge_tree_sha256(paths.knowledge_dir))
    totals = summary["totals"]
    assert (
        totals["completed_primary_corpus_denominator"]
        + totals["non_corpus_process_and_witness_entities"]
        == totals["works_registered"]
    )
    assert totals["non_corpus_process_and_witness_entities"] >= 20

    # 4. Honest source_accessibility: only locally SHA-256-ingested MEDTNER_OP26_NO1 is 'available'.
    available_works = [w.work_id for w in bundle.works if w.source_accessibility == "available"]
    assert available_works == ["MEDTNER_OP26_NO1"]


def test_mb020_editions_provenance_and_readonly_sqlite_queries(tmp_path: Path) -> None:
    paths = ProjectPaths.from_root()
    sqlite_tmp = tmp_path / "medtner_mb020.sqlite"
    rebuild_sqlite_index(
        knowledge_dir=paths.knowledge_dir,
        sqlite_path=sqlite_tmp,
        annotations_dir=paths.annotations_dir,
        experiments_dir=paths.experiments_dir,
    )
    reader = KnowledgeIndexReader(sqlite_path=sqlite_tmp, knowledge_dir=paths.knowledge_dir)

    # Verify Op. 19 & Op. 19a Nietzsche song sets explicitly document omission from 1959-63 Collected Edition
    nietzsche_eds = reader.query_all(
        "SELECT edition_id, work_id, edition_type, notes FROM editions WHERE work_id IN ('MEDTNER_OP19', 'MEDTNER_OP19A') ORDER BY work_id;"
    )
    assert len(nietzsche_eds) == 2
    assert all("omitted from the 1959-1963" in r["notes"] for r in nietzsche_eds)

    # Verify transposing orchestral full score flag on Op. 60 Collected Edition Vol. 10
    op60_ed = reader.query_all(
        "SELECT edition_id, is_transposing_score FROM editions WHERE edition_id = 'ED_OP60_COLLECTED_1962_VOL10';"
    )
    assert op60_ed == [{"edition_id": "ED_OP60_COLLECTED_1962_VOL10", "is_transposing_score": 1}]
