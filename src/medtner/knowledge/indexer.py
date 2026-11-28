"""One-way deterministic builder and read-only reader for the derived SQLite index."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from medtner import SQLITE_INDEX_SCHEMA_VERSION
from medtner.exceptions import SchemaValidationError, StaleIndexError
from medtner.knowledge.loader import compute_knowledge_tree_sha256, load_knowledge_bundle
from medtner.knowledge.models import KnowledgeBundle
from medtner.registry.ingest import compute_file_sha256

DDL_STATEMENTS: tuple[str, ...] = (
    "PRAGMA foreign_keys = ON;",
    """
    CREATE TABLE _index_metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE works (
        work_id TEXT PRIMARY KEY,
        title TEXT NOT NULL CHECK(length(trim(title)) > 0),
        opus TEXT,
        entity_type TEXT NOT NULL,
        genre TEXT NOT NULL,
        status TEXT NOT NULL,
        composition_dates_json TEXT NOT NULL,
        source_accessibility TEXT NOT NULL,
        rights_status TEXT NOT NULL,
        notes TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE sources (
        source_id TEXT PRIMARY KEY,
        title TEXT NOT NULL CHECK(length(trim(title)) > 0),
        authors_json TEXT NOT NULL,
        year INTEGER,
        source_type TEXT NOT NULL,
        source_reliability TEXT NOT NULL CHECK(source_reliability IN ('high', 'medium', 'low', 'unassessed')),
        reliability_rationale TEXT NOT NULL,
        url_or_archive TEXT NOT NULL,
        copyright_jurisdiction TEXT NOT NULL,
        license TEXT NOT NULL,
        redistribution_allowed TEXT NOT NULL,
        sha256 TEXT,
        local_relpath TEXT,
        retrieved_at TEXT,
        material_form TEXT,
        derived_from_source_id TEXT REFERENCES sources(source_id) ON DELETE RESTRICT,
        original_artifact_sha256 TEXT,
        access_status TEXT NOT NULL,
        rights_note TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE editions (
        edition_id TEXT PRIMARY KEY,
        work_id TEXT NOT NULL REFERENCES works(work_id) ON DELETE RESTRICT,
        source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE RESTRICT,
        edition_type TEXT NOT NULL,
        score_version_id TEXT NOT NULL CHECK(length(trim(score_version_id)) > 0),
        editor TEXT,
        publisher TEXT,
        pub_year INTEGER,
        is_transposing_score INTEGER NOT NULL CHECK(is_transposing_score IN (0, 1)),
        notes TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE score_locations (
        location_id TEXT PRIMARY KEY,
        work_id TEXT NOT NULL REFERENCES works(work_id) ON DELETE RESTRICT,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id) ON DELETE RESTRICT,
        score_version_id TEXT NOT NULL CHECK(length(trim(score_version_id)) > 0),
        movement_id TEXT NOT NULL,
        part_id TEXT,
        staff_number INTEGER,
        voice_id TEXT,
        measure_mc_start INTEGER NOT NULL CHECK(measure_mc_start >= 1),
        measure_mc_end INTEGER NOT NULL CHECK(measure_mc_end >= measure_mc_start),
        measure_printed_start TEXT NOT NULL CHECK(length(trim(measure_printed_start)) > 0),
        measure_printed_end TEXT NOT NULL CHECK(length(trim(measure_printed_end)) > 0),
        beat_offset_start_qn TEXT,
        beat_offset_end_qn TEXT,
        source_page INTEGER,
        source_bbox_json TEXT
    );
    """,
    """
    CREATE TABLE evidence (
        claim_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE RESTRICT,
        source_locator TEXT NOT NULL CHECK(length(trim(source_locator)) > 0),
        statement TEXT NOT NULL CHECK(length(trim(statement)) > 0),
        evidence_type TEXT NOT NULL CHECK(
            evidence_type IN (
                'author_statement',
                'score_observation',
                'performance_observation',
                'scholarly_analysis',
                'project_hypothesis',
                'engineering_construct'
            )
        ),
        claim_certainty TEXT NOT NULL CHECK(
            claim_certainty IN ('established', 'probable', 'plausible', 'speculative', 'refuted')
        ),
        applicability_scope_json TEXT NOT NULL,
        score_location_ids_json TEXT NOT NULL,
        notes TEXT NOT NULL,
        cited_via_source_id TEXT REFERENCES sources(source_id) ON DELETE RESTRICT,
        review_json TEXT,
        CHECK(NOT (evidence_type = 'project_hypothesis' AND claim_certainty IN ('established', 'probable')))
    );
    """,
    """
    CREATE TABLE techniques (
        technique_id TEXT PRIMARY KEY,
        name TEXT NOT NULL CHECK(length(trim(name)) > 0),
        category TEXT NOT NULL,
        definition TEXT NOT NULL CHECK(length(trim(definition)) > 0),
        is_engineering_construct INTEGER NOT NULL CHECK(is_engineering_construct IN (0, 1)),
        ontology_status TEXT NOT NULL,
        candidate_subtechniques_json TEXT NOT NULL,
        rule_translation_status TEXT NOT NULL,
        applicability_scope_json TEXT NOT NULL,
        preconditions_json TEXT NOT NULL,
        possible_functions_json TEXT NOT NULL,
        avoid_when_json TEXT NOT NULL,
        cov_source_accessibility TEXT NOT NULL,
        cov_literature_verification TEXT NOT NULL,
        cov_score_verification TEXT NOT NULL,
        cov_code_implementation TEXT NOT NULL,
        cov_regression_verification TEXT NOT NULL,
        detector_modules_json TEXT NOT NULL,
        generator_modules_json TEXT NOT NULL,
        test_paths_json TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE technique_evidence_links (
        technique_id TEXT NOT NULL REFERENCES techniques(technique_id) ON DELETE RESTRICT,
        claim_id TEXT NOT NULL REFERENCES evidence(claim_id) ON DELETE RESTRICT,
        role TEXT NOT NULL CHECK(role IN ('supporting', 'counterexample', 'qualifying_scope')),
        scope_note TEXT NOT NULL,
        PRIMARY KEY (technique_id, claim_id, role)
    );
    """,
    """
    CREATE TABLE counterexamples (
        counterexample_id TEXT PRIMARY KEY,
        technique_id TEXT NOT NULL REFERENCES techniques(technique_id) ON DELETE RESTRICT,
        work_id TEXT NOT NULL REFERENCES works(work_id) ON DELETE RESTRICT,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id) ON DELETE RESTRICT,
        score_location_id TEXT NOT NULL REFERENCES score_locations(location_id) ON DELETE RESTRICT,
        source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE RESTRICT,
        source_locator TEXT NOT NULL CHECK(length(trim(source_locator)) > 0),
        description TEXT NOT NULL,
        rule_qualification TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE rendering_regressions (
        regression_id TEXT PRIMARY KEY,
        work_id TEXT NOT NULL REFERENCES works(work_id) ON DELETE RESTRICT,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id) ON DELETE RESTRICT,
        score_location_id TEXT NOT NULL REFERENCES score_locations(location_id) ON DELETE RESTRICT,
        symbolic_accuracy_status TEXT NOT NULL,
        acoustic_render_timing_status TEXT NOT NULL,
        renderer_tool TEXT NOT NULL,
        observed_onset_drift_qn TEXT NOT NULL,
        target_evaluation_tickets_json TEXT NOT NULL,
        summary TEXT NOT NULL,
        mitigation_policy TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE annotations (
        annotation_id TEXT PRIMARY KEY,
        work_id TEXT NOT NULL REFERENCES works(work_id) ON DELETE RESTRICT,
        edition_id TEXT NOT NULL REFERENCES editions(edition_id) ON DELETE RESTRICT,
        score_version_id TEXT NOT NULL,
        layer TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        schema_version TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE experiments (
        experiment_id TEXT PRIMARY KEY,
        ticket_id TEXT NOT NULL,
        parent_artifact_sha256 TEXT,
        config_json TEXT NOT NULL,
        metrics_json TEXT NOT NULL,
        gate_passed INTEGER NOT NULL CHECK(gate_passed IN (0, 1)),
        created_at TEXT NOT NULL
    );
    """,
)


def _json_str(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _load_optional_json_records(directory: Path | None) -> list[dict[str, Any]]:
    if directory is None or not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            records.extend(payload)
        elif isinstance(payload, dict):
            records.append(payload)
    return records


def compute_derived_inputs_sha256(
    *,
    knowledge_tree_sha256: str,
    annotations_dir: Path | None = None,
    experiments_dir: Path | None = None,
    analyses_dir: Path | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over SSOT YAML + all indexed annotation/analysis/experiment JSON files (KB-02)."""
    entries: list[str] = [f"knowledge_tree:{knowledge_tree_sha256}"]
    if annotations_dir is not None and annotations_dir.is_dir():
        for p in sorted(annotations_dir.rglob("*.json")):
            if p.is_file():
                f_sha, _ = compute_file_sha256(p)
                entries.append(f"ann:{p.relative_to(annotations_dir).as_posix()}:{f_sha}")
    if analyses_dir is not None and analyses_dir.is_dir():
        for p in sorted(analyses_dir.rglob("work_analysis_bundle.json")):
            if p.is_file():
                f_sha, _ = compute_file_sha256(p)
                entries.append(f"analysis:{p.relative_to(analyses_dir).as_posix()}:{f_sha}")
    if experiments_dir is not None and experiments_dir.is_dir():
        for p in sorted(experiments_dir.glob("*.json")):
            if p.is_file():
                f_sha, _ = compute_file_sha256(p)
                entries.append(f"exp:{p.relative_to(experiments_dir).as_posix()}:{f_sha}")
    joined = "\n".join(entries).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def rebuild_sqlite_index(
    *,
    knowledge_dir: Path,
    sqlite_path: Path,
    annotations_dir: Path | None = None,
    experiments_dir: Path | None = None,
    analyses_dir: Path | None = None,
) -> tuple[KnowledgeBundle, str]:
    """Deterministically rebuild the derived SQLite index from canonical YAML SSOT and indexed JSON bundles."""
    bundle = load_knowledge_bundle(knowledge_dir)
    tree_sha256 = compute_knowledge_tree_sha256(knowledge_dir)
    derived_inputs_sha256 = compute_derived_inputs_sha256(
        knowledge_tree_sha256=tree_sha256,
        annotations_dir=annotations_dir,
        experiments_dir=experiments_dir,
        analyses_dir=analyses_dir,
    )

    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = sqlite_path.parent / f".{sqlite_path.name}.{uuid.uuid4().hex}.tmp"

    try:
        conn = sqlite3.connect(str(tmp_db))
        try:
            for ddl in DDL_STATEMENTS:
                conn.executescript(ddl)
            conn.execute("PRAGMA foreign_keys = ON;")

            with conn:
                conn.executemany(
                    "INSERT INTO _index_metadata (key, value) VALUES (?, ?);",
                    [
                        ("schema_version", SQLITE_INDEX_SCHEMA_VERSION),
                        ("knowledge_tree_sha256", tree_sha256),
                        ("derived_inputs_sha256", derived_inputs_sha256),
                        ("indexed_annotations_flag", "1" if annotations_dir is not None else "0"),
                        ("indexed_experiments_flag", "1" if experiments_dir is not None else "0"),
                        ("indexed_analyses_flag", "1" if analyses_dir is not None else "0"),
                        ("built_at_utc", datetime.now(timezone.utc).isoformat()),
                    ],
                )

                for w in bundle.works:
                    conn.execute(
                        """
                        INSERT INTO works (
                            work_id, title, opus, entity_type, genre, status,
                            composition_dates_json, source_accessibility, rights_status, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            w.work_id,
                            w.title,
                            w.opus,
                            w.entity_type,
                            w.genre,
                            w.status,
                            _json_str(w.composition_dates),
                            w.source_accessibility,
                            w.rights_status,
                            w.notes,
                        ),
                    )

                # Insert parent sources before derived sources so self-referential FK passes
                ordered_sources = sorted(
                    bundle.sources,
                    key=lambda item: (1 if item.derived_from_source_id else 0, item.source_id),
                )
                for s in ordered_sources:
                    conn.execute(
                        """
                        INSERT INTO sources (
                            source_id, title, authors_json, year, source_type,
                            source_reliability, reliability_rationale, url_or_archive,
                            copyright_jurisdiction, license, redistribution_allowed,
                            sha256, local_relpath, retrieved_at,
                            material_form, derived_from_source_id, original_artifact_sha256,
                            access_status, rights_note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            s.source_id,
                            s.title,
                            _json_str(s.authors),
                            s.year,
                            s.source_type,
                            s.source_reliability,
                            s.reliability_rationale,
                            s.url_or_archive,
                            s.copyright_jurisdiction,
                            s.license,
                            str(s.redistribution_allowed),
                            s.sha256,
                            s.local_relpath,
                            s.retrieved_at,
                            s.material_form,
                            s.derived_from_source_id,
                            s.original_artifact_sha256,
                            s.access_status,
                            s.rights_note,
                        ),
                    )

                for ed in bundle.editions:
                    conn.execute(
                        """
                        INSERT INTO editions (
                            edition_id, work_id, source_id, edition_type,
                            score_version_id, editor, publisher, pub_year,
                            is_transposing_score, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ed.edition_id,
                            ed.work_id,
                            ed.source_id,
                            ed.edition_type,
                            ed.score_version_id,
                            ed.editor,
                            ed.publisher,
                            ed.pub_year,
                            1 if ed.is_transposing_score else 0,
                            ed.notes,
                        ),
                    )

                for loc in bundle.score_locations:
                    conn.execute(
                        """
                        INSERT INTO score_locations (
                            location_id, work_id, edition_id, score_version_id,
                            movement_id, part_id, staff_number, voice_id,
                            measure_mc_start, measure_mc_end,
                            measure_printed_start, measure_printed_end,
                            beat_offset_start_qn, beat_offset_end_qn,
                            source_page, source_bbox_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            loc.location_id,
                            loc.work_id,
                            loc.edition_id,
                            loc.score_version_id,
                            loc.movement_id,
                            loc.part_id,
                            loc.staff_number,
                            loc.voice_id,
                            loc.measure_mc_start,
                            loc.measure_mc_end,
                            loc.measure_printed_start,
                            loc.measure_printed_end,
                            loc.beat_offset_start_qn,
                            loc.beat_offset_end_qn,
                            loc.source_page,
                            _json_str(loc.source_bbox) if loc.source_bbox else None,
                        ),
                    )

                for cl in bundle.claims:
                    conn.execute(
                        """
                        INSERT INTO evidence (
                            claim_id, source_id, source_locator, statement,
                            evidence_type, claim_certainty, applicability_scope_json,
                            score_location_ids_json, notes, cited_via_source_id, review_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            cl.claim_id,
                            cl.source_id,
                            cl.source_locator,
                            cl.statement,
                            cl.evidence_type,
                            cl.claim_certainty,
                            _json_str(cl.applicability_scope.model_dump(mode="json")),
                            _json_str(cl.score_location_ids),
                            cl.notes,
                            cl.cited_via_source_id,
                            _json_str(cl.review.model_dump(mode="json")) if cl.review else None,
                        ),
                    )

                for t in bundle.techniques:
                    cov = t.coverage
                    conn.execute(
                        """
                        INSERT INTO techniques (
                            technique_id, name, category, definition,
                            is_engineering_construct, ontology_status,
                            candidate_subtechniques_json, rule_translation_status,
                            applicability_scope_json,
                            preconditions_json, possible_functions_json, avoid_when_json,
                            cov_source_accessibility, cov_literature_verification,
                            cov_score_verification, cov_code_implementation,
                            cov_regression_verification,
                            detector_modules_json, generator_modules_json, test_paths_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            t.technique_id,
                            t.name,
                            t.category,
                            t.definition,
                            1 if t.is_engineering_construct else 0,
                            t.ontology_status,
                            _json_str(t.candidate_subtechniques),
                            t.rule_translation_status,
                            _json_str(t.applicability_scope.model_dump(mode="json")),
                            _json_str(t.preconditions),
                            _json_str(t.possible_functions),
                            _json_str(t.avoid_when),
                            cov.source_accessibility,
                            cov.literature_verification,
                            cov.score_verification,
                            cov.code_implementation,
                            cov.regression_verification,
                            _json_str(t.detector_modules),
                            _json_str(t.generator_modules),
                            _json_str(t.test_paths),
                        ),
                    )
                    for link in t.evidence_links:
                        conn.execute(
                            """
                            INSERT INTO technique_evidence_links (
                                technique_id, claim_id, role, scope_note
                            ) VALUES (?, ?, ?, ?);
                            """,
                            (t.technique_id, link.claim_id, link.role, link.scope_note),
                        )

                for cx in bundle.counterexamples:
                    conn.execute(
                        """
                        INSERT INTO counterexamples (
                            counterexample_id, technique_id, work_id, edition_id,
                            score_location_id, source_id, source_locator,
                            description, rule_qualification
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            cx.counterexample_id,
                            cx.technique_id,
                            cx.work_id,
                            cx.edition_id,
                            cx.score_location_id,
                            cx.source_id,
                            cx.source_locator,
                            cx.description,
                            cx.rule_qualification,
                        ),
                    )

                for reg in bundle.rendering_regressions:
                    conn.execute(
                        """
                        INSERT INTO rendering_regressions (
                            regression_id, work_id, edition_id, score_location_id,
                            symbolic_accuracy_status, acoustic_render_timing_status,
                            renderer_tool, observed_onset_drift_qn,
                            target_evaluation_tickets_json, summary, mitigation_policy
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            reg.regression_id,
                            reg.work_id,
                            reg.edition_id,
                            reg.score_location_id,
                            reg.symbolic_accuracy_status,
                            reg.acoustic_render_timing_status,
                            reg.renderer_tool,
                            reg.observed_onset_drift_qn,
                            _json_str(reg.target_evaluation_tickets),
                            reg.summary,
                            reg.mitigation_policy,
                        ),
                    )

                for ann in _load_optional_json_records(annotations_dir):
                    ann_id = ann.get("annotation_id") or ann.get("benchmark_id")
                    if not ann_id:
                        continue
                    conn.execute(
                        """
                        INSERT INTO annotations (
                            annotation_id, work_id, edition_id, score_version_id,
                            layer, payload_json, schema_version, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ann_id,
                            ann["work_id"],
                            ann["edition_id"],
                            ann["score_version_id"],
                            ann.get("layer") or "motif_benchmark",
                            _json_str(ann.get("payload", ann)),
                            ann.get("schema_version") or "1.0.0",
                            ann.get("created_at") or "2026-11-28T00:00:00Z",
                        ),
                    )

                if analyses_dir is not None and analyses_dir.is_dir():
                    for bpath in sorted(analyses_dir.rglob("work_analysis_bundle.json")):
                        b_raw = json.loads(bpath.read_text(encoding="utf-8"))
                        if b_raw.get("is_synthetic_fixture") is True:
                            continue
                        wu = b_raw.get("work_unit") or {}
                        b_sha, _ = compute_file_sha256(bpath)
                        rel_bpath = (
                            bpath.resolve().relative_to(knowledge_dir.resolve().parent).as_posix()
                            if knowledge_dir.resolve().parent in bpath.resolve().parents
                            else bpath.name
                        )
                        real_score_ver = (
                            wu.get("primary_score_version_id")
                            if wu.get("primary_score_version_id")
                            and wu.get("primary_score_version_id") != "unspecified"
                            else f"{wu.get('primary_edition_id', 'unknown')}@unindexed"
                        )
                        index_payload = {
                            "bundle_id": b_raw["bundle_id"],
                            "gate_level": b_raw.get("gate_level"),
                            "engine_version": b_raw.get("engine_version"),
                            "bundle_relpath": rel_bpath,
                            "bundle_file_sha256": b_sha,
                            "source_file_sha256": b_raw.get("source_file_sha256"),
                            "canonical_score_sha256": b_raw.get("canonical_score_sha256"),
                            "reference_annotation_mode": b_raw.get("reference_annotation_mode"),
                            "discovered_motif_ids": [
                                m["family_id"] for m in b_raw.get("discovered_motifs", [])
                            ],
                            "deep_event_ids": [
                                d["record_id"] for d in b_raw.get("deep_event_analyses", [])
                            ],
                            "choice_study_ids": [
                                s["study_id"] for s in b_raw.get("compositional_choice_studies", [])
                            ],
                            "audit_summary": b_raw.get("audit_summary", {}),
                        }
                        conn.execute(
                            """
                            INSERT INTO annotations (
                                annotation_id, work_id, edition_id, score_version_id,
                                layer, payload_json, schema_version, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                b_raw["bundle_id"],
                                wu["parent_work_id"],
                                wu["primary_edition_id"],
                                real_score_ver,
                                "work_analysis_bundle",
                                _json_str(index_payload),
                                b_raw.get("schema_version") or "1.0.0",
                                f"sha256:{b_sha[:16]}",
                            ),
                        )

                for exp in _load_optional_json_records(experiments_dir):
                    conn.execute(
                        """
                        INSERT INTO experiments (
                            experiment_id, ticket_id, parent_artifact_sha256,
                            config_json, metrics_json, gate_passed, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            exp["experiment_id"],
                            exp["ticket_id"],
                            exp.get("parent_artifact_sha256"),
                            _json_str(exp.get("config", {})),
                            _json_str(exp.get("metrics", {})),
                            1 if exp.get("gate_passed") else 0,
                            exp["created_at"],
                        ),
                    )

            fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_violations:
                raise SchemaValidationError(f"SQLite foreign_key_check failed: {fk_violations}")
        finally:
            conn.close()

        os.replace(tmp_db, sqlite_path)
    finally:
        if tmp_db.exists():
            tmp_db.unlink(missing_ok=True)

    return bundle, tree_sha256


class KnowledgeIndexReader:
    """Read-only SQLite query client enforcing sync with canonical YAML SSOT and indexed JSON bundles (KB-02)."""

    def __init__(
        self,
        *,
        sqlite_path: Path,
        knowledge_dir: Path,
        annotations_dir: Path | None = None,
        experiments_dir: Path | None = None,
        analyses_dir: Path | None = None,
    ) -> None:
        self.sqlite_path = sqlite_path.resolve()
        self.knowledge_dir = knowledge_dir.resolve()
        self.annotations_dir = annotations_dir.resolve() if annotations_dir is not None else None
        self.experiments_dir = experiments_dir.resolve() if experiments_dir is not None else None
        self.analyses_dir = analyses_dir.resolve() if analyses_dir is not None else None

    def _connect_readonly(self) -> sqlite3.Connection:
        if not self.sqlite_path.is_file():
            raise StaleIndexError(
                f"Derived SQLite index does not exist at {self.sqlite_path}. "
                "Run 'python -m medtner.knowledge.cli build-index'."
            )
        posix_path = self.sqlite_path.as_posix()
        if not posix_path.startswith("/"):
            uri_path = "/" + quote(posix_path, safe="/:")
        else:
            uri_path = quote(posix_path, safe="/:")
        uri = f"file:{uri_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def assert_in_sync(self) -> str:
        """Verify the SQLite index matches both canonical YAML SSOT and all indexed derived JSON artifacts (KB-02)."""
        expected_sha = compute_knowledge_tree_sha256(self.knowledge_dir)
        with self._connect_readonly() as conn:
            meta = {
                r["key"]: r["value"]
                for r in conn.execute("SELECT key, value FROM _index_metadata;").fetchall()
            }
            actual_tree = meta.get("knowledge_tree_sha256")
            if actual_tree != expected_sha:
                raise StaleIndexError(
                    f"Derived SQLite index hash ({actual_tree}) mismatches canonical YAML SSOT "
                    f"({expected_sha}). Rebuild the index rather than editing SQLite directly."
                )

            # Check derived_inputs_sha256 if directories were indexed or explicitly passed
            repo_root = self.knowledge_dir.parent
            eff_ann = self.annotations_dir
            if eff_ann is None and meta.get("indexed_annotations_flag") == "1":
                cand = repo_root / "data/annotations"
                if cand.is_dir():
                    eff_ann = cand
            eff_exp = self.experiments_dir
            if eff_exp is None and meta.get("indexed_experiments_flag") == "1":
                cand = repo_root / "experiments"
                if cand.is_dir():
                    eff_exp = cand
            eff_ana = self.analyses_dir
            if eff_ana is None and meta.get("indexed_analyses_flag") == "1":
                cand = repo_root / "data/analyses"
                if cand.is_dir():
                    eff_ana = cand

            if "derived_inputs_sha256" in meta and any(
                d is not None for d in (eff_ann, eff_exp, eff_ana)
            ):
                expected_derived = compute_derived_inputs_sha256(
                    knowledge_tree_sha256=expected_sha,
                    annotations_dir=eff_ann,
                    experiments_dir=eff_exp,
                    analyses_dir=eff_ana,
                )
                actual_derived = meta.get("derived_inputs_sha256")
                if actual_derived != expected_derived:
                    raise StaleIndexError(
                        f"Derived SQLite index derived_inputs_sha256 ({actual_derived}) mismatches "
                        f"current analysis/annotation/experiment files ({expected_derived}). "
                        "Run 'python -m medtner.knowledge.cli build-index'."
                    )
        return expected_sha

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SELECT query after verifying SSOT freshness."""
        self.assert_in_sync()
        with self._connect_readonly() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
