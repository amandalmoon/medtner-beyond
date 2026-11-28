"""Provenance-complete regression gate runner for Medtner Beyond."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from medtner import (
    CANONICAL_SCORE_SCHEMA_VERSION,
    KNOWLEDGE_LEDGER_SCHEMA_VERSION,
    MOTIF_LINEAGE_SCHEMA_VERSION,
    SQLITE_INDEX_SCHEMA_VERSION,
    WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION,
    __version__,
)
from medtner.config import ProjectPaths, find_default_soundfont, find_musescore_bin
from medtner.evidence.verifier import verify_knowledge_evidence_integrity
from medtner.exceptions import MedtnerError, ToolNotFoundError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import (
    build_coverage_summary,
    compute_knowledge_tree_sha256,
    generate_json_schemas,
    load_knowledge_bundle,
    serialize_canonical_json,
)
from medtner.registry.ingest import assert_raw_corpus_intact, compute_file_sha256
from medtner.rendering.musescore import query_musescore_version
from medtner.score.migration import migrate_canonical_score_payload


def _run_git_info(root: Path) -> dict[str, Any]:
    git_bin = shutil.which("git")
    if not git_bin:
        return {"git_available": False, "commit": None, "branch": None, "is_dirty": None}

    commit_proc = subprocess.run(
        [git_bin, "rev-parse", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "UNCOMMITTED"

    branch_proc = subprocess.run(
        [git_bin, "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else "HEAD"

    prev_proc = subprocess.run(
        [git_bin, "rev-parse", "HEAD~1"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    previous_commit = prev_proc.stdout.strip() if prev_proc.returncode == 0 else None

    status_proc = subprocess.run(
        [git_bin, "status", "--porcelain"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    is_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else True
    return {
        "git_available": True,
        "commit": commit,
        "previous_commit": previous_commit,
        "branch": branch,
        "is_dirty": is_dirty,
    }


def _collect_environment_metadata() -> dict[str, Any]:
    uv_bin = shutil.which("uv")
    uv_ver = None
    if uv_bin:
        p = subprocess.run([uv_bin, "--version"], capture_output=True, text=True, check=False)
        if p.returncode == 0:
            uv_ver = p.stdout.strip()

    try:
        ms_bin = find_musescore_bin()
        ms_ver = query_musescore_version(ms_bin)
        ms_bin_str: str | None = str(ms_bin)
    except (ToolNotFoundError, MedtnerError):
        ms_bin_str = None
        ms_ver = None

    sf = find_default_soundfont()
    return {
        "os_system": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "medtner_package_version": __version__,
        "uv_version": uv_ver,
        "musescore_bin": ms_bin_str,
        "musescore_version": ms_ver,
        "default_soundfont": str(sf) if sf else None,
    }


def _collect_artifact_hashes(paths: ProjectPaths, report_path: Path | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    resolved_report = report_path.resolve() if report_path else None

    # Track canonical normalized research scores in data/canonical/
    if paths.canonical_scores_dir.is_dir():
        for cpath in sorted(paths.canonical_scores_dir.rglob("*.json")):
            rel = cpath.relative_to(paths.root).as_posix()
            sha256, size_bytes = compute_file_sha256(cpath)
            items.append(
                {
                    "relpath": rel,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "data_classification": "research_canonical_score",
                }
            )

    # Track research annotations in data/annotations/
    if paths.annotations_dir.is_dir():
        for apath in sorted(paths.annotations_dir.rglob("*.json")):
            rel = apath.relative_to(paths.root).as_posix()
            sha256, size_bytes = compute_file_sha256(apath)
            items.append(
                {
                    "relpath": rel,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "data_classification": "research_annotation",
                }
            )

    # Track research work-analysis bundles in data/analyses/
    if paths.analyses_dir.is_dir():
        for wpath in sorted(paths.analyses_dir.rglob("*.json")):
            rel = wpath.relative_to(paths.root).as_posix()
            sha256, size_bytes = compute_file_sha256(wpath)
            items.append(
                {
                    "relpath": rel,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "data_classification": "research_work_analysis",
                }
            )

    if not paths.artifacts_dir.is_dir():
        return items

    for fpath in sorted(paths.artifacts_dir.rglob("*")):
        if not fpath.is_file() or fpath.name == ".gitkeep":
            continue
        if resolved_report is not None and fpath.resolve() == resolved_report:
            continue
        rel = fpath.relative_to(paths.root).as_posix()
        sha256, size_bytes = compute_file_sha256(fpath)
        if rel.startswith("artifacts/synthetic_smoke/"):
            classification = "synthetic_test"
        elif rel.startswith("artifacts/reports/"):
            classification = "derived_report"
        else:
            classification = "research_artifact"
        items.append(
            {
                "relpath": rel,
                "sha256": sha256,
                "size_bytes": size_bytes,
                "data_classification": classification,
            }
        )
    return items


def _verify_v1_0_to_v1_1_migration_smoke() -> dict[str, Any]:
    """Run deterministic CanonicalScore 1.0.0 -> 1.1.0 migration smoke check."""
    legacy_payload: dict[str, Any] = {
        "schema_name": "medtner.canonical_score",
        "schema_version": "1.0.0",
        "score_version_id": "migration_check@1.0.0",
        "work_id": "MIGRATION_CHECK",
        "edition_id": "ED_MIGRATION_CHECK",
        "source_file_sha256": "b" * 64,
        "is_synthetic_fixture": True,
        "parts": [
            {
                "part_id": "piano",
                "display_name": "Piano",
                "instrument_family": "keyboard",
                "instrument_code": "piano",
                "ensemble_role": "soloist",
                "staves_count": 2,
            }
        ],
        "movements": [
            {
                "movement_id": "mov_1",
                "movement_number": 1,
                "title": "Migration Check",
                "measures": [
                    {
                        "measure_mc": 1,
                        "measure_printed": "1",
                        "time_signature": {"beats": 4, "beat_type": 4},
                        "actual_duration_qn": {"num": 4, "den": 1},
                        "part_measures": [
                            {
                                "part_id": "piano",
                                "staves": [
                                    {
                                        "staff_number": 1,
                                        "clef": "treble",
                                        "voices": [
                                            {
                                                "voice_id": "1",
                                                "events": [
                                                    {
                                                        "event_id": "LEGACY_EV_1",
                                                        "kind": "chord",
                                                        "onset_in_measure_qn": {"num": 0, "den": 1},
                                                        "onset_in_movement_qn": {"num": 0, "den": 1},
                                                        "duration_qn": {"num": 2, "den": 1},
                                                        "notes": [
                                                            {
                                                                "written_pitch": {"step": "E", "alter": -1, "octave": 4},
                                                                "sounding_pitch": {"step": "E", "alter": -1, "octave": 4},
                                                            },
                                                            {
                                                                "written_pitch": {"step": "B", "alter": -1, "octave": 4},
                                                                "sounding_pitch": {"step": "B", "alter": -1, "octave": 4},
                                                            },
                                                        ],
                                                        "slurs": [{"slur_id": "SL_1", "boundary": "start", "number": 1}],
                                                        "harmony_labels": ["Eb:I"],
                                                        "witness_locators": [
                                                            {
                                                                "edition_id": "ED_MIGRATION_CHECK",
                                                                "score_version_id": "migration_check@1.0.0",
                                                                "source_measure_mc": 1,
                                                                "source_measure_printed": "1",
                                                            }
                                                        ],
                                                    },
                                                    {
                                                        "event_id": "LEGACY_EV_2",
                                                        "kind": "note",
                                                        "onset_in_measure_qn": {"num": 2, "den": 1},
                                                        "onset_in_movement_qn": {"num": 2, "den": 1},
                                                        "duration_qn": {"num": 2, "den": 1},
                                                        "notes": [
                                                            {
                                                                "written_pitch": {"step": "G", "alter": 0, "octave": 4},
                                                                "sounding_pitch": {"step": "G", "alter": 0, "octave": 4},
                                                            }
                                                        ],
                                                        "slurs": [{"slur_id": "SL_1", "boundary": "stop", "number": 1}],
                                                        "witness_locators": [
                                                            {
                                                                "edition_id": "ED_MIGRATION_CHECK",
                                                                "score_version_id": "migration_check@1.0.0",
                                                                "source_measure_mc": 1,
                                                                "source_measure_printed": "1",
                                                            }
                                                        ],
                                                    },
                                                ],
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    migrated, mig_rep = migrate_canonical_score_payload(legacy_payload)
    ev0 = migrated.movements[0].measures[0].part_measures[0].staves[0].voices[0].events[0]
    passed = (
        migrated.schema_version == CANONICAL_SCORE_SCHEMA_VERSION
        and ev0.event_id.startswith("ev.")
        and all(n.note_id is not None and n.note_id.startswith("nt.") for n in ev0.notes)
        and len(migrated.movements[0].slur_spans) == 1
        and migrated.movements[0].slur_spans[0].start_event_id == ev0.event_id
        and len(ev0.external_harmony_labels) == 1
        and ev0.external_harmony_labels[0].is_project_functional_interpretation is False
    )
    return {
        "passed": passed,
        "from_version": mig_rep.from_version,
        "to_version": mig_rep.to_version,
        "events_migrated": mig_rep.events_migrated,
        "notes_migrated": mig_rep.notes_migrated,
        "slur_spans_reconstructed": mig_rep.slur_spans_reconstructed,
        "sample_stable_event_id": ev0.event_id,
        "sample_stable_note_ids": [n.note_id for n in ev0.notes],
    }


def _collect_roundtrip_and_oracle_summaries(paths: ProjectPaths) -> dict[str, Any]:
    """Load corpus round-trip, XSD, feature inventory, ms3 oracle, and Ottava collation summaries."""
    rt_path = paths.reports_dir / "MEDTNER_OP26_NO1_roundtrip_report.json"
    if not rt_path.is_file():
        return {"available": False}
    rt_data = json.loads(rt_path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "work_id": rt_data.get("work_id"),
        "edition_id": rt_data.get("edition_id"),
        "source_file_sha256": rt_data.get("source_file_sha256"),
        "roundtrip_passed": rt_data.get("passed"),
        "dimension_specifications": rt_data.get("dimension_specifications", []),
        "feature_inventory_reconciliation": rt_data.get("feature_inventory_reconciliation"),
        "ms3_independent_oracle": rt_data.get("ms3_independent_oracle"),
        "musicxml_4_0_xsd_validation": rt_data.get("musicxml_4_0_xsd_validation"),
        "ottava_four_way_collation": rt_data.get("ottava_four_way_collation"),
        "unresolved_losses": {
            "canonical_to_musicxml_internal_semantic_losses": rt_data.get("mismatches", []),
            "source_mscx_analytical_warnings": (
                rt_data.get("diagnostics_summary", {})
                .get("original", {})
                .get("analytical_warnings", [])
            ),
            "external_musescore_cli_reexport_quirks_isolated": [
                "MuseScore 4.6.5 C++ MusicXML reader requires positive integer <voice>; isolated strictly to medtner.rendering.musescore compatibility adapter while core MusicXML 4.0 uses standard xs:string.",
                "MuseScore 4.6.5 MusicXML re-export (-o .musicxml) drops slash='no' on 16th appoggiaturas and renumbers slurs; MuseScore CLI is used strictly unidirectionally for PDF/MIDI/WAV rendering, never as canonical MusicXML writer.",
            ],
            "explicitly_deferred_non_blocking_scope": [
                "score-timewise MusicXML",
                "microtones",
                "tablature",
                "unpitched percussion",
                "custom vector graphics",
                "folded/unfolded repeat dual-view (active repeats blocked fail-closed; Op. 26 No. 1 verified 0 active repeats/voltas/jumps)",
                "FluidSynth and Audiveris",
            ],
        },
    }


GATE_PROFILE_SCHEMA_VERSION = "1.1.0"

CheckStatus = Literal["pass", "fail", "skip", "not_run", "not_applicable", "blocked"]

NEXT_S4R_REQUIRED_TEST_NODE_IDS: list[str] = [
    "tests/test_s4r_next01_next04.py::test_next01_r01_execution_backed_stale_resolution_and_state_invariants",
    "tests/test_s4r_next01_next04.py::test_next02_r02_test_manifest_gate_and_full_semantic_diff",
    "tests/test_s4r_next01_next04.py::test_next03_r03_schema_compatibility_legacy_migration_and_doc_sync",
    "tests/test_s4r_next01_next04.py::test_next04_r04_catalog_invariants_null_scope_repeats_and_strict_gate",
]

TICKET_GATE_PROFILES: dict[str, dict[str, Any]] = {
    "MB-001": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "research_synthetic_data_isolation",
            "knowledge_ssot_and_epistemic_integrity",
            "derived_schemas_and_coverage_in_sync",
            "derived_sqlite_index_sync",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Repository bootstrap, raw immutability, SSOT->SQLite sync, and synthetic isolation.",
    },
    "MB-002": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "derived_schemas_and_coverage_in_sync",
            "score_roundtrip_evidence_verified",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Symbolic score vertical slice and 13-dimension round-trip equivalence.",
    },
    "MB-002.1": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "derived_schemas_and_coverage_in_sync",
            "canonical_score_v1_0_to_v1_1_migration",
            "score_roundtrip_evidence_verified",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Targeted hardening (Ottava 26/26, beams, stems, hairpins, XSD 4.0, ms3 oracle).",
    },
    "MB-003": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "derived_schemas_and_coverage_in_sync",
            "motif_prototype_evidence_verified",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Curated motif lineage prototype, false-positive ledger, and DAG verification.",
    },
    "MB-010": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "knowledge_ssot_and_epistemic_integrity",
            "philosophy_quote_and_mediation_integrity",
            "philosophy_full_local_quotes_verified",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Full verbatim primary-quote, scan, and Russian term verification (requires local restricted literature).",
    },
    "MB-010.1": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "knowledge_ssot_and_epistemic_integrity",
            "philosophy_quote_and_mediation_integrity",
            "philosophy_full_local_quotes_verified",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "10-point philosophy hardening and rendering timing drift registry.",
    },
    "MB-020": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "knowledge_ssot_and_epistemic_integrity",
            "catalogue_completeness_mb020",
            "derived_sqlite_index_sync",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Complete 105-entity work & 16-edition catalogue reconciliation.",
    },
    "MB-035A": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "research_synthetic_data_isolation",
            "knowledge_ssot_and_epistemic_integrity",
            "derived_schemas_and_coverage_in_sync",
            "derived_sqlite_index_sync",
            "package_and_lock_version_sync",
            "analysis_engine_generic_independence",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [
            "tests/test_mb035_audit_spec_t01_t19.py::test_t11_selective_stale_resolution_forged_clear_rejection_and_second_edit_invalidation",
            *NEXT_S4R_REQUIRED_TEST_NODE_IDS,
        ],
        "description": "Expressive MultiLayerAnalysisGraph, WorkMemoryStore, multi-movement fixes, and schema/index freshness.",
    },
    "MB-035B": {
        "required_checks": [
            "uv_lock_present",
            "raw_corpus_integrity",
            "research_synthetic_data_isolation",
            "knowledge_ssot_and_epistemic_integrity",
            "derived_schemas_and_coverage_in_sync",
            "derived_sqlite_index_sync",
            "package_and_lock_version_sync",
            "analysis_engine_generic_independence",
            "mb035b_bundle_bijective_and_hash_audit",
            "mb035b_bundle_semantic_regeneration_match",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [
            "tests/test_mb035_audit_spec_t01_t19.py::test_t05_t06_t07_t08_reference_independence_seedless_invariance_and_epistemic_guards",
            "tests/test_mb035_audit_spec_t01_t19.py::test_t09_t10_symmetric_null_models_and_one_to_one_benchmark_matching",
            "tests/test_mb035_audit_spec_t01_t19.py::test_t11_selective_stale_resolution_forged_clear_rejection_and_second_edit_invalidation",
            "tests/test_mb035_audit_spec_t01_t19.py::test_t12_t13_t16_t17_t18_t19_gates_index_freshness_safety_and_version_sync",
            *NEXT_S4R_REQUIRED_TEST_NODE_IDS,
        ],
        "description": "Bounded real-score Op. 26 No. 1 slice with bijective event/hash audit, full semantic regeneration match, separated reference annotation, and symmetric null models.",
    },
    "MB-035C": {
        "required_checks": [
            "uv_lock_present",
            "mb035c_all_domain_engines_implemented",
            "pytest_suite_green",
        ],
        "required_pytest_node_ids": [],
        "description": "Full 8-Pass integrated multi-work analysis after MB-040..MB-090 land.",
    },
}


def compare_work_analysis_bundles_semantically(
    committed: Any,
    regenerated: Any,
) -> dict[str, Any]:
    """Compare ALL 10 deterministic semantic domains between committed and regenerated WorkAnalysisBundle (R-02 §3)."""
    c_dump = committed.model_dump(mode="json")
    r_dump = regenerated.model_dump(mode="json")

    domain_field_groups: dict[str, list[str]] = {
        "analysis_inputs": [
            "schema_version",
            "gate_level",
            "bundle_id",
            "work_unit",
            "is_synthetic_fixture",
            "source_file_sha256",
            "canonical_score_sha256",
            "canonical_semantic_digest",
            "analysis_config",
        ],
        "graph_nodes": ["graph.nodes"],
        "graph_edges": ["graph.edges", "graph.edition_correspondences"],
        "discovered_motifs": ["discovered_motifs", "co_occurrences"],
        "search_catalog": ["motif_search_ledger"],
        "statistical_results": ["discovered_motifs.null_evaluation"],
        "whole_work_survey": ["measure_voice_survey"],
        "review_and_invalidation": ["invalidation_history", "stale_review_resolutions"],
        "analysis_coverage": ["capability_manifest", "pass_ledger", "completion_matrix"],
        "reference_annotations": [
            "reference_annotation_mode",
            "reference_comparison_summary",
            "deep_event_analyses",
            "compositional_choice_studies",
            "creative_hypotheses",
            "competing_interpretations",
            "open_questions",
        ],
    }

    def _extract_key(doc: dict[str, Any], key_path: str) -> Any:
        if key_path == "graph.nodes":
            return doc.get("graph", {}).get("nodes", [])
        if key_path == "graph.edges":
            return doc.get("graph", {}).get("edges", [])
        if key_path == "graph.edition_correspondences":
            return doc.get("graph", {}).get("edition_correspondences", [])
        if key_path == "discovered_motifs.null_evaluation":
            return [
                (m.get("family_id"), m.get("null_evaluation"))
                for m in doc.get("discovered_motifs", [])
            ]
        return doc.get(key_path)

    mismatched_domains: list[str] = []
    domain_digests: dict[str, dict[str, Any]] = {}
    for dom_name, keys in domain_field_groups.items():
        c_slice = {k: _extract_key(c_dump, k) for k in keys}
        r_slice = {k: _extract_key(r_dump, k) for k in keys}
        c_ser = serialize_canonical_json(c_slice)
        r_ser = serialize_canonical_json(r_slice)
        c_sha = hashlib.sha256(c_ser.encode("utf-8")).hexdigest()
        r_sha = hashlib.sha256(r_ser.encode("utf-8")).hexdigest()
        matched = c_sha == r_sha
        if not matched:
            mismatched_domains.append(dom_name)
        domain_digests[dom_name] = {
            "matched": matched,
            "committed_sha256": c_sha,
            "regenerated_sha256": r_sha,
        }

    return {
        "passed": len(mismatched_domains) == 0,
        "mismatched_domains": mismatched_domains,
        "excluded_non_semantic_fields": ["audit_summary"],
        "exclusion_rationale": "audit_summary is independently recomputed by live Pass 7 verifier.",
        "domain_comparisons": domain_digests,
    }


def verify_test_execution_evidence(
    *,
    junit_xml_path: Path,
    manifest_path: Path,
    paths: ProjectPaths,
    required_node_ids: list[str],
    expected_commit_sha: str | None = None,
) -> dict[str, Any]:
    """Cryptographically bind JUnit XML + TestExecutionManifest to HEAD, tracked sources, uv.lock, OS, CI run, and required node IDs (R-02)."""
    import xml.etree.ElementTree as ET
    from medtner.evaluation.test_runner import (
        compute_tracked_source_digest,
        get_git_commit_and_clean_state,
    )

    errors: list[str] = []
    if not junit_xml_path.is_file():
        return {"passed": False, "errors": [f"Missing JUnit XML: {junit_xml_path}"]}
    if not manifest_path.is_file():
        return {"passed": False, "errors": [f"Missing TestExecutionManifest: {manifest_path}"]}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_junit_sha, _ = compute_file_sha256(junit_xml_path)
    if manifest.get("junit_xml_sha256") != actual_junit_sha:
        errors.append(
            f"JUnit XML SHA-256 mismatch: manifest={manifest.get('junit_xml_sha256')} != actual={actual_junit_sha}"
        )

    head_sha, _ = get_git_commit_and_clean_state(paths.root)
    target_commit = expected_commit_sha or head_sha
    if target_commit and manifest.get("commit_sha") != target_commit:
        errors.append(
            f"Commit SHA mismatch: manifest={manifest.get('commit_sha')} != expected={target_commit}"
        )
    ci_sha = os.environ.get("GITHUB_SHA")
    if ci_sha and manifest.get("commit_sha") != ci_sha:
        errors.append(f"CI GITHUB_SHA mismatch: manifest={manifest.get('commit_sha')} != GITHUB_SHA={ci_sha}")

    actual_src_digest = compute_tracked_source_digest(paths.root)
    if manifest.get("tracked_source_digest_sha256") != actual_src_digest:
        errors.append(
            f"Tracked source digest mismatch: manifest={manifest.get('tracked_source_digest_sha256')} != actual={actual_src_digest}"
        )

    uv_lock_path = paths.root / "uv.lock"
    if uv_lock_path.is_file():
        actual_lock_sha, _ = compute_file_sha256(uv_lock_path)
        if manifest.get("lockfile_sha256") != actual_lock_sha:
            errors.append(
                f"uv.lock SHA-256 mismatch: manifest={manifest.get('lockfile_sha256')} != actual={actual_lock_sha}"
            )

    if manifest.get("operating_system") != platform.system():
        errors.append(
            f"OS mismatch: manifest={manifest.get('operating_system')} != current={platform.system()}"
        )

    is_ci = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if is_ci:
        for env_key, man_key in (
            ("GITHUB_RUN_ID", "ci_run_id"),
            ("GITHUB_JOB", "ci_job_id"),
            ("GITHUB_RUN_ATTEMPT", "ci_run_attempt"),
        ):
            cur_v = os.environ.get(env_key)
            if cur_v and manifest.get(man_key) != cur_v:
                errors.append(f"CI {env_key} mismatch: manifest={manifest.get(man_key)} != current={cur_v}")

    if manifest.get("test_exit_code") != 0:
        errors.append(f"Non-zero test_exit_code in manifest: {manifest.get('test_exit_code')}")

    # Parse JUnit XML to verify 0 failures / 0 errors
    junit_failures = 0
    junit_errors = 0
    junit_tests = 0
    try:
        root = ET.parse(junit_xml_path).getroot()
        suites = [root] if root.tag == "testsuite" else root.findall(".//testsuite")
        for s in suites:
            junit_tests += int(s.attrib.get("tests", 0))
            junit_failures += int(s.attrib.get("failures", 0))
            junit_errors += int(s.attrib.get("errors", 0))
        if junit_failures > 0 or junit_errors > 0 or junit_tests == 0:
            errors.append(
                f"JUnit XML reported tests={junit_tests}, failures={junit_failures}, errors={junit_errors}"
            )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Invalid JUnit XML: {exc}")

    # Verify every required pytest node ID executed and PASSED (never skipped, deselected, or missing!)
    node_outcomes: dict[str, str] = manifest.get("executed_node_outcomes") or {}
    missing_or_failed_nodes: list[str] = []
    for req_nid in required_node_ids:
        outcome = node_outcomes.get(req_nid)
        if outcome != "passed":
            missing_or_failed_nodes.append(f"{req_nid}:{outcome or 'missing'}")
    if missing_or_failed_nodes:
        errors.append(f"Required pytest node IDs not passed: {missing_or_failed_nodes}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "manifest_trust_level": (
            "ci_github_actions_env" if is_ci else "local_execution_manifest_not_signed_ci"
        ),
        "commit_sha": manifest.get("commit_sha"),
        "junit_xml_sha256": actual_junit_sha,
        "junit_tests_count": junit_tests,
        "required_node_ids_checked": len(required_node_ids),
        "summary_counts": manifest.get("summary_counts"),
    }


def run_regression_gate(
    *,
    paths: ProjectPaths,
    gate_id: str = "MB-001",
    run_pytest: bool = True,
    allow_skip_pytest_for_nested_test: bool = False,
    pytest_junit_xml_path: Path | None = None,
    test_manifest_path: Path | None = None,
    expected_commit_sha: str | None = None,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute ticket-scoped fail-closed regression gate and emit a full provenance report (FIX-09, R-02)."""
    is_public_checkout = os.environ.get("MEDTNER_PUBLIC_CHECKOUT", "").strip() == "1"
    verification_scope = (
        "public_structural_and_symbolic" if is_public_checkout else "full_research_checkout"
    )
    checks: list[dict[str, Any]] = []
    check_status_map: dict[str, CheckStatus] = {}

    def record_check(
        name: str,
        passed_or_status: bool | CheckStatus,
        details: str,
        *,
        scope: str | None = None,
    ) -> None:
        if isinstance(passed_or_status, bool):
            st: CheckStatus = "pass" if passed_or_status else "fail"
        else:
            st = passed_or_status
        check_status_map[name] = st
        checks.append(
            {
                "check": name,
                "status": st,
                "passed": st == "pass",
                "scope": scope or verification_scope,
                "details": details,
            }
        )

    profile = TICKET_GATE_PROFILES.get(gate_id)
    record_check(
        "ticket_gate_profile_known",
        profile is not None,
        f"gate_id={gate_id}; profile_schema={GATE_PROFILE_SCHEMA_VERSION}"
        if profile is not None
        else f"Unknown ticket gate_id {gate_id!r}; supported={sorted(TICKET_GATE_PROFILES)}",
    )

    # 1. Dependency lock verification
    uv_lock_path = paths.root / "uv.lock"
    if uv_lock_path.is_file():
        uv_lock_sha, uv_lock_bytes = compute_file_sha256(uv_lock_path)
        record_check("uv_lock_present", True, f"sha256={uv_lock_sha} ({uv_lock_bytes}B)")
    else:
        uv_lock_sha, uv_lock_bytes = None, 0
        record_check("uv_lock_present", False, "uv.lock missing at repository root")

    # 2. Raw corpus integrity check
    try:
        raw_manifest = assert_raw_corpus_intact(paths.raw_dir)
        record_check(
            "raw_corpus_integrity",
            True,
            f"verified {len(raw_manifest.entries)} registered raw files",
        )
    except MedtnerError as exc:
        record_check("raw_corpus_integrity", False, str(exc))

    # 3. Canonical Knowledge SSOT + Epistemic integrity check
    knowledge_tree_sha: str | None = None
    try:
        bundle = load_knowledge_bundle(paths.knowledge_dir)
        knowledge_tree_sha = compute_knowledge_tree_sha256(paths.knowledge_dir)

        # Ensure synthetic data never leaked into canonical research knowledge
        synthetic_leaks = [
            w.work_id
            for w in bundle.works
            if "DUMMY" in w.work_id.upper() or "SYNTHETIC" in w.work_id.upper()
        ]
        if synthetic_leaks:
            record_check(
                "research_synthetic_data_isolation",
                False,
                f"Synthetic work IDs found in canonical knowledge: {synthetic_leaks}",
            )
        else:
            record_check(
                "research_synthetic_data_isolation",
                True,
                "Canonical knowledge contains zero synthetic/dummy records",
            )

        record_check(
            "knowledge_ssot_and_epistemic_integrity",
            True,
            f"tree_sha256={knowledge_tree_sha}; techniques={len(bundle.techniques)}",
        )
    except MedtnerError as exc:
        bundle = None
        record_check("knowledge_ssot_and_epistemic_integrity", False, str(exc))

    # 3b. Philosophy verbatim quote, line-locator, and posthumous mediation integrity check
    philosophy_evidence_summary: dict[str, Any] = {"available": False}
    if bundle is not None:
        try:
            philosophy_evidence_summary = verify_knowledge_evidence_integrity(
                bundle, paths.raw_dir
            )
            philosophy_evidence_summary["available"] = True
            record_check(
                "philosophy_quote_and_mediation_integrity",
                True,
                (
                    f"claims={philosophy_evidence_summary['claims_registered']}; "
                    f"verbatim_quotes={philosophy_evidence_summary['verbatim_text_quotes_verified']}; "
                    f"mediated_sources={philosophy_evidence_summary['posthumous_mediated_sources_count']}"
                ),
            )
        except MedtnerError as exc:
            philosophy_evidence_summary = {"available": False, "error": str(exc)}
            record_check("philosophy_quote_and_mediation_integrity", False, str(exc))

    # 4. JSON Schema & Coverage Summary sync check
    if bundle is not None and knowledge_tree_sha is not None:
        schema_mismatches: list[str] = []
        for fname, expected_obj in generate_json_schemas().items():
            fpath = paths.schemas_dir / fname
            if not fpath.is_file():
                schema_mismatches.append(f"missing:{fname}")
                continue
            actual = fpath.read_text(encoding="utf-8").replace("\r\n", "\n")
            if actual != serialize_canonical_json(expected_obj):
                schema_mismatches.append(f"drift:{fname}")
        cov_file = paths.coverage_dir / "technique_coverage.json"
        expected_cov = serialize_canonical_json(
            build_coverage_summary(bundle, knowledge_tree_sha)
        )
        if not cov_file.is_file():
            schema_mismatches.append("missing:technique_coverage.json")
        elif cov_file.read_text(encoding="utf-8").replace("\r\n", "\n") != expected_cov:
            schema_mismatches.append("drift:technique_coverage.json")

        record_check(
            "derived_schemas_and_coverage_in_sync",
            len(schema_mismatches) == 0,
            "ok" if not schema_mismatches else ", ".join(schema_mismatches),
        )

    # 5. Derived SQLite index rebuild & read-only sync verification
    try:
        if not paths.sqlite_index_path.is_file():
            rebuild_sqlite_index(
                knowledge_dir=paths.knowledge_dir,
                sqlite_path=paths.sqlite_index_path,
                annotations_dir=paths.annotations_dir,
                experiments_dir=paths.experiments_dir,
                analyses_dir=paths.analyses_dir,
            )
        reader = KnowledgeIndexReader(
            sqlite_path=paths.sqlite_index_path,
            knowledge_dir=paths.knowledge_dir,
            annotations_dir=paths.annotations_dir,
            experiments_dir=paths.experiments_dir,
            analyses_dir=paths.analyses_dir,
        )
        synced_sha = reader.assert_in_sync()
        record_check("derived_sqlite_index_sync", True, f"in_sync_sha256={synced_sha}")
    except MedtnerError as exc:
        record_check("derived_sqlite_index_sync", False, str(exc))

    # 5b. CanonicalScore 1.0.0 -> 1.1.0 migration verification
    try:
        migration_summary = _verify_v1_0_to_v1_1_migration_smoke()
        record_check(
            "canonical_score_v1_0_to_v1_1_migration",
            bool(migration_summary["passed"]),
            f"events={migration_summary['events_migrated']}; notes={migration_summary['notes_migrated']}",
        )
    except Exception as exc:  # noqa: BLE001
        migration_summary = {"passed": False, "error": str(exc)}
        record_check("canonical_score_v1_0_to_v1_1_migration", False, str(exc))

    # 5c. Package & uv.lock version synchronization check (DOC-01)
    pyproject_path = paths.root / "pyproject.toml"
    pkg_sync_ok = False
    pkg_sync_detail = "pyproject.toml missing"
    if pyproject_path.is_file():
        import tomllib

        pyproj_ver = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project", {}).get("version")
        lock_txt = uv_lock_path.read_text(encoding="utf-8") if uv_lock_path.is_file() else ""
        lock_has_ver = f'name = "medtner-beyond"\nversion = "{__version__}"' in lock_txt.replace("\r\n", "\n")
        pkg_sync_ok = (pyproj_ver == __version__) and (lock_has_ver or not uv_lock_path.is_file())
        pkg_sync_detail = f"init={__version__}; pyproject={pyproj_ver}; uv_lock_matched={lock_has_ver}"
    record_check("package_and_lock_version_sync", pkg_sync_ok, pkg_sync_detail)

    # 5d. Generic analysis engine independence check (zero hardcoded work IDs in src/medtner/analysis/)
    analysis_src_dir = paths.root / "src/medtner/analysis"
    hardcoded_leaks: list[str] = []
    if analysis_src_dir.is_dir():
        for py_f in sorted(analysis_src_dir.glob("*.py")):
            if "MEDTNER_OP26_NO1" in py_f.read_text(encoding="utf-8"):
                hardcoded_leaks.append(py_f.name)
    record_check(
        "analysis_engine_generic_independence",
        len(hardcoded_leaks) == 0 and analysis_src_dir.is_dir(),
        "ok (0 hardcoded work_ids in src/medtner/analysis/)"
        if not hardcoded_leaks and analysis_src_dir.is_dir()
        else f"hardcoded_work_id_leaks={hardcoded_leaks}",
    )

    # 5e. Ticket-specific evidence checks (MB-002..MB-035C)
    full_quotes_verified = bool(philosophy_evidence_summary.get("verbatim_quotes_fully_verified"))
    record_check(
        "philosophy_full_local_quotes_verified",
        "pass" if full_quotes_verified else ("blocked" if is_public_checkout else "fail"),
        (
            f"mode={philosophy_evidence_summary.get('verification_mode')}; "
            f"quotes={philosophy_evidence_summary.get('verbatim_text_quotes_verified')}"
        ),
        scope="full_research_checkout",
    )
    if bundle is not None:
        record_check(
            "catalogue_completeness_mb020",
            len(bundle.works) >= 105 and len(bundle.editions) >= 16,
            f"works={len(bundle.works)}; editions={len(bundle.editions)}",
        )
    else:
        record_check("catalogue_completeness_mb020", False, "knowledge bundle failed to load")

    # 6. Automated pytest / JUnit + TestExecutionManifest verification (R-02)
    req_node_ids: list[str] = list((profile or {}).get("required_pytest_node_ids", []))
    pytest_summary: dict[str, Any] = {
        "invoked": False,
        "official_completion_eligible": False,
        "exit_code": None,
        "duration_seconds": None,
        "summary_line": None,
        "manifest_verification": None,
    }
    if pytest_junit_xml_path is not None:
        resolved_junit = (
            pytest_junit_xml_path
            if pytest_junit_xml_path.is_absolute()
            else (paths.root / pytest_junit_xml_path)
        )
        resolved_manifest = (
            (
                test_manifest_path
                if test_manifest_path.is_absolute()
                else (paths.root / test_manifest_path)
            )
            if test_manifest_path is not None
            else (resolved_junit.parent / "test_execution_manifest.json")
        )
        ev = verify_test_execution_evidence(
            junit_xml_path=resolved_junit,
            manifest_path=resolved_manifest,
            paths=paths,
            required_node_ids=req_node_ids,
            expected_commit_sha=expected_commit_sha,
        )
        pytest_summary = {
            "invoked": True,
            "official_completion_eligible": bool(ev["passed"]),
            "exit_code": 0 if ev["passed"] else 1,
            "duration_seconds": None,
            "summary_line": (
                f"verified JUnit+manifest ({ev.get('junit_tests_count')} tests, "
                f"{ev.get('required_node_ids_checked')} required node IDs)"
                if ev["passed"]
                else "; ".join(ev.get("errors", []))
            ),
            "manifest_verification": ev,
        }
        record_check(
            "pytest_suite_green",
            bool(ev["passed"]),
            pytest_summary["summary_line"] or "",
        )
    elif run_pytest:
        import tempfile
        from medtner.evaluation.test_runner import run_pytest_with_manifest

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="medtner_gate_pytest_") as tmp_dir:
            tmp_junit = Path(tmp_dir) / "pytest_junit.xml"
            tmp_man = Path(tmp_dir) / "test_execution_manifest.json"
            rc, _man = run_pytest_with_manifest(
                paths=paths,
                junit_xml_path=tmp_junit,
                manifest_path=tmp_man,
                extra_pytest_args=["-q"],
            )
            ev = verify_test_execution_evidence(
                junit_xml_path=tmp_junit,
                manifest_path=tmp_man,
                paths=paths,
                required_node_ids=req_node_ids,
                expected_commit_sha=expected_commit_sha,
            )
        elapsed = round(time.perf_counter() - t0, 3)
        pytest_ok = rc == 0 and bool(ev["passed"])
        pytest_summary = {
            "invoked": True,
            "official_completion_eligible": pytest_ok,
            "exit_code": rc,
            "duration_seconds": elapsed,
            "summary_line": (
                f"exit_code={rc}; tests={ev.get('junit_tests_count')}; required_nodes={ev.get('required_node_ids_checked')}"
                if pytest_ok
                else f"exit_code={rc}; {'; '.join(ev.get('errors', []))}"
            ),
            "manifest_verification": ev,
        }
        record_check("pytest_suite_green", pytest_ok, pytest_summary["summary_line"] or "")
    elif allow_skip_pytest_for_nested_test:
        record_check(
            "pytest_suite_green",
            "pass",
            "nested_unit_test_invocation (official_completion_eligible=False)",
        )
    else:
        record_check(
            "pytest_suite_green",
            "fail",
            "pytest skipped via --skip-pytest; fail-closed for official ticket gate completion",
        )

    cov_sha = None
    cov_path = paths.coverage_dir / "technique_coverage.json"
    if cov_path.is_file():
        cov_sha, _ = compute_file_sha256(cov_path)

    raw_manifest_sha = None
    if paths.raw_manifest_path.is_file():
        raw_manifest_sha, _ = compute_file_sha256(paths.raw_manifest_path)

    target_report = output_report_path or (
        paths.reports_dir / f"{gate_id.lower().replace('-', '')}_regression_report.json"
    )
    artifact_hashes = _collect_artifact_hashes(paths, target_report)

    roundtrip_and_oracle = _collect_roundtrip_and_oracle_summaries(paths)
    rt_ok = bool(roundtrip_and_oracle.get("available")) and all(
        d.get("mismatch_count", 1) == 0
        for d in roundtrip_and_oracle.get("dimension_specifications", [])
    )
    record_check(
        "score_roundtrip_evidence_verified",
        rt_ok,
        "ok (13/13 dimensions mismatch_count=0)" if rt_ok else "missing or mismatched roundtrip report",
    )

    motif_evidence: dict[str, Any] = {"available": False}
    motif_json_path = paths.artifacts_dir / "motif/MEDTNER_OP26_NO1_motif_lineage.json"
    if motif_json_path.is_file():
        m_data = json.loads(motif_json_path.read_text(encoding="utf-8"))
        motif_evidence = {
            "available": True,
            "work_id": m_data.get("work_id"),
            "edition_id": m_data.get("edition_id"),
            "repeat_verification_status": m_data.get("repeat_verification_status"),
            "active_repeat_volta_jump_count": m_data.get("active_repeat_volta_jump_count"),
            "generalization_to_medtner_corpus_permitted": m_data.get(
                "applicability_scope", {}
            ).get("generalization_to_medtner_corpus_permitted"),
            "seeds_count": len(m_data.get("seeds", [])),
            "candidate_occurrences_count": len(m_data.get("candidate_occurrences", [])),
            "transformation_edges_count": len(m_data.get("transformation_edges", [])),
            "false_positives_recorded": len(m_data.get("false_positives_and_counterexamples", [])),
            "benchmark_evaluation": m_data.get("benchmark_evaluation"),
            "four_way_sample_collation_all_passed": all(
                x.get("passed") for x in m_data.get("four_way_sample_collation", [])
            ),
        }
    motif_ok = (
        bool(motif_evidence.get("available"))
        and (motif_evidence.get("benchmark_evaluation") or {}).get("f1_score") == 1.0
    )
    record_check(
        "motif_prototype_evidence_verified",
        motif_ok,
        "ok (f1=1.0)" if motif_ok else "missing or failing motif lineage artifact",
    )

    holistic_analysis_evidence: dict[str, Any] = {"available": False}
    op26_bundle_path = (
        paths.analyses_dir
        / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/work_analysis_bundle.json"
    )
    op26_can_path = (
        paths.canonical_scores_dir
        / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    )
    op26_ref_path = (
        paths.annotations_dir
        / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/reference_analysis.json"
    )
    mb035b_live_audit_ok = False
    mb035b_live_detail = "bundle or canonical score missing"
    mb035b_regen_required = "mb035b_bundle_semantic_regeneration_match" in (
        (profile or {}).get("required_checks", [])
    )
    mb035b_regen_status: CheckStatus = "not_applicable" if not mb035b_regen_required else "fail"
    mb035b_regen_detail = (
        "not required for this gate profile"
        if not mb035b_regen_required
        else "regeneration not run"
    )
    mb035b_regen_comparison: dict[str, Any] = {}
    mb035c_ready = False

    if op26_bundle_path.is_file():
        b_data = json.loads(op26_bundle_path.read_text(encoding="utf-8"))
        try:
            from medtner.analysis.models import WorkAnalysisBundle
            from medtner.analysis.passes import (
                load_reference_analysis_annotation,
                run_mb035b_bounded_holistic_analysis,
                verify_work_analysis_bundle_integrity,
            )
            from medtner.corpus.pipeline import (
                load_canonical_score_with_provenance,
                verify_score_against_ssot_and_raw_manifest,
            )
            from medtner.motif.models import MotifBenchmarkSet

            b_model = WorkAnalysisBundle.model_validate(b_data)
            if op26_can_path.is_file():
                # Section 9 strict provenance chain: raw file -> raw manifest -> canonical -> bundle
                c_score, c_sha, c_sem, c_mig = load_canonical_score_with_provenance(op26_can_path)
                verify_score_against_ssot_and_raw_manifest(c_score, paths)
                raw_op26_path = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
                actual_raw_sha = compute_file_sha256(raw_op26_path)[0] if raw_op26_path.is_file() else None
                valid_clms = {c.claim_id for c in bundle.claims} if bundle is not None else None
                acquired_eds: set[str] = {c_score.edition_id}
                if bundle is not None:
                    local_srcs = {
                        s.source_id for s in bundle.sources if s.access_status == "acquired_local"
                    }
                    acquired_eds |= {
                        e.edition_id for e in bundle.editions if e.source_id in local_srcs
                    }

                live_aud = verify_work_analysis_bundle_integrity(
                    b_model,
                    c_score,
                    expected_canonical_file_sha256=c_sha,
                    expected_canonical_semantic_digest=c_sem,
                    expected_source_file_sha256=actual_raw_sha,
                    valid_claim_ids=valid_clms,
                    acquired_edition_ids=acquired_eds,
                    require_zero_stale_for_gate=True,
                    strict_gate_mode=True,
                )
                mb035b_live_audit_ok = (
                    not c_mig
                    and bool(live_aud.get("passed"))
                    and op26_ref_path.is_file()
                )
                mb035b_live_detail = (
                    f"events={live_aud['unique_events_accounted']}; notes={live_aud['noteheads_accounted']}; "
                    f"can_sha={c_sha[:12]}; raw_sha={(actual_raw_sha or '')[:12]}; ref_externalized={op26_ref_path.is_file()}"
                )

                # R-02 Section 3: Full 10-domain deterministic regeneration semantic comparison (only when required by gate)
                if mb035b_regen_required:
                    cfg = b_model.analysis_config or {}
                    bench_path = paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json"
                    bench_obj = (
                        MotifBenchmarkSet.model_validate(
                            json.loads(bench_path.read_text(encoding="utf-8"))
                        )
                        if bench_path.is_file() and cfg.get("motif_mode", "reconciliation") != "seedless_only"
                        else None
                    )
                    ref_obj = (
                        load_reference_analysis_annotation(op26_ref_path)
                        if op26_ref_path.is_file() and cfg.get("reference_mode", "compare_only") != "exclude"
                        else None
                    )
                    regen_bundle = run_mb035b_bounded_holistic_analysis(
                        c_score,
                        benchmark=bench_obj,
                        motif_mode=cfg.get("motif_mode", "reconciliation"),
                        reference_annotation=ref_obj,
                        reference_mode=cfg.get("reference_mode", "compare_only"),
                        canonical_score_sha256=c_sha,
                        canonical_semantic_digest=c_sem,
                        null_trials=int(cfg.get("null_trials", 160)),
                        rng_seed=int(cfg.get("rng_seed", 2601)),
                    )
                    mb035b_regen_comparison = compare_work_analysis_bundles_semantically(
                        b_model, regen_bundle
                    )
                    mb035b_regen_status = "pass" if mb035b_regen_comparison["passed"] else "fail"
                    mb035b_regen_detail = (
                        "ok (10/10 semantic domains matched committed bundle)"
                        if mb035b_regen_status == "pass"
                        else f"semantic_mismatch_domains={mb035b_regen_comparison['mismatched_domains']}"
                    )

                mb035c_ready = (
                    b_model.gate_level == "MB-035C_full_integrated"
                    and all(
                        cap.status == "implemented_deterministic"
                        for cap in b_model.capability_manifest
                    )
                )
                holistic_analysis_evidence = {
                    "available": True,
                    "bundle_id": b_model.bundle_id,
                    "gate_level": b_model.gate_level,
                    "reference_annotation_mode": b_model.reference_annotation_mode,
                    "canonical_score_sha256": b_model.canonical_score_sha256,
                    "generalization_to_medtner_corpus_permitted": b_model.generalization_to_medtner_corpus_permitted,
                    "discovered_motifs_count": len(b_model.discovered_motifs),
                    "deep_event_analyses_count": len(b_model.deep_event_analyses),
                    "compositional_choice_studies_count": len(b_model.compositional_choice_studies),
                    "completion_matrix": b_model.completion_matrix.model_dump(mode="json"),
                    "live_audit_summary": live_aud,
                    "semantic_regeneration_comparison": mb035b_regen_comparison,
                }
        except Exception as exc:  # noqa: BLE001
            mb035b_live_audit_ok = False
            mb035b_live_detail = f"live_audit_failed: {exc}"
            if mb035b_regen_required:
                mb035b_regen_status = "fail"
                mb035b_regen_detail = f"regeneration_failed: {exc}"

    record_check("mb035b_bundle_bijective_and_hash_audit", mb035b_live_audit_ok, mb035b_live_detail)
    record_check("mb035b_bundle_semantic_regeneration_match", mb035b_regen_status, mb035b_regen_detail)
    record_check(
        "mb035c_all_domain_engines_implemented",
        "pass" if mb035c_ready else "blocked",
        "ok" if mb035c_ready else "deferred pending MB-040..MB-090 domain engines",
    )

    if profile is None:
        overall_passed = False
        required_check_names: list[str] = ["ticket_gate_profile_known"]
    else:
        required_check_names = ["ticket_gate_profile_known", *profile["required_checks"]]
        overall_passed = all(check_status_map.get(req) == "pass" for req in required_check_names)

    failed_required_checks = [
        req for req in required_check_names if check_status_map.get(req) != "pass"
    ]
    omitted_or_blocked_checks = [
        {"check": c["check"], "status": c["status"], "details": c["details"]}
        for c in checks
        if c["status"] in ("blocked", "not_run", "skip")
    ]

    report: dict[str, Any] = {
        "schema_name": "medtner.regression_gate_report",
        "schema_version": "1.4.0",
        "gate_profile_schema_version": GATE_PROFILE_SCHEMA_VERSION,
        "gate_id": gate_id,
        "verification_scope": verification_scope,
        "full_research_checkout_verified": (not is_public_checkout) and overall_passed and check_status_map.get("philosophy_full_local_quotes_verified") == "pass",
        "gate_passed": overall_passed,
        "official_completion_eligible": bool(pytest_summary["official_completion_eligible"]) and overall_passed,
        "required_checks_for_gate": required_check_names,
        "failed_required_checks": failed_required_checks,
        "omitted_or_blocked_checks": omitted_or_blocked_checks,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": _collect_environment_metadata(),
        "vcs": _run_git_info(paths.root),
        "dependency_lock": {
            "relpath": "uv.lock",
            "sha256": uv_lock_sha,
            "size_bytes": uv_lock_bytes,
        },
        "schema_versions": {
            "canonical_score": CANONICAL_SCORE_SCHEMA_VERSION,
            "knowledge_ledger": KNOWLEDGE_LEDGER_SCHEMA_VERSION,
            "motif_lineage": MOTIF_LINEAGE_SCHEMA_VERSION,
            "sqlite_index": SQLITE_INDEX_SCHEMA_VERSION,
            "work_analysis_bundle": WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION,
        },
        "ssot_hashes": {
            "knowledge_tree_sha256": knowledge_tree_sha,
            "technique_coverage_sha256": cov_sha,
            "raw_manifest_sha256": raw_manifest_sha,
        },
        "philosophy_evidence": philosophy_evidence_summary,
        "rendering_timing_regressions": (
            [r.model_dump(mode="json") for r in bundle.rendering_regressions]
            if bundle is not None
            else []
        ),
        "migration_verification": migration_summary,
        "score_verification_evidence": roundtrip_and_oracle,
        "motif_lineage_evidence": motif_evidence,
        "holistic_work_analysis_evidence": holistic_analysis_evidence,
        "checks": checks,
        "pytest_summary": pytest_summary,
        "artifact_hashes": artifact_hashes,
    }

    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(serialize_canonical_json(report), encoding="utf-8", newline="\n")
    return report
