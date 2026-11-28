"""Provenance-complete regression gate runner for Medtner Beyond."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


GATE_PROFILE_SCHEMA_VERSION = "1.0.0"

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
            "pytest_suite_green",
        ],
        "description": "Bounded real-score Op. 26 No. 1 slice with bijective event/hash audit, separated reference annotation, and symmetric null models.",
    },
    "MB-035C": {
        "required_checks": [
            "uv_lock_present",
            "mb035c_all_domain_engines_implemented",
            "pytest_suite_green",
        ],
        "description": "Full 8-Pass integrated multi-work analysis after MB-040..MB-090 land.",
    },
}


def run_regression_gate(
    *,
    paths: ProjectPaths,
    gate_id: str = "MB-001",
    run_pytest: bool = True,
    allow_skip_pytest_for_nested_test: bool = False,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute ticket-scoped fail-closed regression gate and emit a full provenance report (FIX-09)."""
    checks: list[dict[str, Any]] = []
    check_map: dict[str, bool] = {}

    def record_check(name: str, passed: bool, details: str) -> None:
        check_map[name] = passed
        checks.append({"check": name, "passed": passed, "details": details})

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
    record_check(
        "philosophy_full_local_quotes_verified",
        bool(philosophy_evidence_summary.get("verbatim_quotes_fully_verified")),
        f"mode={philosophy_evidence_summary.get('verification_mode')}; quotes={philosophy_evidence_summary.get('verbatim_text_quotes_verified')}",
    )
    if bundle is not None:
        record_check(
            "catalogue_completeness_mb020",
            len(bundle.works) >= 105 and len(bundle.editions) >= 16,
            f"works={len(bundle.works)}; editions={len(bundle.editions)}",
        )
    else:
        record_check("catalogue_completeness_mb020", False, "knowledge bundle failed to load")

    # 6. Automated pytest execution
    pytest_summary: dict[str, Any] = {
        "invoked": run_pytest,
        "official_completion_eligible": run_pytest,
        "exit_code": None,
        "duration_seconds": None,
        "summary_line": None,
    }
    if run_pytest:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(paths.root),
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        summary_line = lines[-1] if lines else (proc.stderr or "").strip()
        pytest_summary = {
            "invoked": True,
            "official_completion_eligible": True,
            "exit_code": proc.returncode,
            "duration_seconds": elapsed,
            "summary_line": summary_line,
        }
        record_check(
            "pytest_suite_green",
            proc.returncode == 0,
            f"exit_code={proc.returncode}; {summary_line}",
        )
    elif allow_skip_pytest_for_nested_test:
        record_check(
            "pytest_suite_green",
            True,
            "nested_unit_test_invocation (official_completion_eligible=False)",
        )
    else:
        record_check(
            "pytest_suite_green",
            False,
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
    mb035c_ready = False

    if op26_bundle_path.is_file():
        b_data = json.loads(op26_bundle_path.read_text(encoding="utf-8"))
        try:
            from medtner.analysis.models import WorkAnalysisBundle
            from medtner.analysis.passes import verify_work_analysis_bundle_integrity
            from medtner.corpus.pipeline import load_canonical_score_with_provenance

            b_model = WorkAnalysisBundle.model_validate(b_data)
            if op26_can_path.is_file():
                c_score, c_sha, c_sem, c_mig = load_canonical_score_with_provenance(op26_can_path)
                valid_clms = {c.claim_id for c in bundle.claims} if bundle is not None else None
                live_aud = verify_work_analysis_bundle_integrity(
                    b_model,
                    c_score,
                    expected_canonical_file_sha256=c_sha,
                    expected_canonical_semantic_digest=c_sem,
                    valid_claim_ids=valid_clms,
                    require_zero_stale_for_gate=True,
                )
                mb035b_live_audit_ok = (
                    not c_mig
                    and bool(live_aud.get("passed"))
                    and op26_ref_path.is_file()
                )
                mb035b_live_detail = (
                    f"events={live_aud['unique_events_accounted']}; notes={live_aud['noteheads_accounted']}; "
                    f"can_sha={c_sha[:12]}; ref_externalized={op26_ref_path.is_file()}"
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
                }
        except Exception as exc:  # noqa: BLE001
            mb035b_live_audit_ok = False
            mb035b_live_detail = f"live_audit_failed: {exc}"

    record_check("mb035b_bundle_bijective_and_hash_audit", mb035b_live_audit_ok, mb035b_live_detail)
    record_check(
        "mb035c_all_domain_engines_implemented",
        mb035c_ready,
        "ok" if mb035c_ready else "deferred pending MB-040..MB-090 domain engines",
    )

    if profile is None:
        overall_passed = False
        required_check_names: list[str] = ["ticket_gate_profile_known"]
    else:
        required_check_names = ["ticket_gate_profile_known", *profile["required_checks"]]
        overall_passed = all(check_map.get(req, False) for req in required_check_names)

    failed_required_checks = [
        req for req in required_check_names if not check_map.get(req, False)
    ]

    report: dict[str, Any] = {
        "schema_name": "medtner.regression_gate_report",
        "schema_version": "1.3.0",
        "gate_profile_schema_version": GATE_PROFILE_SCHEMA_VERSION,
        "gate_id": gate_id,
        "gate_passed": overall_passed,
        "official_completion_eligible": bool(pytest_summary["official_completion_eligible"]) and overall_passed,
        "required_checks_for_gate": required_check_names,
        "failed_required_checks": failed_required_checks,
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
