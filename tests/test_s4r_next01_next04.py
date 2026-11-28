"""W1 (S4-R) acceptance and negative tests covering R-01..R-04 (NEXT-01..NEXT-04)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from medtner import WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION, __version__
from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.migration import migrate_work_analysis_bundle_v1_0_to_v1_1
from medtner.analysis.models import (
    AnalyticalNode,
    ScoreCoordinateSpan,
    StaleReviewResolutionRecord,
    WorkAnalysisBundle,
    compute_payload_digest,
)
from medtner.analysis.motif_discovery import discover_seedless_motifs
from medtner.analysis.passes import (
    load_reference_analysis_annotation,
    run_mb035b_bounded_holistic_analysis,
    verify_work_analysis_bundle_integrity,
)
from medtner.config import ProjectPaths
from medtner.corpus.pipeline import compute_canonical_semantic_digest
from medtner.evaluation.regression import (
    GATE_PROFILE_SCHEMA_VERSION,
    TICKET_GATE_PROFILES,
    compare_work_analysis_bundles_semantically,
    run_regression_gate,
    verify_test_execution_evidence,
)
from medtner.evaluation.test_runner import (
    compute_tracked_source_digest,
    get_git_commit_and_clean_state,
)
from medtner.knowledge.loader import load_knowledge_bundle
from medtner.motif.lineage import detect_motif_lineage
from medtner.motif.models import MotifBenchmarkSet, MotifSeedSpec
from medtner.registry.ingest import compute_file_sha256
from medtner.score.diagnostics import ConversionDiagnostics
from test_mb035_holistic_analysis import (
    _build_two_movement_synthetic_score,
    ensure_op26n01_v1_2_canonical,
)


def test_next01_r01_execution_backed_stale_resolution_and_state_invariants(tmp_path: Path) -> None:
    """NEXT-01 (R-01): Reject unregistered reexec, fake digests, contradictory stale states, and coordinate-clearing interpretations."""
    paths = ProjectPaths.from_root()
    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    ref_ann = load_reference_analysis_annotation(
        paths.annotations_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/reference_analysis.json"
    )
    bundle = run_mb035b_bounded_holistic_analysis(
        score,
        reference_annotation=ref_ann,
        reference_mode="attach_tagged_reference",
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=15,
    )
    store = WorkMemoryStore(bundle)

    # 1. Verify the 6-row review_stale / reanalysis_status truth table
    sample_node = store.bundle.graph.nodes[0]
    with pytest.raises(ValidationError, match="State invariant violation"):
        AnalyticalNode.model_validate(
            {**sample_node.model_dump(mode="json"), "review_stale": False, "reanalysis_status": "stale"}
        )
    with pytest.raises(ValidationError, match="State invariant violation"):
        AnalyticalNode.model_validate(
            {**sample_node.model_dump(mode="json"), "review_stale": False, "reanalysis_status": "pending_reanalysis"}
        )
    with pytest.raises(ValidationError, match="State invariant violation"):
        AnalyticalNode.model_validate(
            {**sample_node.model_dump(mode="json"), "review_stale": True, "reanalysis_status": "current"}
        )

    # 2. Content digest is invariant under management/stale state changes
    d_base = sample_node.compute_content_digest()
    d_stale = sample_node.model_copy(
        update={"review_stale": True, "reanalysis_status": "pending_reanalysis"}
    ).compute_content_digest()
    assert d_base == d_stale

    # 3. Pass 6 automated coordinate_fact nodes used coordinate_revalidation (never fake deterministic_reexecution)
    assert any(
        r.resolution_method == "coordinate_revalidation"
        and r.target_responsibility_kind == "coordinate_fact"
        for r in store.bundle.stale_review_resolutions
    )

    # 4. Create a computed_observation node depending on motor establisher, mutate upstream, and test real vs fake reexecution
    motor_id = "an.MEDTNER_OP26_NO1.L2.motor_establisher.MOTIF_STRUCTURAL_ACCOMP_MOTOR_01"
    motor_node = next(n for n in store.bundle.graph.nodes if n.node_id == motor_id)
    comp_node = AnalyticalNode(
        node_id="an.MEDTNER_OP26_NO1.L2.computed_obs_test",
        layer=2,
        domain="symbolic_events_voices_and_spans",
        label="Computed span stats dependent on motor",
        provenance_source="automated_deterministic",
        responsibility_kind="computed_observation",
        analysis_status="observed",
        coordinate_spans=[motor_node.coordinate_spans[0]],
        depends_on_node_ids=[motor_id],
        observed_facts={"recomputed_event_count": -1},
    ).with_computed_digest()
    store.update_node_and_invalidate_dependents(comp_node, reason="Insert computed observation node.")
    inv2 = store.update_node_and_invalidate_dependents(
        motor_node.model_copy(update={"observed_facts": {**motor_node.observed_facts, "r01_probe": 1}}),
        reason="Trigger invalidation for R-01 tests.",
    )
    assert inv2 is not None
    assert comp_node.node_id in inv2.impacted_node_ids

    # 4a. Reject coordinate_revalidation on computed_observation or interpretation
    with pytest.raises(ValueError, match="only 'coordinate_fact' permitted"):
        store.resolve_stale_entity(
            target_entity_kind="node",
            target_entity_id=comp_node.node_id,
            invalidation_id=inv2.invalidation_id,
            resolution_method="coordinate_revalidation",
            reviewer_id="auto",
            score=score,
            outcome_summary="Attempt coordinate clear on computed_observation.",
        )
    stale_deep_id = next(d.record_id for d in store.bundle.deep_event_analyses if d.review_stale)
    with pytest.raises(ValueError, match="Cannot resolve interpretation deep_event"):
        store.resolve_stale_entity(
            target_entity_kind="deep_event",
            target_entity_id=stale_deep_id,
            invalidation_id=inv2.invalidation_id,
            resolution_method="coordinate_revalidation",
            reviewer_id="auto",
            score=score,
            outcome_summary="Attempt coordinate clear on interpretation.",
        )

    # 4b. Reject unregistered function name for deterministic_reexecution
    with pytest.raises(ValueError, match="not a registered analysis function"):
        store.resolve_stale_entity(
            target_entity_kind="node",
            target_entity_id=comp_node.node_id,
            invalidation_id=inv2.invalidation_id,
            resolution_method="deterministic_reexecution",
            reviewer_id="auto",
            score=score,
            reexecution_function_ref="fake.unregistered.function",
            outcome_summary="Fake function.",
        )

    # 4c. Reject mismatched output digest in StaleReviewResolutionRecord model directly
    with pytest.raises(ValidationError, match="recomputed payload digest"):
        StaleReviewResolutionRecord(
            resolution_id="res.fake.001",
            invalidation_id=inv2.invalidation_id,
            target_entity_kind="node",
            target_entity_id=comp_node.node_id,
            target_responsibility_kind="computed_observation",
            target_pre_review_digest_sha256="a" * 64,
            target_post_review_digest_sha256="b" * 64,
            reviewed_upstream_digests={motor_id: motor_node.content_digest_sha256},
            resolution_method="deterministic_reexecution",
            reviewer_type="automated_verifier",
            reviewer_id="auto",
            reexecution_function_ref="medtner.analysis.reexec.recompute_span_event_stats",
            reexecution_engine_version=__version__,
            reexecution_input_digest_sha256="c" * 64,
            reexecution_score_digest_sha256="d" * 64,
            reexecution_config_digest_sha256="e" * 64,
            reexecution_output_digest_sha256="f" * 64,
            reexecution_output_payload={"recomputed_event_count": 12},
            outcome_summary="Forged output digest.",
        )

    # 4d. Reject LLM/agent ID posing as independent_human_review
    with pytest.raises(ValidationError, match="not independent human review"):
        StaleReviewResolutionRecord(
            resolution_id="res.fake.llm",
            invalidation_id=inv2.invalidation_id,
            target_entity_kind="deep_event",
            target_entity_id=stale_deep_id,
            target_responsibility_kind="interpretation",
            target_pre_review_digest_sha256="a" * 64,
            target_post_review_digest_sha256="a" * 64,
            reviewed_upstream_digests={motor_id: motor_node.content_digest_sha256},
            resolution_method="independent_human_review",
            reviewer_type="independent_human_reviewer",
            reviewer_id="gemini_agent_reviewer",
            review_evidence_ref="ev.001",
            interpretation_unchanged_rationale="Unchanged.",
            outcome_summary="Attempted LLM self-review.",
        )

    # 4e. Reject reusing an OLD invalidation_id (inv1) after inv2 occurred
    inv1_id = store.bundle.invalidation_history[0].invalidation_id
    with pytest.raises(ValueError, match="latest invalidation impacting target"):
        store.resolve_stale_entity(
            target_entity_kind="deep_event",
            target_entity_id=stale_deep_id,
            invalidation_id=inv1_id,
            resolution_method="curator_reassessment",
            reviewer_type="project_curator",
            reviewer_id="curator_1",
            review_evidence_ref="ev.002",
            interpretation_unchanged_rationale="Checked.",
            outcome_summary="Attempt reuse of old invalidation_id.",
        )

    # 4f. Genuine registered deterministic_reexecution ACTUALLY recomputes observed_facts and clears stale!
    res_exec = store.resolve_stale_entity(
        target_entity_kind="node",
        target_entity_id=comp_node.node_id,
        invalidation_id=inv2.invalidation_id,
        resolution_method="deterministic_reexecution",
        reviewer_type="automated_verifier",
        reviewer_id="registered_reexec_runner",
        score=score,
        reexecution_function_ref="medtner.analysis.reexec.recompute_span_event_stats",
        outcome_summary="Executed registered span stats recomputation.",
    )
    updated_comp = next(n for n in store.bundle.graph.nodes if n.node_id == comp_node.node_id)
    assert updated_comp.review_stale is False
    assert updated_comp.reanalysis_status == "current"
    assert updated_comp.observed_facts["recomputed_event_count"] > 0
    assert updated_comp.compute_content_digest() == res_exec.target_post_review_digest_sha256

    # 4g. Tampering with node content AFTER review MUST fail Pass 7 audit!
    tampered_nodes = [
        n.model_copy(update={"observed_facts": {**n.observed_facts, "tampered": True}}).with_computed_digest()
        if n.node_id == comp_node.node_id
        else n
        for n in store.bundle.graph.nodes
    ]
    tampered_bundle = store.bundle.model_copy(
        update={"graph": store.bundle.graph.model_copy(update={"nodes": tampered_nodes})}
    )
    with pytest.raises(ValueError, match="Post-review tampering detected"):
        verify_work_analysis_bundle_integrity(tampered_bundle, score)


def test_next02_r02_test_manifest_gate_and_full_semantic_diff(tmp_path: Path) -> None:
    """NEXT-02 (R-02): Detect JUnit tampering, stale commit/CI manifest, skipped required nodes, and same-ID semantic drift."""
    paths = ProjectPaths.from_root()
    head_sha, _ = get_git_commit_and_clean_state(paths.root)
    src_digest = compute_tracked_source_digest(paths.root)
    lock_sha, _ = compute_file_sha256(paths.root / "uv.lock")

    junit_path = tmp_path / "junit.xml"
    junit_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" tests="2" errors="0" failures="0" skipped="0">'
        '<testcase classname="tests.test_s4r_next01_next04" name="test_next01_r01_execution_backed_stale_resolution_and_state_invariants"/>'
        '</testsuite></testsuites>\n',
        encoding="utf-8",
    )
    junit_sha, _ = compute_file_sha256(junit_path)
    req_nodes = TICKET_GATE_PROFILES["MB-035B"]["required_pytest_node_ids"]
    assert any("test_next01_" in n for n in req_nodes)
    assert any("test_next04_" in n for n in req_nodes)

    base_manifest: dict[str, Any] = {
        "schema_name": "medtner.test_execution_manifest",
        "schema_version": "1.0.0",
        "commit_sha": head_sha,
        "tracked_source_digest_sha256": src_digest,
        "working_tree_clean": False,
        "lockfile_sha256": lock_sha,
        "junit_xml_relpath": str(junit_path),
        "junit_xml_sha256": junit_sha,
        "python_version": "3.12.10",
        "operating_system": __import__("platform").system(),
        "pytest_command": ["pytest", "-v"],
        "ci_environment": (
            "github_actions" if os.environ.get("GITHUB_ACTIONS", "").lower() == "true" else "local"
        ),
        "ci_run_id": os.environ.get("GITHUB_RUN_ID"),
        "ci_job_id": os.environ.get("GITHUB_JOB"),
        "ci_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "test_exit_code": 0,
        "executed_node_outcomes": {nid: "passed" for nid in req_nodes},
        "summary_counts": {"total": len(req_nodes), "passed": len(req_nodes), "failed": 0, "skipped": 0, "error": 0},
    }
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(base_manifest), encoding="utf-8")

    # Valid manifest passes verification (and explicitly notes local trust level)
    ok_res = verify_test_execution_evidence(
        junit_xml_path=junit_path,
        manifest_path=man_path,
        paths=paths,
        required_node_ids=req_nodes,
    )
    assert ok_res["passed"] is True
    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
        assert ok_res["manifest_trust_level"] == "local_execution_manifest_not_signed_ci"

    # 1. Tampering JUnit XML MUST fail SHA-256 verification
    junit_path.write_text(junit_path.read_text(encoding="utf-8") + "<!-- tampered -->", encoding="utf-8")
    tamper_res = verify_test_execution_evidence(
        junit_xml_path=junit_path, manifest_path=man_path, paths=paths, required_node_ids=req_nodes
    )
    assert tamper_res["passed"] is False
    assert any("JUnit XML SHA-256 mismatch" in e for e in tamper_res["errors"])
    # Restore JUnit XML
    junit_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" tests="2" errors="0" failures="0" skipped="0">'
        '<testcase classname="tests.test_s4r_next01_next04" name="test_next01_r01_execution_backed_stale_resolution_and_state_invariants"/>'
        '</testsuite></testsuites>\n',
        encoding="utf-8",
    )

    # 2. Old commit SHA in manifest MUST fail even when expected_commit_sha is omitted
    old_man = {**base_manifest, "commit_sha": "0" * 40}
    man_path.write_text(json.dumps(old_man), encoding="utf-8")
    old_res = verify_test_execution_evidence(
        junit_xml_path=junit_path, manifest_path=man_path, paths=paths, required_node_ids=req_nodes
    )
    assert old_res["passed"] is False
    assert any("Commit SHA mismatch" in e for e in old_res["errors"])

    # 3. Skipping a required NEXT test node ID MUST fail closed
    skip_outcomes = dict(base_manifest["executed_node_outcomes"])
    skip_outcomes[req_nodes[0]] = "skipped"
    man_path.write_text(json.dumps({**base_manifest, "executed_node_outcomes": skip_outcomes}), encoding="utf-8")
    skip_res = verify_test_execution_evidence(
        junit_xml_path=junit_path, manifest_path=man_path, paths=paths, required_node_ids=req_nodes
    )
    assert skip_res["passed"] is False
    assert any("Required pytest node IDs not passed" in e for e in skip_res["errors"])

    # 4. Same-ID semantic drift (edge relation_type / derivation_status mutated while counts & IDs stay identical!)
    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    b1 = run_mb035b_bounded_holistic_analysis(
        score, motif_mode="seedless_only", canonical_score_sha256=can_sha, canonical_semantic_digest=sem_dig, null_trials=15
    )
    same_cmp = compare_work_analysis_bundles_semantically(b1, b1)
    assert same_cmp["passed"] is True

    mut_edges = list(b1.graph.edges)
    mut_edges[0] = mut_edges[0].model_copy(update={"relation_type": "mutated_relation_same_id"})
    b2 = b1.model_copy(update={"graph": b1.graph.model_copy(update={"edges": mut_edges})})
    diff_cmp = compare_work_analysis_bundles_semantically(b1, b2)
    assert diff_cmp["passed"] is False
    assert "graph_edges" in diff_cmp["mismatched_domains"]

    # 5. Same notehead count but wrong note_id MUST fail Pass 7 bijective audit!
    bad_survey = list(b1.measure_voice_survey)
    idx_with_notes = next(i for i, r in enumerate(bad_survey) if r.note_ids)
    swapped_notes = ["nt.forged.wrong.note.id", *bad_survey[idx_with_notes].note_ids[1:]]
    bad_survey[idx_with_notes] = bad_survey[idx_with_notes].model_copy(update={"note_ids": swapped_notes})
    with pytest.raises(ValueError, match="Bijective note_id mismatch"):
        verify_work_analysis_bundle_integrity(
            b1.model_copy(update={"measure_voice_survey": bad_survey}), score
        )

    # 6. Public checkout gate pass NEVER claims full_research_checkout_verified=True
    old_pub = os.environ.get("MEDTNER_PUBLIC_CHECKOUT")
    try:
        os.environ["MEDTNER_PUBLIC_CHECKOUT"] = "1"
        rep = run_regression_gate(
            paths=paths,
            gate_id="MB-035B",
            run_pytest=False,
            allow_skip_pytest_for_nested_test=True,
            output_report_path=tmp_path / "pub_rep.json",
        )
        assert rep["verification_scope"] == "public_structural_and_symbolic"
        assert rep["full_research_checkout_verified"] is False
        assert any(c["check"] == "philosophy_full_local_quotes_verified" and c["status"] == "blocked" for c in rep["checks"])
    finally:
        if old_pub is None:
            os.environ.pop("MEDTNER_PUBLIC_CHECKOUT", None)
        else:
            os.environ["MEDTNER_PUBLIC_CHECKOUT"] = old_pub


def test_next03_r03_schema_compatibility_legacy_migration_and_doc_sync() -> None:
    """NEXT-03 (R-03): Fail closed on raw 50af9cf v1.0.0 bundle, verify lossless migration without auto-promotion, and audit CLI docs."""
    paths = ProjectPaths.from_root()
    legacy_path = paths.root / "tests/fixtures/legacy_v1_0/op26n01_bundle_v1_0_legacy_slice.json"
    assert legacy_path.is_file()
    legacy_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert legacy_raw["schema_version"] == "1.0.0"

    # 1. Direct validation of unmigrated v1.0.0 bundle MUST fail closed (epistemic auto-promotion rejected)
    with pytest.raises(ValidationError, match="Epistemic gate violation"):
        WorkAnalysisBundle.model_validate(legacy_raw)

    # 2. Explicit migration succeeds, preserves all entities losslessly, downgrades unreviewed claims, never fabricates hashes
    migrated, mig_report = migrate_work_analysis_bundle_v1_0_to_v1_1(legacy_raw)
    assert migrated.schema_version == WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION == "1.1.0"
    assert mig_report["migration_implies_musicological_verification"] is False
    assert mig_report["lossless_entity_counts_verified"] is True
    assert mig_report["total_changes_recorded"] >= 10
    assert migrated.canonical_semantic_digest is None
    assert mig_report["hash_verification_status"]["canonical_semantic_digest"] == "pending_verification_missing_in_v1_0"
    assert all(
        m.derivation_status != "verified_derivation"
        for m in migrated.discovered_motifs
        if m.provenance_source == "automated_deterministic" and m.review_evidence_id is None
    )

    # 3. Ledger schema & 6 independent status axes verification
    ledger = yaml.safe_load((paths.root / "docs/project_status_ledger.yaml").read_text(encoding="utf-8"))
    assert ledger["package_version"] == __version__
    assert ledger["schema_versions"]["work_analysis_bundle"] == WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION
    assert ledger["schema_versions"]["gate_profile"] == GATE_PROFILE_SCHEMA_VERSION
    required_axes = {
        "implementation_status",
        "technical_validation_status",
        "musicological_review_status",
        "generalization_status",
        "creative_transfer_status",
        "artistic_review_status",
    }
    for tid, tdata in ledger["tickets"].items():
        assert required_axes.issubset(set(tdata.keys())), f"Missing status axes in ledger ticket {tid}"

    # 4. Verify CLI invocations across README.md and all 7 active SKILL.md files match actual argparse parsers!
    import importlib

    doc_files = [paths.root / "README.md", *sorted((paths.root / ".agents/skills").glob("*/SKILL.md"))]
    cli_pattern = re.compile(r"python -m (medtner\.[a-z_]+\.cli)(?:\s+([a-z-]+))?(.*)")
    checked_cmds = 0
    for df in doc_files:
        for line in df.read_text(encoding="utf-8").splitlines():
            m = cli_pattern.search(line)
            if not m:
                continue
            mod_name, subcmd, rest = m.group(1), m.group(2), m.group(3)
            mod = importlib.import_module(mod_name)
            parser = mod.build_parser()
            checked_cmds += 1
            # Extract all --flags mentioned on the same line
            flags = re.findall(r"--[a-z][a-z0-9-]+", rest)
            subparsers_actions = [
                a for a in parser._actions if getattr(a, "choices", None) and isinstance(a.choices, dict)
            ]
            target_parser = parser
            if subparsers_actions and subcmd and not subcmd.startswith("--"):
                choices = subparsers_actions[0].choices
                assert subcmd in choices, f"{df.name}: unknown subcommand {subcmd!r} for {mod_name}"
                target_parser = choices[subcmd]
            valid_opts = {opt for act in target_parser._actions for opt in act.option_strings}
            for fl in flags:
                assert fl in valid_opts, f"{df.name}: undocumented/invalid flag {fl!r} for {mod_name} {subcmd}"
    assert checked_cmds >= 15


def test_next04_r04_catalog_invariants_null_scope_repeats_and_strict_gate(tmp_path: Path) -> None:
    """NEXT-04 (R-04a/b/c/d): Full melodic+motor catalog count invariants, within_length_exploratory, multi-movement repeat guard, strict gate."""
    paths = ProjectPaths.from_root()
    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)

    # 1. R-04a: Unlimited catalog preserves 100% of qualified melodic & motor candidates and satisfies exact count invariant
    sl_full = discover_seedless_motifs(score, null_trials=15, max_selected_melodic=8, max_catalog_entries=None)
    ledger = sl_full["search_ledger"]
    mel_counts = ledger["melodic_selection_status_counts"]
    assert sum(mel_counts.values()) == ledger["qualified_melodic_clusters_count"]
    assert ledger["melodic_catalog_recorded_count"] == ledger["qualified_melodic_clusters_count"]
    assert ledger["melodic_catalog_truncated"] is False
    assert mel_counts["not_selected_due_to_limit"] > 0

    mot_counts = ledger["motor_selection_status_counts"]
    assert sum(mot_counts.values()) == ledger["qualified_motor_clusters_count"]
    assert ledger["motor_catalog_recorded_count"] == ledger["qualified_motor_clusters_count"]

    # Changing selection limit preserves exact sum invariant
    sl_lim3 = discover_seedless_motifs(score, null_trials=15, max_selected_melodic=3, max_catalog_entries=10)
    l3 = sl_lim3["search_ledger"]
    assert sum(l3["melodic_selection_status_counts"].values()) == l3["qualified_melodic_clusters_count"]
    assert l3["melodic_selection_status_counts"]["selected"] == 3
    assert l3["melodic_catalog_truncated"] is True
    assert l3["melodic_catalog_omitted_count"] == l3["qualified_melodic_clusters_count"] - 10

    # 2. R-04b: within_length_exploratory naming and never auto-labeling seedless development score as held_out
    for dm in sl_full["discovered_motifs"]:
        assert dm.null_evaluation is not None
        assert dm.null_evaluation.max_stat_adjustment_scope == "within_length_exploratory"
        assert dm.null_evaluation.evaluation_split == "development"
        assert dm.null_evaluation.discovery_mode == "seedless"
        assert dm.null_evaluation.reference_conditioning == "unconditioned"

    # 3. R-04c: Incomplete repeat inspection (mov_1 inspected, mov_2 NOT inspected) MUST yield unknown + None + block performance order
    mm = _build_two_movement_synthetic_score()
    mm_partial_diag = mm.model_copy(
        update={
            "diagnostics": ConversionDiagnostics(
                source_format="musicxml",
                repeat_inspection_completed=True,
                inspected_movement_ids=["mov_1"],  # mov_2 omitted!
                active_repeat_volta_jump_count=0,
            )
        }
    )
    m1_eids = [e.event_id for e in mm.movements[0].measures[0].part_measures[0].staves[0].voices[0].events]
    seed = MotifSeedSpec(
        seed_id="seed.r04c",
        motif_family_id="FAM_R04C",
        family_name="R04C Test",
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        event_ids=m1_eids,
        analytical_description="Multi-movement partial repeat inspection test.",
    )
    art_unknown = detect_motif_lineage(score=mm_partial_diag, seeds=[seed])
    assert art_unknown.repeat_verification_status == "unknown"
    assert art_unknown.active_repeat_volta_jump_count is None
    assert art_unknown.applicability_scope["long_range_performance_order_inferred"] is False
    with pytest.raises(ValueError, match="repeat_verification_status='unknown'"):
        detect_motif_lineage(score=mm_partial_diag, seeds=[seed], require_verified_repeat_order=True)

    # Passing another work's repeat-free raw MSCX (mismatched SHA-256) MUST fail closed!
    raw_op26 = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    with pytest.raises(ValueError, match="mismatched raw source"):
        detect_motif_lineage(score=mm_partial_diag, seeds=[seed], raw_mscx_path=raw_op26)

    # 4. R-04d: strict_gate_mode rejects missing provenance args and mismatched raw SHA-256
    bundle = run_mb035b_bounded_holistic_analysis(
        score,
        motif_mode="seedless_only",
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=15,
    )
    with pytest.raises(ValueError, match="strict_gate_mode requires valid_claim_ids"):
        verify_work_analysis_bundle_integrity(
            bundle,
            score,
            expected_canonical_file_sha256=can_sha,
            expected_canonical_semantic_digest=sem_dig,
            valid_claim_ids=None,
            strict_gate_mode=True,
        )
    kb = load_knowledge_bundle(paths.knowledge_dir)
    valid_claims = {c.claim_id for c in kb.claims}
    with pytest.raises(ValueError, match="strict_gate_mode source_file_sha256 mismatch"):
        verify_work_analysis_bundle_integrity(
            bundle,
            score,
            expected_canonical_file_sha256=can_sha,
            expected_canonical_semantic_digest=sem_dig,
            expected_source_file_sha256="0" * 64,
            valid_claim_ids=valid_claims,
            strict_gate_mode=True,
        )
