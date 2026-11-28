"""Explicit versioned migration from legacy WorkAnalysisBundle v1.0.0 to v1.1.0 (R-03)."""

from __future__ import annotations

import copy
from typing import Any

from medtner import WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION, __version__
from medtner.analysis.models import WorkAnalysisBundle


def migrate_work_analysis_bundle_v1_0_to_v1_1(
    raw_payload: dict[str, Any],
) -> tuple[WorkAnalysisBundle, dict[str, Any]]:
    """Migrate a legacy v1.0.0 WorkAnalysisBundle dict to v1.1.0 without auto-promoting unreviewed claims (R-03).

    - Never mutates raw_payload in place.
    - Never fabricates SHA-256 hashes (missing hashes stay None and are logged as pending verification).
    - Downgrades unreviewed automated verified_derivation / primary_thematic_nucleus claims with full audit trail.
    - Forces invalidated entities lacking valid v1.1.0 StaleReviewResolutionRecord back to pending_reanalysis.
    - Preserves 100% of score events, survey slices, nodes, edges, motifs, and valid relations.
    """
    src_ver = raw_payload.get("schema_version")
    if src_ver != "1.0.0":
        raise ValueError(
            f"migrate_work_analysis_bundle_v1_0_to_v1_1 expects schema_version='1.0.0', got {src_ver!r}."
        )

    data = copy.deepcopy(raw_payload)
    changes: list[dict[str, Any]] = []

    def _log(entity_kind: str, entity_id: str, field: str, old_val: Any, new_val: Any, reason: str) -> None:
        changes.append(
            {
                "entity_kind": entity_kind,
                "entity_id": entity_id,
                "field": field,
                "old_value": old_val,
                "new_value": new_val,
                "reason": reason,
            }
        )

    # 1. Record input counts for lossless content preservation verification
    pre_counts = {
        "measure_voice_survey": len(data.get("measure_voice_survey", [])),
        "discovered_motifs": len(data.get("discovered_motifs", [])),
        "graph_nodes": len(data.get("graph", {}).get("nodes", [])),
        "graph_edges": len(data.get("graph", {}).get("edges", [])),
        "deep_event_analyses": len(data.get("deep_event_analyses", [])),
        "compositional_choice_studies": len(data.get("compositional_choice_studies", [])),
    }

    # 2. Schema & engine metadata (missing hashes stay None, never fake strings!)
    data["schema_version"] = WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION
    if not data.get("engine_version"):
        data["engine_version"] = f"migrated_from_v1_0_by_{__version__}"
    hash_status: dict[str, str] = {}
    for h_field in ("source_file_sha256", "canonical_score_sha256", "canonical_semantic_digest"):
        if not data.get(h_field):
            data[h_field] = None
            hash_status[h_field] = "pending_verification_missing_in_v1_0"
        else:
            hash_status[h_field] = "present_in_v1_0_unverified_by_migration"

    # 3. Downgrade unreviewed automated verified_derivation / primary_thematic_nucleus on motifs
    for m in data.get("discovered_motifs", []):
        fid = str(m.get("family_id", "unknown"))
        prov = m.get("provenance_source", "automated_deterministic")
        m["provenance_source"] = prov
        if prov == "automated_deterministic" and not m.get("review_evidence_id"):
            if m.get("derivation_status") == "verified_derivation":
                _log(
                    "discovered_motif",
                    fid,
                    "derivation_status",
                    "verified_derivation",
                    "plausible_derivation_hypothesis",
                    "Downgraded unreviewed v1.0.0 automated verified_derivation claim during migration.",
                )
                m["derivation_status"] = "plausible_derivation_hypothesis"
            if m.get("compositional_importance") in (
                "primary_thematic_nucleus",
                "contrasting_episode_nucleus",
            ):
                old_imp = m["compositional_importance"]
                _log(
                    "discovered_motif",
                    fid,
                    "compositional_importance",
                    old_imp,
                    "candidate_recurring_melodic_material",
                    "Downgraded unreviewed v1.0.0 automated thematic nucleus promotion during migration.",
                )
                m["compositional_importance"] = "candidate_recurring_melodic_material"
        if m.get("null_evaluation") is not None:
            ne = m["null_evaluation"]
            ne.setdefault("max_stat_adjustment_scope", "within_length_exploratory")
            ne.setdefault("evaluation_split", "in_sample")

    # 4. Downgrade unreviewed automated verified_derivation on graph edges
    graph = data.setdefault("graph", {"nodes": [], "edges": [], "edition_correspondences": []})
    for ed in graph.get("edges", []):
        eid = str(ed.get("edge_id", "unknown"))
        prov = ed.get("provenance_source", "automated_deterministic")
        ed["provenance_source"] = prov
        if (
            prov == "automated_deterministic"
            and ed.get("derivation_status") == "verified_derivation"
            and not ed.get("review_evidence_id")
        ):
            _log(
                "graph_edge",
                eid,
                "derivation_status",
                "verified_derivation",
                "plausible_derivation_hypothesis",
                "Downgraded unreviewed v1.0.0 automated edge verified_derivation during migration.",
            )
            ed["derivation_status"] = "plausible_derivation_hypothesis"

    # 5. Separate hardcoded / curated interpretive prose provenance
    has_curated_prose = bool(
        data.get("deep_event_analyses") or data.get("compositional_choice_studies")
    )
    for d in data.get("deep_event_analyses", []):
        did = str(d.get("record_id", "unknown"))
        if d.get("provenance_source") != "independent_human_review":
            old_p = d.get("provenance_source")
            if old_p != "project_curated_reference":
                _log(
                    "deep_event",
                    did,
                    "provenance_source",
                    old_p,
                    "project_curated_reference",
                    "Tagged legacy v1.0.0 deep-event prose explicitly as project_curated_reference.",
                )
            d["provenance_source"] = "project_curated_reference"
        d.setdefault("responsibility_kind", "interpretation")
        d.setdefault("reanalysis_status", "stale" if d.get("review_stale") else "current")

    for st in data.get("compositional_choice_studies", []):
        sid = str(st.get("study_id", "unknown"))
        if st.get("provenance_source") != "independent_human_review":
            old_p = st.get("provenance_source")
            if old_p != "project_curated_reference":
                _log(
                    "choice_study",
                    sid,
                    "provenance_source",
                    old_p,
                    "project_curated_reference",
                    "Tagged legacy v1.0.0 choice study explicitly as project_curated_reference.",
                )
            st["provenance_source"] = "project_curated_reference"
        st.setdefault("responsibility_kind", "creative_choice")
        st.setdefault("reanalysis_status", "stale" if st.get("review_stale") else "current")

    if not data.get("reference_annotation_mode"):
        data["reference_annotation_mode"] = (
            "attached_with_explicit_provenance" if has_curated_prose else "excluded_pure_automated"
        )

    # 6. Legacy stale invalidations without v1.1.0 execution-backed resolutions MUST revert to pending_reanalysis
    inv_hist = data.get("invalidation_history", [])
    invalidated_nodes = {nid for inv in inv_hist for nid in inv.get("impacted_node_ids", [])}
    invalidated_deeps = {did for inv in inv_hist for did in inv.get("impacted_deep_event_ids", [])}
    invalidated_studies = {
        sid for inv in inv_hist for sid in inv.get("impacted_choice_study_ids", [])
    }

    if data.get("stale_review_resolutions"):
        _log(
            "bundle",
            str(data.get("bundle_id", "unknown")),
            "stale_review_resolutions",
            len(data["stale_review_resolutions"]),
            0,
            "Cleared legacy v1.0.0 stale resolutions lacking v1.1.0 execution/pre-post digest evidence.",
        )
        data["stale_review_resolutions"] = []

    for n in graph.get("nodes", []):
        nid = str(n.get("node_id", "unknown"))
        n.setdefault("responsibility_kind", "computed_observation")
        if nid in invalidated_nodes and not n.get("review_stale"):
            _log(
                "graph_node",
                nid,
                "review_stale",
                False,
                True,
                "Reverted unjustified v1.0.0 stale clearance to pending_reanalysis.",
            )
            n["review_stale"] = True
            n["reanalysis_status"] = "pending_reanalysis"
        else:
            n["reanalysis_status"] = "stale" if n.get("review_stale") else "current"

    for d in data.get("deep_event_analyses", []):
        did = str(d.get("record_id", "unknown"))
        if did in invalidated_deeps and not d.get("review_stale"):
            _log(
                "deep_event",
                did,
                "review_stale",
                False,
                True,
                "Reverted unjustified v1.0.0 stale clearance to pending_reanalysis.",
            )
            d["review_stale"] = True
            d["reanalysis_status"] = "pending_reanalysis"

    for st in data.get("compositional_choice_studies", []):
        sid = str(st.get("study_id", "unknown"))
        if sid in invalidated_studies and not st.get("review_stale"):
            _log(
                "choice_study",
                sid,
                "review_stale",
                False,
                True,
                "Reverted unjustified v1.0.0 stale clearance to pending_reanalysis.",
            )
            st["review_stale"] = True
            st["reanalysis_status"] = "pending_reanalysis"

    # 7. Ensure completion matrix never overclaims creative transfer or independent human review
    cm = data.get("completion_matrix", {})
    if cm.get("independent_interpretive_audit") == "independent_human_expert_verified":
        _log(
            "completion_matrix",
            str(data.get("bundle_id", "unknown")),
            "independent_interpretive_audit",
            "independent_human_expert_verified",
            "deterministic_null_and_completeness_audit_only",
            "Legacy v1.0.0 bundle lacks independent human review evidence.",
        )
        cm["independent_interpretive_audit"] = "deterministic_null_and_completeness_audit_only"
    if cm.get("creative_transfer_validation") != "untested":
        _log(
            "completion_matrix",
            str(data.get("bundle_id", "unknown")),
            "creative_transfer_validation",
            cm.get("creative_transfer_validation"),
            "untested",
            "Creative hypotheses only; creative transfer remains untested.",
        )
        cm["creative_transfer_validation"] = "untested"

    # If stale entities exist after reverting legacy clearances, keep Pass 5/6 status honest
    any_stale_after = (
        any(n.get("review_stale") for n in graph.get("nodes", []))
        or any(d.get("review_stale") for d in data.get("deep_event_analyses", []))
        or any(s.get("review_stale") for s in data.get("compositional_choice_studies", []))
    )
    if any_stale_after:
        for p_rec in data.get("pass_ledger", []):
            if p_rec.get("pass_number") in (5, 6) and p_rec.get("status") in (
                "completed_bounded",
                "reference_attached_not_auto_generated",
            ):
                old_ps = p_rec["status"]
                p_rec["status"] = "review_pending_stale"
                _log(
                    "pass_ledger",
                    f"pass_{p_rec['pass_number']}",
                    "status",
                    old_ps,
                    "review_pending_stale",
                    "Pass status updated to reflect reverted legacy stale entities.",
                )

    migrated = WorkAnalysisBundle.model_validate(data)
    post_counts = {
        "measure_voice_survey": len(migrated.measure_voice_survey),
        "discovered_motifs": len(migrated.discovered_motifs),
        "graph_nodes": len(migrated.graph.nodes),
        "graph_edges": len(migrated.graph.edges),
        "deep_event_analyses": len(migrated.deep_event_analyses),
        "compositional_choice_studies": len(migrated.compositional_choice_studies),
    }
    if pre_counts != post_counts:
        raise ValueError(f"Migration content loss detected: pre={pre_counts} != post={post_counts}")

    report: dict[str, Any] = {
        "source_schema_version": "1.0.0",
        "target_schema_version": WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION,
        "bundle_id": migrated.bundle_id,
        "migration_implies_musicological_verification": False,
        "lossless_entity_counts_verified": True,
        "entity_counts": post_counts,
        "hash_verification_status": hash_status,
        "total_changes_recorded": len(changes),
        "changes": changes,
    }
    return migrated, report
