"""Persistent WorkMemoryStore managing identity-scoped context queries, atomic writes, and hash-bound stale review (MB-035A/B)."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from medtner.analysis.models import (
    AnalyticalNode,
    DependencyInvalidationRecord,
    LayerRelationEdge,
    MultiLayerAnalysisGraph,
    RetrospectiveRevisionEntry,
    ScoreCoordinateSpan,
    StaleReviewResolutionRecord,
    WorkAnalysisBundle,
)
from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.knowledge.loader import serialize_canonical_json


def _span_overlaps_window(
    span: ScoreCoordinateSpan,
    *,
    work_id: str | None,
    edition_id: str | None,
    score_version_id: str | None,
    movement_id: str,
    mc_start: int,
    mc_end: int,
    part_id: str | None = None,
    staff_number: int | None = None,
    voice_id: str | None = None,
) -> bool:
    """Identity-scoped coordinate overlap check respecting discontiguous event sets (MEM-01, MEM-02)."""
    if work_id is not None and span.work_id != work_id:
        return False
    if edition_id is not None and span.edition_id != edition_id:
        return False
    if score_version_id is not None and span.score_version_id != score_version_id:
        return False
    if span.movement_id != movement_id:
        return False
    if part_id is not None and span.part_id is not None and span.part_id != part_id:
        return False
    if staff_number is not None and span.staff_number is not None and span.staff_number != staff_number:
        return False
    if voice_id is not None and span.voice_id is not None and span.voice_id != voice_id:
        return False

    if span.is_discontiguous_event_set and span.discontiguous_measure_mcs:
        return any(mc_start <= m_mc <= mc_end for m_mc in span.discontiguous_measure_mcs)

    return not (span.measure_mc_end < mc_start or span.measure_mc_start > mc_end)


class WorkMemoryStore:
    """Whole-work persistent analytical memory enforcing work/edition identity, atomic saves, and explicit stale resolution."""

    def __init__(self, bundle: WorkAnalysisBundle) -> None:
        normalized_nodes = [n.with_computed_digest() for n in bundle.graph.nodes]
        norm_graph = bundle.graph.model_copy(update={"nodes": normalized_nodes})
        self._bundle = bundle.model_copy(update={"graph": norm_graph})

    @property
    def bundle(self) -> WorkAnalysisBundle:
        return self._bundle

    @classmethod
    def load(cls, path: Path) -> WorkMemoryStore:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(WorkAnalysisBundle.model_validate(raw))

    def save(self, path: Path, *, paths: ProjectPaths | None = None) -> Path:
        """Validate schema and atomically persist bundle without losing invalidation history (MEM-05)."""
        resolved_paths = paths or ProjectPaths.from_root()
        assert_safe_output_path(
            path,
            resolved_paths,
            is_synthetic_fixture=self._bundle.is_synthetic_fixture,
        )
        validated = WorkAnalysisBundle.model_validate(self._bundle.model_dump(mode="json"))
        serialized = serialize_canonical_json(validated.model_dump(mode="json"))

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return path

    def query_window_context(
        self,
        *,
        movement_id: str,
        measure_mc_start: int,
        measure_mc_end: int,
        overlap_bars: int = 2,
        work_id: str | None = None,
        edition_id: str | None = None,
        score_version_id: str | None = None,
        part_id: str | None = None,
        staff_number: int | None = None,
        voice_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve identity-scoped macro overview, buffered local nodes, past/future motif links, and stale statuses (MEM-01..03)."""
        target_work = work_id if work_id is not None else self._bundle.work_unit.parent_work_id
        target_edition = (
            edition_id if edition_id is not None else self._bundle.work_unit.primary_edition_id
        )
        target_version = (
            score_version_id
            if score_version_id is not None
            and score_version_id != "unspecified"
            else (
                self._bundle.work_unit.primary_score_version_id
                if self._bundle.work_unit.primary_score_version_id != "unspecified"
                else None
            )
        )

        eff_start = max(1, measure_mc_start - max(0, overlap_bars))
        eff_end = measure_mc_end + max(0, overlap_bars)

        macro_nodes: list[AnalyticalNode] = []
        window_nodes: list[AnalyticalNode] = []
        window_node_ids: set[str] = set()

        for node in self._bundle.graph.nodes:
            if node.layer in (8, 9, 10) and target_work in node.covered_work_ids:
                if node.layer >= 9 or movement_id in node.covered_movement_ids:
                    macro_nodes.append(node)
            if any(
                _span_overlaps_window(
                    sp,
                    work_id=target_work,
                    edition_id=target_edition,
                    score_version_id=target_version,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                    part_id=part_id,
                    staff_number=staff_number,
                    voice_id=voice_id,
                )
                for sp in node.coordinate_spans
            ):
                window_nodes.append(node)
                window_node_ids.add(node.node_id)

        long_range_edges: list[LayerRelationEdge] = [
            e
            for e in self._bundle.graph.edges
            if (e.source_node_id in window_node_ids or e.target_node_id in window_node_ids)
            and e.direction
            in (
                "long_range_horizontal",
                "top_down_reinterpretation",
                "cross_movement",
                "cross_work",
                "simultaneous_vertical_combination",
                "temporal_co_occurrence",
                "overlapping_phrase_elision",
            )
        ]

        active_motifs = []
        for m in self._bundle.discovered_motifs:
            check_spans = m.full_occurrences or m.anchor_spans
            all_spans = [*check_spans, *m.fragment_occurrences]
            if any(
                _span_overlaps_window(
                    sp,
                    work_id=target_work,
                    edition_id=target_edition,
                    score_version_id=target_version,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                    part_id=part_id,
                    staff_number=staff_number,
                    voice_id=voice_id,
                )
                for sp in all_spans
            ):
                active_motifs.append(m)

        competing = [
            c
            for c in self._bundle.competing_interpretations
            if any(
                _span_overlaps_window(
                    sp,
                    work_id=target_work,
                    edition_id=target_edition,
                    score_version_id=target_version,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                )
                for sp in c.coordinate_spans
            )
        ]

        questions = [
            q
            for q in self._bundle.open_questions
            if not q.coordinate_spans
            or any(
                _span_overlaps_window(
                    sp,
                    work_id=target_work,
                    edition_id=target_edition,
                    score_version_id=target_version,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                )
                for sp in q.coordinate_spans
            )
        ]

        return {
            "queried_work_id": target_work,
            "queried_edition_id": target_edition,
            "queried_score_version_id": target_version,
            "queried_movement_id": movement_id,
            "core_measure_mc_range": [measure_mc_start, measure_mc_end],
            "buffered_measure_mc_range": [eff_start, eff_end],
            "macro_overview_nodes": [n.model_dump(mode="json") for n in macro_nodes],
            "window_nodes": [n.model_dump(mode="json") for n in window_nodes],
            "long_range_and_cross_layer_edges": [
                e.model_dump(mode="json") for e in long_range_edges
            ],
            "active_motif_families": [m.model_dump(mode="json") for m in active_motifs],
            "competing_interpretations": [c.model_dump(mode="json") for c in competing],
            "open_questions": [q.model_dump(mode="json") for q in questions],
            "stale_nodes_in_window": sorted(
                n.node_id for n in window_nodes if n.review_stale
            ),
            "stale_deep_events": sorted(
                d.record_id for d in self._bundle.deep_event_analyses if d.review_stale
            ),
            "stale_choice_studies": sorted(
                s.study_id for s in self._bundle.compositional_choice_studies if s.review_stale
            ),
        }

    def update_node_and_invalidate_dependents(
        self,
        updated_node: AnalyticalNode,
        *,
        reason: str,
    ) -> DependencyInvalidationRecord | None:
        """Replace an existing node (or insert a new one) and mark all transitive dependents review_stale=True."""
        new_node = updated_node.with_computed_digest()
        existing_map = {n.node_id: n for n in self._bundle.graph.nodes}
        prev_node = existing_map.get(new_node.node_id)

        if (
            prev_node is not None
            and prev_node.content_digest_sha256 == new_node.content_digest_sha256
        ):
            return None

        impacted_node_ids = (
            self._bundle.graph.find_impacted_dependents({new_node.node_id})
            if prev_node is not None
            else []
        )
        impacted_set = set(impacted_node_ids)
        trigger_set = {new_node.node_id} | impacted_set

        updated_nodes_list: list[AnalyticalNode] = []
        replaced = False
        for n in self._bundle.graph.nodes:
            if n.node_id == new_node.node_id:
                updated_nodes_list.append(new_node)
                replaced = True
            elif n.node_id in impacted_set:
                updated_nodes_list.append(n.model_copy(update={"review_stale": True}))
            else:
                updated_nodes_list.append(n)
        if not replaced:
            updated_nodes_list.append(new_node)

        impacted_deep_ids: list[str] = []
        new_deep_list = []
        for d in self._bundle.deep_event_analyses:
            if set(d.depends_on_node_ids) & trigger_set and prev_node is not None:
                impacted_deep_ids.append(d.record_id)
                new_deep_list.append(d.model_copy(update={"review_stale": True}))
            else:
                new_deep_list.append(d)

        impacted_study_ids: list[str] = []
        new_studies_list = []
        for st in self._bundle.compositional_choice_studies:
            if set(st.depends_on_node_ids) & trigger_set and prev_node is not None:
                impacted_study_ids.append(st.study_id)
                new_studies_list.append(st.model_copy(update={"review_stale": True}))
            else:
                new_studies_list.append(st)

        inv_rec: DependencyInvalidationRecord | None = None
        new_inv_hist = list(self._bundle.invalidation_history)
        if prev_node is not None and (
            impacted_node_ids or impacted_deep_ids or impacted_study_ids
        ):
            inv_idx = len(new_inv_hist) + 1
            inv_rec = DependencyInvalidationRecord(
                invalidation_id=f"inv.{self._bundle.bundle_id}.{inv_idx:03d}",
                changed_entity_ids=[new_node.node_id],
                previous_digests={new_node.node_id: prev_node.content_digest_sha256},
                new_digests={new_node.node_id: new_node.content_digest_sha256},
                impacted_node_ids=impacted_node_ids,
                impacted_deep_event_ids=impacted_deep_ids,
                impacted_choice_study_ids=impacted_study_ids,
                reason=reason,
            )
            new_inv_hist.append(inv_rec)

        new_graph = MultiLayerAnalysisGraph(
            nodes=updated_nodes_list,
            edges=self._bundle.graph.edges,
            edition_correspondences=self._bundle.graph.edition_correspondences,
        )
        self._bundle = self._bundle.model_copy(
            update={
                "graph": new_graph,
                "deep_event_analyses": new_deep_list,
                "compositional_choice_studies": new_studies_list,
                "invalidation_history": new_inv_hist,
            }
        )
        return inv_rec

    def _compute_upstream_digests_for_node_ids(self, direct_up_ids: list[str]) -> dict[str, str]:
        """Collect current content_digest_sha256 for all direct and transitive upstream ancestor nodes."""
        node_map = {n.node_id: n for n in self._bundle.graph.nodes}
        rev_up: dict[str, set[str]] = {}
        for n in self._bundle.graph.nodes:
            ups = set(n.depends_on_node_ids) | set(n.parent_node_ids)
            rev_up[n.node_id] = ups
        for e in self._bundle.graph.edges:
            rev_up.setdefault(e.target_node_id, set()).add(e.source_node_id)

        ancestors: set[str] = set()
        frontier = list(direct_up_ids)
        while frontier:
            curr = frontier.pop(0)
            if curr in ancestors or curr not in node_map:
                continue
            ancestors.add(curr)
            for u in sorted(rev_up.get(curr, ())):
                if u not in ancestors:
                    frontier.append(u)
        return {aid: node_map[aid].content_digest_sha256 for aid in sorted(ancestors)}

    def resolve_stale_entity(
        self,
        *,
        target_entity_kind: Literal["node", "deep_event", "choice_study"],
        target_entity_id: str,
        invalidation_id: str,
        resolution_method: Literal[
            "deterministic_reexecution",
            "curator_reassessment",
            "independent_human_review",
        ],
        reviewer_id: str,
        outcome_summary: str,
    ) -> StaleReviewResolutionRecord:
        """Explicitly resolve review_stale on ONE entity bound to current upstream digests (FIX-05)."""
        inv_ids = {inv.invalidation_id for inv in self._bundle.invalidation_history}
        if invalidation_id not in inv_ids:
            raise ValueError(f"Unknown invalidation_id {invalidation_id!r}.")

        node_map = {n.node_id: n for n in self._bundle.graph.nodes}
        incoming_edge_sources = {
            e.source_node_id
            for e in self._bundle.graph.edges
            if e.target_node_id == target_entity_id
        }

        if target_entity_kind == "node":
            if target_entity_id not in node_map:
                raise KeyError(f"Unknown node {target_entity_id!r}.")
            target_n = node_map[target_entity_id]
            up_digests = self._compute_upstream_digests_for_node_ids(
                sorted(
                    set(target_n.depends_on_node_ids)
                    | set(target_n.parent_node_ids)
                    | incoming_edge_sources
                )
            )
            if not up_digests:
                up_digests = {target_n.node_id: target_n.content_digest_sha256}
            new_nodes = [
                n.model_copy(
                    update={
                        "review_stale": False,
                        "last_reviewed_upstream_digests": up_digests,
                    }
                )
                if n.node_id == target_entity_id
                else n
                for n in self._bundle.graph.nodes
            ]
            new_deep = self._bundle.deep_event_analyses
            new_studies = self._bundle.compositional_choice_studies

        elif target_entity_kind == "deep_event":
            target_d = next(
                (d for d in self._bundle.deep_event_analyses if d.record_id == target_entity_id),
                None,
            )
            if target_d is None:
                raise KeyError(f"Unknown deep_event {target_entity_id!r}.")
            up_digests = self._compute_upstream_digests_for_node_ids(
                list(target_d.depends_on_node_ids)
            )
            new_nodes = self._bundle.graph.nodes
            new_deep = [
                d.model_copy(
                    update={
                        "review_stale": False,
                        "last_reviewed_upstream_digests": up_digests,
                    }
                )
                if d.record_id == target_entity_id
                else d
                for d in self._bundle.deep_event_analyses
            ]
            new_studies = self._bundle.compositional_choice_studies

        elif target_entity_kind == "choice_study":
            target_s = next(
                (
                    s
                    for s in self._bundle.compositional_choice_studies
                    if s.study_id == target_entity_id
                ),
                None,
            )
            if target_s is None:
                raise KeyError(f"Unknown choice_study {target_entity_id!r}.")
            up_digests = self._compute_upstream_digests_for_node_ids(
                list(target_s.depends_on_node_ids)
            )
            new_nodes = self._bundle.graph.nodes
            new_deep = self._bundle.deep_event_analyses
            new_studies = [
                s.model_copy(
                    update={
                        "review_stale": False,
                        "last_reviewed_upstream_digests": up_digests,
                    }
                )
                if s.study_id == target_entity_id
                else s
                for s in self._bundle.compositional_choice_studies
            ]
        else:
            raise ValueError(f"Unsupported target_entity_kind {target_entity_kind!r}.")

        res_idx = len(self._bundle.stale_review_resolutions) + 1
        res_rec = StaleReviewResolutionRecord(
            resolution_id=f"res.{self._bundle.bundle_id}.{res_idx:03d}",
            invalidation_id=invalidation_id,
            target_entity_kind=target_entity_kind,
            target_entity_id=target_entity_id,
            reviewed_upstream_digests=up_digests,
            resolution_method=resolution_method,
            reviewer_id=reviewer_id,
            outcome_summary=outcome_summary,
        )
        new_graph = self._bundle.graph.model_copy(update={"nodes": new_nodes})
        self._bundle = self._bundle.model_copy(
            update={
                "graph": new_graph,
                "deep_event_analyses": new_deep,
                "compositional_choice_studies": new_studies,
                "stale_review_resolutions": [*self._bundle.stale_review_resolutions, res_rec],
            }
        )
        return res_rec

    def append_retrospective_revision(
        self,
        target_node_id: str,
        revision: RetrospectiveRevisionEntry,
    ) -> DependencyInvalidationRecord | None:
        """Append a Pass 6 retrospective re-interpretation to an earlier node and invalidate dependents."""
        node_map = {n.node_id: n for n in self._bundle.graph.nodes}
        if target_node_id not in node_map:
            raise KeyError(f"Unknown target_node_id {target_node_id!r} in WorkMemoryStore.")
        orig = node_map[target_node_id]
        revised = orig.model_copy(
            update={"retrospective_revisions": [*orig.retrospective_revisions, revision]}
        )
        return self.update_node_and_invalidate_dependents(
            revised,
            reason=f"Pass {revision.pass_number} retrospective revision {revision.revision_id} from {revision.triggered_by_node_id}",
        )
