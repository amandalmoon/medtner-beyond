"""Persistent WorkMemoryStore managing multi-pass context queries, revisions, and dependency invalidation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medtner.analysis.models import (
    AnalyticalNode,
    DependencyInvalidationRecord,
    LayerRelationEdge,
    MultiLayerAnalysisGraph,
    RetrospectiveRevisionEntry,
    ScoreCoordinateSpan,
    WorkAnalysisBundle,
)
from medtner.knowledge.loader import serialize_canonical_json


def _span_overlaps_window(
    span: ScoreCoordinateSpan,
    *,
    movement_id: str,
    mc_start: int,
    mc_end: int,
) -> bool:
    if span.movement_id != movement_id:
        return False
    return not (span.measure_mc_end < mc_start or span.measure_mc_start > mc_end)


class WorkMemoryStore:
    """Whole-work persistent analytical memory preventing context loss and tracking stale dependents."""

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

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._bundle.model_dump(mode="json")
        path.write_text(serialize_canonical_json(payload), encoding="utf-8", newline="\n")
        return path

    def query_window_context(
        self,
        *,
        movement_id: str,
        measure_mc_start: int,
        measure_mc_end: int,
        overlap_bars: int = 2,
    ) -> dict[str, Any]:
        """Retrieve macro overview, adaptive buffered local nodes, long-range links, competing readings, and open questions."""
        eff_start = max(1, measure_mc_start - max(0, overlap_bars))
        eff_end = measure_mc_end + max(0, overlap_bars)

        macro_nodes: list[AnalyticalNode] = []
        window_nodes: list[AnalyticalNode] = []
        window_node_ids: set[str] = set()

        for node in self._bundle.graph.nodes:
            if node.layer in (8, 9, 10):
                if node.layer >= 9 or movement_id in node.covered_movement_ids:
                    macro_nodes.append(node)
            if any(
                _span_overlaps_window(
                    sp,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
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
                "overlapping_phrase_elision",
            )
        ]

        active_motifs = [
            m
            for m in self._bundle.discovered_motifs
            if any(
                _span_overlaps_window(
                    sp,
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                )
                for sp in m.anchor_spans
            )
        ]

        competing = [
            c
            for c in self._bundle.competing_interpretations
            if any(
                _span_overlaps_window(
                    sp,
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
                    movement_id=movement_id,
                    mc_start=eff_start,
                    mc_end=eff_end,
                )
                for sp in q.coordinate_spans
            )
        ]

        return {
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

        if prev_node is not None and prev_node.content_digest_sha256 == new_node.content_digest_sha256:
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
        if prev_node is not None and (impacted_node_ids or impacted_deep_ids or impacted_study_ids):
            inv_idx = len(new_inv_hist) + 1
            inv_rec = DependencyInvalidationRecord(
                invalidation_id=f"inv.{self._bundle.bundle_id}.{inv_idx:03d}",
                changed_entity_ids=[new_node.node_id],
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
