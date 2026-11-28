"""Persistent WorkMemoryStore managing identity-scoped context queries, atomic writes, and hash-bound stale review (MB-035A/B)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from medtner import __version__
from medtner.analysis.models import (
    AnalyticalNode,
    CompositionalChoiceStudy,
    DependencyInvalidationRecord,
    EntityResponsibilityKind,
    EventDeepAnalysisRecord,
    LayerRelationEdge,
    MultiLayerAnalysisGraph,
    RetrospectiveRevisionEntry,
    ReviewerType,
    ScoreCoordinateSpan,
    StaleReviewResolutionRecord,
    WorkAnalysisBundle,
    compute_payload_digest,
)
from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.knowledge.loader import serialize_canonical_json
from medtner.score.models import CanonicalScore


def verify_coordinate_spans_against_score(
    spans: list[ScoreCoordinateSpan],
    score: CanonicalScore,
) -> int:
    """Independently verify every coordinate span (movement, measure, part, staff, voice, event_id, note_id, time) against CanonicalScore (R-01)."""
    if not spans:
        raise ValueError("coordinate_revalidation requires at least one ScoreCoordinateSpan.")

    measure_bounds: dict[tuple[str, int], tuple[str, Fraction, Fraction]] = {}
    event_meta: dict[str, tuple[str, int, str, int, str, Fraction]] = {}
    note_to_event: dict[str, str] = {}

    for mov in score.movements:
        cum_qn = Fraction(0, 1)
        for m in mov.measures:
            m_start = cum_qn
            m_end = cum_qn + m.actual_duration_qn.as_fraction()
            cum_qn = m_end
            measure_bounds[(mov.movement_id, m.measure_mc)] = (m.measure_printed, m_start, m_end)
            for pm in m.part_measures:
                for st in pm.staves:
                    for vc in st.voices:
                        for ev in vc.events:
                            ev_on = ev.onset_in_movement_qn.as_fraction()
                            event_meta[ev.event_id] = (
                                mov.movement_id,
                                m.measure_mc,
                                pm.part_id,
                                st.staff_number,
                                vc.voice_id,
                                ev_on,
                            )
                            for na in ev.notes:
                                if na.note_id:
                                    note_to_event[na.note_id] = ev.event_id

    verified = 0
    for sp in spans:
        if sp.work_id != score.work_id or sp.edition_id != score.edition_id:
            raise ValueError(
                f"Coordinate span work/edition ({sp.work_id}/{sp.edition_id}) != score ({score.work_id}/{score.edition_id})."
            )
        if sp.score_version_id != score.score_version_id:
            raise ValueError(
                f"Coordinate span score_version_id {sp.score_version_id!r} != score {score.score_version_id!r}."
            )
        b0 = measure_bounds.get((sp.movement_id, sp.measure_mc_start))
        b1 = measure_bounds.get((sp.movement_id, sp.measure_mc_end))
        if b0 is None or b1 is None:
            raise ValueError(
                f"Coordinate span references nonexistent movement/measure ({sp.movement_id}, {sp.measure_mc_start}..{sp.measure_mc_end})."
            )
        if sp.measure_printed_start != b0[0] or sp.measure_printed_end != b1[0]:
            raise ValueError(
                f"Coordinate span printed measure ({sp.measure_printed_start}..{sp.measure_printed_end}) != score ({b0[0]}..{b1[0]})."
            )
        t0 = sp.onset_start_in_movement_qn.as_fraction() if sp.onset_start_in_movement_qn is not None else b0[1]
        t1 = sp.end_in_movement_qn.as_fraction() if sp.end_in_movement_qn is not None else b1[2]
        if t0 < b0[1] or t1 > b1[2]:
            raise ValueError(
                f"Coordinate span time [{t0}, {t1}] exceeds measure bounds [{b0[1]}, {b1[2]}]."
            )
        span_eid_set = set(sp.event_ids)
        for eid in sp.event_ids:
            em = event_meta.get(eid)
            if em is None:
                raise ValueError(f"Coordinate span references nonexistent event_id {eid!r}.")
            ev_mov, ev_mc, ev_part, ev_staff, ev_voice, ev_on = em
            if ev_mov != sp.movement_id or not (sp.measure_mc_start <= ev_mc <= sp.measure_mc_end):
                raise ValueError(f"Event {eid!r} lies outside span movement/measure bounds.")
            if sp.part_id is not None and ev_part != sp.part_id:
                raise ValueError(f"Event {eid!r} part {ev_part!r} != {sp.part_id!r}.")
            if sp.staff_number is not None and ev_staff != sp.staff_number:
                raise ValueError(f"Event {eid!r} staff {ev_staff} != {sp.staff_number}.")
            if sp.voice_id is not None and ev_voice != sp.voice_id:
                raise ValueError(f"Event {eid!r} voice {ev_voice!r} != {sp.voice_id!r}.")
            if not (t0 <= ev_on <= t1):
                raise ValueError(f"Event {eid!r} onset {ev_on} lies outside span time [{t0}, {t1}].")
        for nid in sp.note_ids:
            owner_eid = note_to_event.get(nid)
            if owner_eid is None:
                raise ValueError(f"Coordinate span references nonexistent note_id {nid!r}.")
            if span_eid_set and owner_eid not in span_eid_set:
                raise ValueError(f"Note {nid!r} belongs to event {owner_eid!r}, not in span.event_ids.")
        verified += 1
    return verified


@dataclass(frozen=True)
class RegisteredReexecutionSpec:
    """Registered deterministic analytical re-execution handler bound to a responsibility kind (R-01)."""

    function_ref: str
    allowed_responsibility_kind: EntityResponsibilityKind
    engine_version: str
    handler: Callable[[AnalyticalNode, CanonicalScore, dict[str, Any]], tuple[AnalyticalNode, dict[str, Any]]]


def _recompute_span_event_stats(
    node: AnalyticalNode,
    score: CanonicalScore,
    analysis_config: dict[str, Any],
) -> tuple[AnalyticalNode, dict[str, Any]]:
    """Deterministic registered recomputation of span event/notehead/rest/register statistics against CanonicalScore."""
    verify_coordinate_spans_against_score(node.coordinate_spans, score)
    ev_count = 0
    note_count = 0
    rest_count = 0
    midis: list[int] = []
    mov_map = {m.movement_id: m for m in score.movements}

    for sp in node.coordinate_spans:
        mov = mov_map[sp.movement_id]
        target_eids = set(sp.event_ids)
        for meas in mov.measures:
            if not (sp.measure_mc_start <= meas.measure_mc <= sp.measure_mc_end):
                continue
            if sp.is_discontiguous_event_set and sp.discontiguous_measure_mcs:
                if meas.measure_mc not in sp.discontiguous_measure_mcs:
                    continue
            for pm in meas.part_measures:
                if sp.part_id is not None and pm.part_id != sp.part_id:
                    continue
                for st in pm.staves:
                    if sp.staff_number is not None and st.staff_number != sp.staff_number:
                        continue
                    for vc in st.voices:
                        if sp.voice_id is not None and vc.voice_id != sp.voice_id:
                            continue
                        for ev in vc.events:
                            if target_eids and ev.event_id not in target_eids:
                                continue
                            ev_count += 1
                            if ev.kind == "rest":
                                rest_count += 1
                            else:
                                note_count += len(ev.notes)
                                for na in ev.notes:
                                    midis.append(na.sounding_pitch.midi_number)

    output_payload: dict[str, Any] = {
        "function_ref": "medtner.analysis.reexec.recompute_span_event_stats",
        "node_id": node.node_id,
        "recomputed_event_count": ev_count,
        "recomputed_notehead_count": note_count,
        "recomputed_rest_count": rest_count,
        "recomputed_register_min_midi": min(midis) if midis else None,
        "recomputed_register_max_midi": max(midis) if midis else None,
        "analysis_config_keys": sorted(analysis_config.keys()),
    }
    updated_facts = {
        **node.observed_facts,
        "recomputed_event_count": ev_count,
        "recomputed_notehead_count": note_count,
        "recomputed_rest_count": rest_count,
        "recomputed_register_min_midi": output_payload["recomputed_register_min_midi"],
        "recomputed_register_max_midi": output_payload["recomputed_register_max_midi"],
    }
    updated_node = node.model_copy(update={"observed_facts": updated_facts}).with_computed_digest()
    return updated_node, output_payload


REGISTERED_REEXECUTION_FUNCTIONS: dict[str, RegisteredReexecutionSpec] = {
    "medtner.analysis.reexec.recompute_span_event_stats": RegisteredReexecutionSpec(
        function_ref="medtner.analysis.reexec.recompute_span_event_stats",
        allowed_responsibility_kind="computed_observation",
        engine_version=__version__,
        handler=_recompute_span_event_stats,
    ),
}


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
                updated_nodes_list.append(
                    n.model_copy(update={"review_stale": True, "reanalysis_status": "stale"})
                )
            else:
                updated_nodes_list.append(n)
        if not replaced:
            updated_nodes_list.append(new_node)

        impacted_deep_ids: list[str] = []
        new_deep_list = []
        for d in self._bundle.deep_event_analyses:
            if set(d.depends_on_node_ids) & trigger_set and prev_node is not None:
                impacted_deep_ids.append(d.record_id)
                new_deep_list.append(
                    d.model_copy(update={"review_stale": True, "reanalysis_status": "stale"})
                )
            else:
                new_deep_list.append(d)

        impacted_study_ids: list[str] = []
        new_studies_list = []
        for st in self._bundle.compositional_choice_studies:
            if set(st.depends_on_node_ids) & trigger_set and prev_node is not None:
                impacted_study_ids.append(st.study_id)
                new_studies_list.append(
                    st.model_copy(update={"review_stale": True, "reanalysis_status": "stale"})
                )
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

    def _latest_invalidation_for_target(
        self,
        target_entity_kind: Literal["node", "deep_event", "choice_study"],
        target_entity_id: str,
    ) -> DependencyInvalidationRecord | None:
        """Find the most recent DependencyInvalidationRecord impacting this specific entity."""
        latest: DependencyInvalidationRecord | None = None
        for inv in self._bundle.invalidation_history:
            if target_entity_kind == "node" and target_entity_id in inv.impacted_node_ids:
                latest = inv
            elif target_entity_kind == "deep_event" and target_entity_id in inv.impacted_deep_event_ids:
                latest = inv
            elif target_entity_kind == "choice_study" and target_entity_id in inv.impacted_choice_study_ids:
                latest = inv
        return latest

    def mark_pending_reanalysis(
        self,
        *,
        target_entity_kind: Literal["node", "deep_event", "choice_study"],
        target_entity_id: str,
    ) -> None:
        """Mark a stale entity as pending_reanalysis while strictly preserving review_stale=True (R-01)."""
        if target_entity_kind == "node":
            new_nodes = []
            found = False
            for n in self._bundle.graph.nodes:
                if n.node_id == target_entity_id:
                    found = True
                    new_nodes.append(
                        n.model_copy(
                            update={"review_stale": True, "reanalysis_status": "pending_reanalysis"}
                        )
                    )
                else:
                    new_nodes.append(n)
            if not found:
                raise KeyError(f"Unknown node {target_entity_id!r}.")
            self._bundle = self._bundle.model_copy(
                update={"graph": self._bundle.graph.model_copy(update={"nodes": new_nodes})}
            )
        elif target_entity_kind == "deep_event":
            new_deep = []
            found = False
            for d in self._bundle.deep_event_analyses:
                if d.record_id == target_entity_id:
                    found = True
                    new_deep.append(
                        d.model_copy(
                            update={"review_stale": True, "reanalysis_status": "pending_reanalysis"}
                        )
                    )
                else:
                    new_deep.append(d)
            if not found:
                raise KeyError(f"Unknown deep_event {target_entity_id!r}.")
            self._bundle = self._bundle.model_copy(update={"deep_event_analyses": new_deep})
        elif target_entity_kind == "choice_study":
            new_studies = []
            found = False
            for s in self._bundle.compositional_choice_studies:
                if s.study_id == target_entity_id:
                    found = True
                    new_studies.append(
                        s.model_copy(
                            update={"review_stale": True, "reanalysis_status": "pending_reanalysis"}
                        )
                    )
                else:
                    new_studies.append(s)
            if not found:
                raise KeyError(f"Unknown choice_study {target_entity_id!r}.")
            self._bundle = self._bundle.model_copy(
                update={"compositional_choice_studies": new_studies}
            )
        else:
            raise ValueError(f"Unsupported target_entity_kind {target_entity_kind!r}.")

    def resolve_stale_entity(
        self,
        *,
        target_entity_kind: Literal["node", "deep_event", "choice_study"],
        target_entity_id: str,
        invalidation_id: str,
        resolution_method: Literal[
            "coordinate_revalidation",
            "deterministic_reexecution",
            "curator_reassessment",
            "independent_human_review",
        ],
        reviewer_id: str,
        outcome_summary: str,
        reviewer_type: ReviewerType | None = None,
        score: CanonicalScore | None = None,
        reexecution_function_ref: str | None = None,
        review_evidence_ref: str | None = None,
        interpretation_unchanged_rationale: str | None = None,
        updated_entity: AnalyticalNode | EventDeepAnalysisRecord | CompositionalChoiceStudy | None = None,
    ) -> StaleReviewResolutionRecord:
        """Explicitly resolve review_stale on ONE entity bound to latest invalidation, real execution, and pre/post digests (FIX-05, R-01)."""
        inv_map = {inv.invalidation_id: inv for inv in self._bundle.invalidation_history}
        if invalidation_id not in inv_map:
            raise ValueError(f"Unknown invalidation_id {invalidation_id!r}.")

        latest_inv = self._latest_invalidation_for_target(target_entity_kind, target_entity_id)
        if latest_inv is None:
            raise ValueError(
                f"Target {target_entity_kind} {target_entity_id!r} was not impacted by any recorded invalidation."
            )
        if latest_inv.invalidation_id != invalidation_id:
            raise ValueError(
                f"Stale invalidation_id mismatch for {target_entity_kind} {target_entity_id!r}: "
                f"supplied {invalidation_id!r}, but latest invalidation impacting target is {latest_inv.invalidation_id!r}."
            )

        inferred_reviewer_type: ReviewerType = reviewer_type or (
            "automated_verifier"
            if resolution_method in ("coordinate_revalidation", "deterministic_reexecution")
            else (
                "project_curator"
                if resolution_method == "curator_reassessment"
                else "independent_human_reviewer"
            )
        )

        node_map = {n.node_id: n for n in self._bundle.graph.nodes}
        incoming_edge_sources = {
            e.source_node_id
            for e in self._bundle.graph.edges
            if e.target_node_id == target_entity_id
        }

        reexec_fn_ref_out: str | None = None
        reexec_eng_ver_out: str | None = None
        reexec_in_dig_out: str | None = None
        reexec_score_dig_out: str | None = None
        reexec_cfg_dig_out: str | None = None
        reexec_out_dig_out: str | None = None
        reexec_out_payload_out: dict[str, Any] | None = None
        coord_spans_verified_out: int | None = None

        if target_entity_kind == "node":
            if target_entity_id not in node_map:
                raise KeyError(f"Unknown node {target_entity_id!r}.")
            target_n = node_map[target_entity_id]
            target_resp = target_n.responsibility_kind
            pre_digest = target_n.compute_content_digest()
            up_digests = self._compute_upstream_digests_for_node_ids(
                sorted(
                    set(target_n.depends_on_node_ids)
                    | set(target_n.parent_node_ids)
                    | incoming_edge_sources
                )
            )
            if not up_digests:
                up_digests = {target_n.node_id: target_n.content_digest_sha256}

            final_n = target_n
            if resolution_method == "coordinate_revalidation":
                if score is None:
                    raise ValueError(
                        "coordinate_revalidation requires an actual CanonicalScore instance to verify coordinates."
                    )
                if target_resp != "coordinate_fact":
                    raise ValueError(
                        f"coordinate_revalidation cannot clear node {target_entity_id!r} with "
                        f"responsibility_kind={target_resp!r} (only 'coordinate_fact' permitted)."
                    )
                coord_spans_verified_out = verify_coordinate_spans_against_score(
                    target_n.coordinate_spans, score
                )
                reexec_score_dig_out = compute_payload_digest(score.model_dump(mode="json"))
            elif resolution_method == "deterministic_reexecution":
                if score is None:
                    raise ValueError(
                        "deterministic_reexecution requires an actual CanonicalScore instance."
                    )
                if not reexecution_function_ref or reexecution_function_ref not in REGISTERED_REEXECUTION_FUNCTIONS:
                    raise ValueError(
                        f"Refusing deterministic_reexecution: {reexecution_function_ref!r} is not a "
                        f"registered analysis function (registered={sorted(REGISTERED_REEXECUTION_FUNCTIONS)})."
                    )
                spec = REGISTERED_REEXECUTION_FUNCTIONS[reexecution_function_ref]
                if spec.allowed_responsibility_kind != target_resp:
                    raise ValueError(
                        f"Registered function {reexecution_function_ref!r} applies to "
                        f"{spec.allowed_responsibility_kind!r}, not target {target_resp!r}."
                    )
                reexec_score_dig_out = compute_payload_digest(score.model_dump(mode="json"))
                reexec_cfg_dig_out = compute_payload_digest(self._bundle.analysis_config)
                reexec_in_dig_out = compute_payload_digest(
                    {
                        "target_entity_id": target_entity_id,
                        "target_pre_review_digest": pre_digest,
                        "upstream_digests": up_digests,
                        "score_digest": reexec_score_dig_out,
                        "config_digest": reexec_cfg_dig_out,
                    }
                )
                final_n, output_payload = spec.handler(target_n, score, self._bundle.analysis_config)
                reexec_fn_ref_out = spec.function_ref
                reexec_eng_ver_out = spec.engine_version
                reexec_out_payload_out = output_payload
                reexec_out_dig_out = compute_payload_digest(output_payload)
            elif updated_entity is not None:
                if not isinstance(updated_entity, AnalyticalNode) or updated_entity.node_id != target_entity_id:
                    raise ValueError("updated_entity must be an AnalyticalNode matching target_entity_id.")
                final_n = updated_entity.with_computed_digest()

            post_digest = final_n.compute_content_digest()
            final_n = final_n.model_copy(
                update={
                    "content_digest_sha256": post_digest,
                    "review_stale": False,
                    "reanalysis_status": "current",
                    "last_reviewed_upstream_digests": up_digests,
                }
            )
            new_nodes = [
                final_n if n.node_id == target_entity_id else n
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
            target_resp = target_d.responsibility_kind
            if resolution_method in ("coordinate_revalidation", "deterministic_reexecution"):
                raise ValueError(
                    f"Cannot resolve interpretation deep_event {target_entity_id!r} via {resolution_method!r}."
                )
            pre_digest = target_d.compute_content_digest()
            up_digests = self._compute_upstream_digests_for_node_ids(
                list(target_d.depends_on_node_ids)
            )
            final_d = target_d
            if updated_entity is not None:
                if not isinstance(updated_entity, EventDeepAnalysisRecord) or updated_entity.record_id != target_entity_id:
                    raise ValueError("updated_entity must be an EventDeepAnalysisRecord matching target_entity_id.")
                final_d = updated_entity
            post_digest = final_d.compute_content_digest()
            final_d = final_d.model_copy(
                update={
                    "review_stale": False,
                    "reanalysis_status": "current",
                    "last_reviewed_upstream_digests": up_digests,
                }
            )
            new_nodes = self._bundle.graph.nodes
            new_deep = [
                final_d if d.record_id == target_entity_id else d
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
            target_resp = target_s.responsibility_kind
            if resolution_method in ("coordinate_revalidation", "deterministic_reexecution"):
                raise ValueError(
                    f"Cannot resolve creative_choice study {target_entity_id!r} via {resolution_method!r}."
                )
            pre_digest = target_s.compute_content_digest()
            up_digests = self._compute_upstream_digests_for_node_ids(
                list(target_s.depends_on_node_ids)
            )
            final_s = target_s
            if updated_entity is not None:
                if not isinstance(updated_entity, CompositionalChoiceStudy) or updated_entity.study_id != target_entity_id:
                    raise ValueError("updated_entity must be a CompositionalChoiceStudy matching target_entity_id.")
                final_s = updated_entity
            post_digest = final_s.compute_content_digest()
            final_s = final_s.model_copy(
                update={
                    "review_stale": False,
                    "reanalysis_status": "current",
                    "last_reviewed_upstream_digests": up_digests,
                }
            )
            new_nodes = self._bundle.graph.nodes
            new_deep = self._bundle.deep_event_analyses
            new_studies = [
                final_s if s.study_id == target_entity_id else s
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
            target_responsibility_kind=target_resp,
            target_pre_review_digest_sha256=pre_digest,
            target_post_review_digest_sha256=post_digest,
            reviewed_upstream_digests=up_digests,
            resolution_method=resolution_method,
            reviewer_type=inferred_reviewer_type,
            reviewer_id=reviewer_id,
            reexecution_function_ref=reexec_fn_ref_out,
            reexecution_engine_version=reexec_eng_ver_out,
            reexecution_input_digest_sha256=reexec_in_dig_out,
            reexecution_score_digest_sha256=reexec_score_dig_out,
            reexecution_config_digest_sha256=reexec_cfg_dig_out,
            reexecution_output_digest_sha256=reexec_out_dig_out,
            reexecution_output_payload=reexec_out_payload_out,
            coordinate_revalidation_verified_spans=coord_spans_verified_out,
            review_evidence_ref=review_evidence_ref,
            interpretation_unchanged_rationale=interpretation_unchanged_rationale,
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
