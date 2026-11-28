"""Generic, score-content-driven MB-035A/B multi-pass analyzer, bijective integrity auditor, and multi-part/movement annotated MusicXML exporter."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from medtner import __version__
from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.models import (
    AnalyticalNode,
    AnalyticalWorkUnit,
    CompositionalChoiceStudy,
    CompetingInterpretationSet,
    CreativeExplorationHypothesis,
    DomainCapabilityRecord,
    EditionCorrespondenceEdge,
    EventDeepAnalysisRecord,
    IntegratedParameterState,
    InterpretiveReading,
    LayerRelationEdge,
    MeasureVoiceSurveyRecord,
    MultiLayerAnalysisGraph,
    OpenQuestionRecord,
    PassExecutionRecord,
    ReferenceAnalysisAnnotation,
    RetrospectiveRevisionEntry,
    ScoreCoordinateSpan,
    WorkAnalysisBundle,
    WorkCompletionMatrix,
    compute_payload_digest,
)
from medtner.analysis.motif_discovery import DiscoveryExecutionMode, discover_and_trace_motifs
from medtner.motif.models import MotifBenchmarkSet, MotifSeedSpec
from medtner.score.inventory import validate_musicxml_4_0_xsd
from medtner.score.models import CanonicalScore, Measure, Movement, RationalTime
from medtner.score.musicxml_io import (
    export_canonical_to_musicxml,
    parse_musicxml_to_canonical,
)
from medtner.score.roundtrip import compare_canonical_scores

ReferenceMode = Literal["exclude", "compare_only", "attach_tagged_reference"]


def build_mb035b_capability_manifest() -> list[DomainCapabilityRecord]:
    """Explicitly separate implemented deterministic analyzers, observable score proxies, and unimplemented engines."""
    return [
        DomainCapabilityRecord(
            domain="symbolic_events_voices_and_spans",
            status="implemented_deterministic",
            implemented_features=[
                "Bijective multi-movement measure, part, staff, voice, event_id, and note_id survey",
                "4-way pitch & Ottava invariants, slurs, hairpins, pedals, beams, stems, and witness locators",
            ],
            unsupported_or_deferred_features=[
                "Folded/unfolded repeat dual-view timeline (MB-030)"
            ],
            target_ticket="MB-002.1",
        ),
        DomainCapabilityRecord(
            domain="motif_discovery_and_lineage",
            status="implemented_deterministic",
            implemented_features=[
                "Unconditioned seedless recurring melodic and accompaniment-motor discovery",
                "Separated full occurrences, sub-cell fragments, and temporal co-occurrences",
                "Composite (movement, part, staff, voice) transfer & reciprocal role-exchange detection",
                "Symmetric IID and 1st-order diatonic-step Markov null-model evaluation with max-kgram post-selection adjustment",
            ],
            unsupported_or_deferred_features=[
                "Multi-voice contrapuntal inner-voice path decomposition beyond outer/lowest chord atoms (MB-050)",
                "Multi-work held-out motif generalization benchmark (MB-030/MB-100)",
            ],
            target_ticket="MB-035B",
        ),
        DomainCapabilityRecord(
            domain="texture_density_and_role_exchange",
            status="implemented_deterministic",
            implemented_features=[
                "Content-driven per-measure/per-voice surface density, register span, and textural role observation",
                "Temporal reciprocal melody-vs-motor stream role exchange detection",
            ],
            unsupported_or_deferred_features=[
                "Physical hand-allocation solver without explicit score fingering (MB-050)",
                "Four-plane voicing and chamber/orchestral acoustic masking model (MB-055/MB-160)",
            ],
            target_ticket="MB-055",
        ),
        DomainCapabilityRecord(
            domain="harmony_and_tonality",
            status="observable_proxy_only",
            implemented_features=[
                "Key signature tracking and verbatim external corpus harmony label indexing (strictly marked external)"
            ],
            unsupported_or_deferred_features=[
                "Independent triad/7th/9th prototype vs accidental formation parser (MB-040)",
                "Automated departure-return vs passing color modulation classifier (MB-040)",
            ],
            target_ticket="MB-040",
        ),
        DomainCapabilityRecord(
            domain="melody_counterpoint_and_rhythm_engines",
            status="unimplemented_deferred",
            implemented_features=[
                "Interval, contour, IOI, and duration-ratio extraction on motif windows"
            ],
            unsupported_or_deferred_features=[
                "Strict invertible counterpoint & dissonance-treatment validator (MB-050)",
                "Piano hand-span/fractional-pedal & violin bow/double-stop feasibility solver (MB-050)",
                "MetricGrid cross-rhythm, hemiola, and perceived-meter quantifier (MB-060)",
            ],
            target_ticket="MB-050 / MB-060",
        ),
        DomainCapabilityRecord(
            domain="form_phrase_and_expression_engines",
            status="observable_proxy_only",
            implemented_features=[
                "Observable tempo/key/meter boundary landmarks, slurs, rests, dynamics, hairpins, pedals, and ottavas",
                "Counter-coupled high-register quiet (pp/ppp) parameter-state detection",
            ],
            unsupported_or_deferred_features=[
                "Autonomous FormGraph & counterfactual removal_cost solver (MB-070)",
                "Continuous PhraseGraph, ExpressionCurve, fil rouge, and DramaturgyCurve engine (MB-080)",
                "Autonomous 10-question musicological prose & counterfactual score generator (MB-070/MB-100)",
            ],
            target_ticket="MB-070 / MB-080",
        ),
        DomainCapabilityRecord(
            domain="recording_alignment_and_multimodal_comprehension",
            status="unimplemented_deferred",
            implemented_features=[
                "External renderer timing-drift registry tracking"
            ],
            unsupported_or_deferred_features=[
                "Historical recording DTW alignment (MB-090)",
                "Verified multimodal score-image and rendered-audio comprehension (MB-090)",
            ],
            target_ticket="MB-090",
        ),
    ]


def build_coordinate_span(
    score: CanonicalScore,
    mov: Movement,
    mc_start: int,
    mc_end: int,
    *,
    part_id: str | None = None,
    staff_number: int | None = None,
    voice_id: str | None = None,
    event_ids: list[str] | None = None,
    note_ids: list[str] | None = None,
    discontiguous: bool = False,
) -> ScoreCoordinateSpan:
    """Construct an exact, source-anchored ScoreCoordinateSpan over a loaded CanonicalScore."""
    m_by_mc = {m.measure_mc: m for m in mov.measures}
    m0 = m_by_mc[mc_start]
    m1 = m_by_mc[mc_end]

    cum = Fraction(0, 1)
    start_qn = Fraction(0, 1)
    end_qn = Fraction(0, 1)
    ev_measure_lookup: dict[str, int] = {}
    for m in mov.measures:
        if m.measure_mc == mc_start:
            start_qn = cum
        cum += m.actual_duration_qn.as_fraction()
        if m.measure_mc == mc_end:
            end_qn = cum
        for pm in m.part_measures:
            for st in pm.staves:
                for vc in st.voices:
                    for ev in vc.events:
                        ev_measure_lookup[ev.event_id] = m.measure_mc

    collected_eids: list[str] = []
    if event_ids is not None:
        collected_eids = list(event_ids)
    else:
        for m in mov.measures:
            if mc_start <= m.measure_mc <= mc_end:
                for pm in m.part_measures:
                    if part_id is not None and pm.part_id != part_id:
                        continue
                    for st in pm.staves:
                        if staff_number is not None and st.staff_number != staff_number:
                            continue
                        for vc in st.voices:
                            if voice_id is not None and vc.voice_id != voice_id:
                                continue
                            for ev in vc.events:
                                collected_eids.append(ev.event_id)

    disc_mcs = (
        sorted({ev_measure_lookup[eid] for eid in collected_eids if eid in ev_measure_lookup})
        if discontiguous
        else []
    )

    return ScoreCoordinateSpan(
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        movement_id=mov.movement_id,
        part_id=part_id,
        staff_number=staff_number,
        voice_id=voice_id,
        measure_mc_start=mc_start,
        measure_mc_end=mc_end,
        measure_printed_start=m0.measure_printed,
        measure_printed_end=m1.measure_printed,
        onset_start_in_movement_qn=RationalTime(start_qn),
        end_in_movement_qn=RationalTime(end_qn),
        event_ids=collected_eids,
        note_ids=list(note_ids or []),
        is_discontiguous_event_set=discontiguous,
        discontiguous_measure_mcs=disc_mcs,
        source_file_sha256=score.source_file_sha256,
    )


def _classify_voice_measure_role_generic(
    *,
    staff_number: int,
    voice_id: str,
    pitched_durs: list[Fraction],
    chord_event_count: int,
    pitched_count: int,
    rest_count: int,
    has_ottava: bool,
    thematic_eids_in_voice: int,
    motor_eids_in_voice: int,
    motor_home_staff: int | None,
    detached_tail_eids_in_voice: int,
) -> str:
    """100% generic, work-ID-independent textural role classifier based solely on musical event properties (FIX-03)."""
    if pitched_count == 0 and rest_count > 0:
        return "anacrusis_or_breath_silence"
    if detached_tail_eids_in_voice >= 3:
        return "detached_subcell_bridge"
    is_fast_isochronous_bar = (
        pitched_count >= 6
        and len(set(pitched_durs)) == 1
        and pitched_durs[0] <= Fraction(1, 2)
    )
    if motor_eids_in_voice >= 6 or (is_fast_isochronous_bar and not has_ottava):
        if motor_home_staff is not None and staff_number != motor_home_staff:
            return "transferred_accompaniment_in_upper_staff"
        if staff_number == 1 and motor_home_staff is None and pitched_durs and pitched_durs[0] <= Fraction(1, 3):
            return "ottava_figural_or_scale_passage" if has_ottava else "rolling_accompaniment_motor"
        return "rolling_accompaniment_motor"
    if thematic_eids_in_voice >= 3:
        if staff_number >= 2:
            return "melodic_motif_in_lower_staff"
        if voice_id != "1":
            return "inner_voice_thematic_transfer"
        return "recurring_thematic_melody_candidate"
    if has_ottava and pitched_count >= 6:
        return "ottava_figural_or_scale_passage"
    if staff_number >= 2 and pitched_durs and all(d >= Fraction(1, 1) for d in pitched_durs):
        return "sustained_or_pedal_bass_support"
    if chord_event_count >= 1 and chord_event_count == pitched_count and rest_count >= 1:
        return "chordal_or_syncopated_accompaniment"
    if staff_number == 1 and voice_id == "1":
        return "recurring_thematic_melody_candidate"
    return "polyphonic_or_harmonic_support"


def survey_all_measures_and_voices(
    score: CanonicalScore,
    *,
    thematic_event_ids: set[str],
    motor_event_ids: set[str] | None = None,
    motor_home_staff: int | None = None,
    detached_bridge_event_ids: set[str] | None = None,
) -> list[MeasureVoiceSurveyRecord]:
    """Pass 2: Bijectively survey 100% of measures, voices, event_ids, and note_ids with zero work_id hardcoding."""
    mot_eids = motor_event_ids or set()
    det_eids = detached_bridge_event_ids or set()
    records: list[MeasureVoiceSurveyRecord] = []

    for mov in score.movements:
        for m in mov.measures:
            ts_str = f"{m.time_signature.beats}/{m.time_signature.beat_type}"
            dur_str = m.actual_duration_qn.to_compact_str()
            m_marks: list[str] = list(m.system_texts)
            if m.tempo_text:
                m_marks.append(f"tempo:{m.tempo_text}")

            ext_harms: list[str] = []
            for pm in m.part_measures:
                for st in pm.staves:
                    for ta in st.timed_annotations:
                        if ta.kind == "external_harmony":
                            ext_harms.append(ta.value)
                    for vc in st.voices:
                        for ev in vc.events:
                            for eh in ev.external_harmony_labels:
                                ext_harms.append(eh.raw_label)

            for pm in m.part_measures:
                for st in pm.staves:
                    st_dyns = [
                        f"{ta.kind}:{ta.value}"
                        for ta in st.timed_annotations
                        if ta.kind in ("dynamic", "staff_text")
                    ]
                    for vc in st.voices:
                        if not vc.events:
                            continue
                        pitched_evs = [ev for ev in vc.events if ev.kind in ("note", "chord")]
                        chord_evs = [ev for ev in vc.events if ev.kind == "chord"]
                        grace_evs = [ev for ev in vc.events if ev.kind == "grace"]
                        rest_evs = [ev for ev in vc.events if ev.kind == "rest"]
                        noteheads = [
                            na for ev in vc.events if ev.kind != "rest" for na in ev.notes
                        ]
                        note_ids = [na.note_id for na in noteheads if na.note_id]
                        midis = [na.sounding_pitch.midi_number for na in noteheads]
                        pitched_durs = [ev.duration_qn.as_fraction() for ev in pitched_evs]
                        has_otv = any(na.ottava_shift_octaves != 0 for na in noteheads)
                        ev_ids = [ev.event_id for ev in vc.events]
                        them_cnt = sum(1 for eid in ev_ids if eid in thematic_event_ids)
                        mot_cnt = sum(1 for eid in ev_ids if eid in mot_eids)
                        det_cnt = sum(1 for eid in ev_ids if eid in det_eids)

                        marks = list(m_marks) + list(st_dyns)
                        for ev in vc.events:
                            if ev.dynamic_context:
                                marks.append(f"dyn:{ev.dynamic_context}")
                            for stx in ev.staff_text:
                                marks.append(f"text:{stx}")

                        role = _classify_voice_measure_role_generic(
                            staff_number=st.staff_number,
                            voice_id=vc.voice_id,
                            pitched_durs=pitched_durs,
                            chord_event_count=len(chord_evs),
                            pitched_count=len(pitched_evs),
                            rest_count=len(rest_evs),
                            has_ottava=has_otv,
                            thematic_eids_in_voice=them_cnt,
                            motor_eids_in_voice=mot_cnt,
                            motor_home_staff=motor_home_staff,
                            detached_tail_eids_in_voice=det_cnt,
                        )
                        records.append(
                            MeasureVoiceSurveyRecord(
                                movement_id=mov.movement_id,
                                measure_mc=m.measure_mc,
                                measure_printed=m.measure_printed,
                                time_signature=ts_str,
                                actual_duration_qn=dur_str,
                                part_id=pm.part_id,
                                staff_number=st.staff_number,
                                voice_id=vc.voice_id,
                                pitched_event_count=len(pitched_evs),
                                grace_event_count=len(grace_evs),
                                rest_event_count=len(rest_evs),
                                notehead_count=len(noteheads),
                                observable_role=role,  # type: ignore[arg-type]
                                register_min_midi=min(midis) if midis else None,
                                register_max_midi=max(midis) if midis else None,
                                dynamic_and_text_markings=list(dict.fromkeys(marks)),
                                external_dcml_harmony_labels=list(dict.fromkeys(ext_harms)),
                                event_ids=ev_ids,
                                note_ids=note_ids,
                            )
                        )
    return records


def _extract_measure_dynamics_and_texts(m: Measure) -> tuple[list[str], list[str]]:
    dyns: list[str] = []
    texts: list[str] = list(m.system_texts)
    if m.tempo_text:
        texts.append(m.tempo_text)
    for pm in m.part_measures:
        for st in pm.staves:
            for ta in st.timed_annotations:
                if ta.kind == "dynamic":
                    dyns.append(ta.value)
                elif ta.kind == "staff_text":
                    texts.append(ta.value)
            for vc in st.voices:
                for ev in vc.events:
                    if ev.dynamic_context:
                        dyns.append(ev.dynamic_context)
                    texts.extend(ev.staff_text)
    return list(dict.fromkeys(dyns)), list(dict.fromkeys(texts))


def _segment_observable_sections(mov: Movement) -> list[tuple[int, int, str]]:
    """Segment movement into observable tempo/meter/key landmark spans without claiming full MB-070 FormGraph."""
    if not mov.measures:
        return []
    boundaries: list[tuple[int, str]] = [(mov.measures[0].measure_mc, "Opening span")]
    prev_ts = (
        mov.measures[0].time_signature.beats,
        mov.measures[0].time_signature.beat_type,
    )
    prev_kf = mov.measures[0].key_fifths

    tempo_keywords = ("tempo", "giocoso", "allegro", "andante", "meno", "piu", "mosso", "lento", "adagio")
    for m in mov.measures[1:]:
        _, txts = _extract_measure_dynamics_and_texts(m)
        ts = (m.time_signature.beats, m.time_signature.beat_type)
        kf = m.key_fifths
        tempo_hit = next(
            (t for t in txts if any(kw in t.lower() for kw in tempo_keywords)),
            None,
        )
        if tempo_hit and m.measure_mc - boundaries[-1][0] >= 3:
            boundaries.append((m.measure_mc, f"Tempo/character landmark ({tempo_hit})"))
        elif (ts != prev_ts or kf != prev_kf) and m.measure_mc - boundaries[-1][0] >= 2:
            boundaries.append((m.measure_mc, f"Meter/key change ({ts[0]}/{ts[1]}, fifths={kf})"))
        prev_ts = ts
        prev_kf = kf

    spans: list[tuple[int, int, str]] = []
    for idx, (s_mc, lbl) in enumerate(boundaries):
        e_mc = (
            boundaries[idx + 1][0] - 1
            if idx + 1 < len(boundaries)
            else mov.measures[-1].measure_mc
        )
        if e_mc >= s_mc:
            spans.append((s_mc, e_mc, lbl))
    return spans


def load_reference_analysis_annotation(path: Path) -> ReferenceAnalysisAnnotation:
    """Load an externalized project_curated_reference annotation JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ReferenceAnalysisAnnotation.model_validate(raw)


def compare_bundle_against_reference_annotation(
    bundle: WorkAnalysisBundle,
    reference: ReferenceAnalysisAnnotation,
) -> dict[str, Any]:
    """Compare purely automated bundle discoveries against externalized reference landmarks without leaking prose."""
    if (
        reference.work_id != bundle.work_unit.parent_work_id
        or reference.edition_id != bundle.work_unit.primary_edition_id
    ):
        raise ValueError(
            f"Reference annotation ({reference.work_id}, {reference.edition_id}) mismatches "
            f"bundle ({bundle.work_unit.parent_work_id}, {bundle.work_unit.primary_edition_id})."
        )

    expected = reference.expected_automated_landmarks
    motor_fams = [
        m for m in bundle.discovered_motifs if m.pattern_class == "structural_accompaniment_motor"
    ]
    melodic_fams = [
        m for m in bundle.discovered_motifs if m.pattern_class == "thematic_melodic_kernel"
    ]

    frag_bars = sorted(
        {
            sp.measure_mc_start
            for m in motor_fams
            for sp in m.fragment_occurrences
        }
    )
    role_swap_bars = sorted(
        {
            c["measure_mc_range"][0]
            for c in bundle.co_occurrences
            if c.get("relation_kind") == "reciprocal_role_exchange_co_occurrence"
        }
    )
    inward_apex_bars = sorted(
        {
            sp.measure_mc_start
            for n in bundle.graph.nodes
            if n.parameter_state is not None
            and n.parameter_state.interaction_mode == "counter_coupled_inward_poetic_apex"
            for sp in n.coordinate_spans
        }
    )

    exp_frag_bars = expected.get("detached_tail_measures_mc", [])
    exp_swap_bars = expected.get("reciprocal_role_exchange_measures_mc", [])
    exp_apex_bars = expected.get("inward_high_quiet_apex_measures_mc", [])

    return {
        "reference_id": reference.reference_id,
        "reference_provenance": reference.provenance_source,
        "automated_melodic_families_count": len(melodic_fams),
        "automated_motor_families_count": len(motor_fams),
        "detached_tail_measures_detected": frag_bars,
        "detached_tail_expected_recovered": all(b in frag_bars for b in exp_frag_bars),
        "reciprocal_role_exchange_measures_detected": role_swap_bars,
        "reciprocal_role_exchange_expected_recovered": all(
            b in role_swap_bars for b in exp_swap_bars
        ),
        "inward_high_quiet_apex_measures_detected": inward_apex_bars,
        "inward_high_quiet_apex_expected_recovered": all(
            b in inward_apex_bars for b in exp_apex_bars
        ),
    }


def run_mb035b_bounded_holistic_analysis(
    score: CanonicalScore,
    *,
    benchmark: MotifBenchmarkSet | None = None,
    motif_mode: DiscoveryExecutionMode = "reconciliation",
    reference_annotation: ReferenceAnalysisAnnotation | None = None,
    reference_mode: ReferenceMode = "exclude",
    canonical_score_sha256: str | None = None,
    canonical_semantic_digest: str | None = None,
    null_trials: int = 160,
    rng_seed: int = 2601,
) -> WorkAnalysisBundle:
    """Execute generic, content-driven MB-035A/B analysis over any CanonicalScore without hardcoded work prose (FIX-03)."""
    curated_seeds: list[MotifSeedSpec] = (
        list(benchmark.seeds)
        if (benchmark is not None and motif_mode != "seedless_only")
        else []
    )
    motif_pack = discover_and_trace_motifs(
        score,
        curated_seeds=curated_seeds,
        mode=motif_mode,
        null_trials=null_trials,
        rng_seed=rng_seed,
    )
    discovered_motifs = motif_pack["discovered_motifs"]
    subcell_detachments = motif_pack["subcell_detachments"]
    co_occurrences = motif_pack["co_occurrences"]
    role_exchanges = motif_pack["role_exchanges"]
    search_ledger = motif_pack["search_ledger"]

    thematic_eids = {
        eid
        for m in discovered_motifs
        if m.pattern_class == "thematic_melodic_kernel"
        for sp in (m.full_occurrences or m.anchor_spans)
        for eid in sp.event_ids
    }
    motor_fams = [
        m for m in discovered_motifs if m.pattern_class == "structural_accompaniment_motor"
    ]
    motor_eids = {
        eid
        for m in motor_fams
        for sp in (m.full_occurrences or m.anchor_spans)
        for eid in sp.event_ids
    }
    motor_home_staff = (
        motor_fams[0].earliest_occurrence_span.staff_number
        if motor_fams and motor_fams[0].earliest_occurrence_span is not None
        else None
    )
    detached_eids = {eid for det in subcell_detachments for eid in det["span"].event_ids}

    survey_records = survey_all_measures_and_voices(
        score,
        thematic_event_ids=thematic_eids,
        motor_event_ids=motor_eids,
        motor_home_staff=motor_home_staff,
        detached_bridge_event_ids=detached_eids,
    )

    mov_by_id = {mv.movement_id: mv for mv in score.movements}
    nodes: list[AnalyticalNode] = []
    edges: list[LayerRelationEdge] = []
    correspondences: list[EditionCorrespondenceEdge] = []
    deep_events: list[EventDeepAnalysisRecord] = []
    choice_studies: list[CompositionalChoiceStudy] = []
    creative_hyps: list[CreativeExplorationHypothesis] = []
    competing_sets: list[CompetingInterpretationSet] = []
    open_questions: list[OpenQuestionRecord] = []

    # Pass 1 — Layer 9: Whole-work node spanning all movements
    whole_work_spans = [
        build_coordinate_span(score, mov, 1, len(mov.measures)) for mov in score.movements
    ]
    work_node_id = f"an.{score.work_id}.L9.work"
    nodes.append(
        AnalyticalNode(
            node_id=work_node_id,
            layer=9,
            domain="symbolic_events_voices_and_spans",
            label=f"Whole-Work Bounded Architecture ({score.work_id})",
            provenance_source="automated_deterministic",
            analysis_status="observed",
            capability_basis="implemented_deterministic",
            coordinate_spans=whole_work_spans,
            observed_facts={
                "movements_count": len(score.movements),
                "total_measures_mc": sum(len(mv.measures) for mv in score.movements),
                "total_noteheads": sum(r.notehead_count for r in survey_records),
                "total_rests": sum(r.rest_event_count for r in survey_records),
            },
            interpretive_readings=[
                InterpretiveReading(
                    reading_id=f"rd.{score.work_id}.L9.1",
                    provenance_source="automated_deterministic",
                    epistemic_tier="observed_fact",
                    analytical_framework="observable_symbolic_inventory",
                    certainty="established",
                    summary=(
                        f"Bijective symbolic survey across {len(score.movements)} movement(s) and "
                        f"{sum(len(mv.measures) for mv in score.movements)} measures."
                    ),
                )
            ],
        )
    )

    # Pass 1 — Layer 8 & Layer 7: Movement nodes and observable tempo/meter/key landmark spans
    sec_nodes_by_mov: dict[str, list[tuple[int, int, str]]] = {}
    for mov in score.movements:
        mov_span = build_coordinate_span(score, mov, 1, len(mov.measures))
        mov_node_id = f"an.{score.work_id}.L8.{mov.movement_id}"
        nodes.append(
            AnalyticalNode(
                node_id=mov_node_id,
                layer=8,
                domain="symbolic_events_voices_and_spans",
                label=f"Movement {mov.movement_number}: {mov.title}",
                provenance_source="automated_deterministic",
                analysis_status="observed",
                capability_basis="implemented_deterministic",
                coordinate_spans=[mov_span],
                parent_node_ids=[work_node_id],
                observed_facts={
                    "measures_count": len(mov.measures),
                    "ottava_spans": len(mov.ottava_spans),
                    "slur_spans": len(mov.slur_spans),
                    "hairpin_spans": len(mov.hairpin_spans),
                    "pedal_spans": len(mov.pedal_spans),
                },
            )
        )
        edges.append(
            LayerRelationEdge(
                edge_id=f"ed.{mov_node_id}.to.work",
                source_node_id=mov_node_id,
                target_node_id=work_node_id,
                direction="bottom_up_aggregation",
                relation_type="movement_constitutes_work",
                derivation_status="unassessed",
                compositional_importance="minor_or_none",
                coordinate_evidence=[mov_span],
                rationale="Movement-level container aggregating into whole-work architecture.",
            )
        )

        sec_ranges = _segment_observable_sections(mov)
        sec_nodes_meta: list[tuple[int, int, str]] = []
        for s_idx, (s_mc, e_mc, s_lbl) in enumerate(sec_ranges, start=1):
            sec_id = f"an.{score.work_id}.L7.{mov.movement_id}.span{s_idx:02d}"
            sp_sec = build_coordinate_span(score, mov, s_mc, e_mc)
            nodes.append(
                AnalyticalNode(
                    node_id=sec_id,
                    layer=7,
                    domain="form_phrase_and_expression_engines",
                    label=f"Observable Landmark Span {s_idx}: {s_lbl} (mc={s_mc}..{e_mc})",
                    provenance_source="automated_deterministic",
                    analysis_status="observed",
                    capability_basis="observable_proxy_only",
                    coordinate_spans=[sp_sec],
                    parent_node_ids=[mov_node_id],
                    observed_facts={"mc_range": [s_mc, e_mc], "landmark_basis": s_lbl},
                )
            )
            sec_nodes_meta.append((s_mc, e_mc, sec_id))
        sec_nodes_by_mov[mov.movement_id] = sec_nodes_meta

    def _find_enclosing_section_ids(mov_id: str, mc_start: int, mc_end: int) -> list[str]:
        hits = [
            sec_id
            for s_mc, e_mc, sec_id in sec_nodes_by_mov.get(mov_id, [])
            if not (e_mc < mc_start or s_mc > mc_end)
        ]
        return hits or [f"an.{score.work_id}.L8.{mov_id}"]

    # Pass 2/3 — Layer 6 & Layer 3: Discovered motif and accompaniment-motor families
    motor_establisher_node_id: str | None = None
    for m_sum in discovered_motifs:
        fam_node_id = f"an.{score.work_id}.L6.fam.{m_sum.family_id}"
        all_fam_spans = m_sum.full_occurrences or m_sum.anchor_spans
        first_mov_id = all_fam_spans[0].movement_id
        parent_mov_node = f"an.{score.work_id}.L8.{first_mov_id}"
        nodes.append(
            AnalyticalNode(
                node_id=fam_node_id,
                layer=6,
                domain="motif_discovery_and_lineage",
                label=f"Family {m_sum.family_id} ({m_sum.pattern_class})",
                provenance_source="automated_deterministic",
                analysis_status=(
                    "hypothesis"
                    if m_sum.pattern_class == "thematic_melodic_kernel"
                    else "structural_support_non_thematic"
                ),
                capability_basis="implemented_deterministic",
                coordinate_spans=all_fam_spans,
                parent_node_ids=[parent_mov_node],
                observed_facts={
                    "discovery_mode": m_sum.discovery_mode,
                    "occurrence_count": m_sum.occurrence_count,
                    "fragment_occurrence_count": m_sum.fragment_occurrence_count,
                    "exact_transposition_count": m_sum.exact_transposition_count,
                    "exact_pitch_and_rhythm_transposition_count": m_sum.exact_pitch_and_rhythm_transposition_count,
                    "context_adaptive_mutation_count": m_sum.context_adaptive_mutation_count,
                    "inner_voice_or_hand_transfer_count": m_sum.inner_voice_or_hand_transfer_count,
                    "true_role_exchange_count": m_sum.true_role_exchange_count,
                    "context_preserving_null_p_value": m_sum.context_preserving_null_p_value,
                    "familywise_adjusted_null_p_value": m_sum.familywise_adjusted_null_p_value,
                },
                interpretive_readings=[
                    InterpretiveReading(
                        reading_id=f"rd.{m_sum.family_id}.func",
                        provenance_source="automated_deterministic",
                        epistemic_tier="musicological_interpretation",
                        analytical_framework="motivic_developing_variation",
                        certainty="plausible",
                        summary=m_sum.functional_summary,
                    )
                ],
            )
        )
        for idx_sp, sp in enumerate(all_fam_spans, start=1):
            occ_node_id = f"an.{score.work_id}.L3.{m_sum.family_id}.occ{idx_sp:02d}"
            parent_ids = [fam_node_id, *_find_enclosing_section_ids(sp.movement_id, sp.measure_mc_start, sp.measure_mc_end)]
            nodes.append(
                AnalyticalNode(
                    node_id=occ_node_id,
                    layer=3,
                    domain="motif_discovery_and_lineage",
                    label=(
                        f"{m_sum.family_id} #{idx_sp} ({sp.movement_id}:{sp.part_id}:mc={sp.measure_mc_start}..{sp.measure_mc_end} "
                        f"S{sp.staff_number}V{sp.voice_id})"
                    ),
                    provenance_source="automated_deterministic",
                    analysis_status=(
                        "hypothesis"
                        if m_sum.pattern_class == "thematic_melodic_kernel"
                        else "structural_support_non_thematic"
                    ),
                    capability_basis="implemented_deterministic",
                    coordinate_spans=[sp],
                    parent_node_ids=list(dict.fromkeys(parent_ids)),
                    depends_on_node_ids=[fam_node_id],
                    observed_facts={
                        "event_count": len(sp.event_ids),
                        "measures_printed": f"{sp.measure_printed_start}..{sp.measure_printed_end}",
                    },
                )
            )
            edges.append(
                LayerRelationEdge(
                    edge_id=f"ed.{occ_node_id}.up.{fam_node_id}",
                    source_node_id=occ_node_id,
                    target_node_id=fam_node_id,
                    direction="bottom_up_aggregation",
                    relation_type="instance_of_motif_or_motor_family",
                    statistical_similarity=m_sum.statistical_distinctiveness_score,
                    context_null_p_value=m_sum.context_preserving_null_p_value,
                    derivation_status=m_sum.derivation_status,
                    compositional_importance=m_sum.compositional_importance,
                    coordinate_evidence=[sp],
                    rationale=f"Occurrence #{idx_sp} anchored to {len(sp.event_ids)} CanonicalScore events.",
                )
            )

        # Generic motor establisher + detached tail sub-cells
        if (
            m_sum.pattern_class == "structural_accompaniment_motor"
            and m_sum.earliest_occurrence_span is not None
        ):
            esp = m_sum.earliest_occurrence_span
            motor_establisher_node_id = f"an.{score.work_id}.L2.motor_establisher.{m_sum.family_id}"
            nodes.append(
                AnalyticalNode(
                    node_id=motor_establisher_node_id,
                    layer=2,
                    domain="texture_density_and_role_exchange",
                    label=(
                        f"Accompaniment Motor Establisher ({esp.movement_id}:{esp.part_id}:"
                        f"mc={esp.measure_mc_start} S{esp.staff_number}V{esp.voice_id})"
                    ),
                    provenance_source="automated_deterministic",
                    analysis_status="structural_support_non_thematic",
                    capability_basis="implemented_deterministic",
                    coordinate_spans=[esp],
                    parent_node_ids=_find_enclosing_section_ids(
                        esp.movement_id, esp.measure_mc_start, esp.measure_mc_end
                    ),
                    observed_facts={
                        "representative_pitches": m_sum.representative_pitches,
                        "full_occurrence_count": m_sum.occurrence_count,
                        "fragment_occurrence_count": m_sum.fragment_occurrence_count,
                    },
                )
            )

    # Generic discontiguous chordal accompaniment detection (e.g., syncopated dyads/chords separated by rests)
    for mov in score.movements:
        chord_bars = [
            r
            for r in survey_records
            if r.movement_id == mov.movement_id
            and r.observable_role == "chordal_or_syncopated_accompaniment"
        ]
        if len(chord_bars) >= 2:
            first_cb = chord_bars[0]
            contiguous_group = [
                r
                for r in chord_bars
                if r.part_id == first_cb.part_id
                and r.staff_number == first_cb.staff_number
                and r.voice_id == first_cb.voice_id
                and r.measure_mc <= first_cb.measure_mc + 4
            ]
            if len(contiguous_group) >= 2:
                m_by_mc = {m.measure_mc: m for m in mov.measures}
                chord_only_eids: list[str] = []
                for cb in contiguous_group:
                    m_obj = m_by_mc[cb.measure_mc]
                    for pm in m_obj.part_measures:
                        if pm.part_id != cb.part_id:
                            continue
                        for st in pm.staves:
                            if st.staff_number != cb.staff_number:
                                continue
                            for vc in st.voices:
                                if vc.voice_id != cb.voice_id:
                                    continue
                                chord_only_eids.extend(
                                    ev.event_id for ev in vc.events if ev.kind == "chord"
                                )
                if len(chord_only_eids) >= 2:
                    disc_span = build_coordinate_span(
                        score,
                        mov,
                        contiguous_group[0].measure_mc,
                        contiguous_group[-1].measure_mc,
                        part_id=first_cb.part_id,
                        staff_number=first_cb.staff_number,
                        voice_id=first_cb.voice_id,
                        event_ids=chord_only_eids,
                        discontiguous=True,
                    )
                    nodes.append(
                        AnalyticalNode(
                            node_id=f"an.{score.work_id}.L3.{mov.movement_id}.discontiguous_chords",
                            layer=3,
                            domain="texture_density_and_role_exchange",
                            label=(
                                f"Discontiguous Syncopated/Chordal Punctuation ({mov.movement_id}:"
                                f"mc={disc_span.measure_mc_start}..{disc_span.measure_mc_end})"
                            ),
                            provenance_source="automated_deterministic",
                            analysis_status="structural_support_non_thematic",
                            capability_basis="implemented_deterministic",
                            coordinate_spans=[disc_span],
                            parent_node_ids=_find_enclosing_section_ids(
                                mov.movement_id,
                                disc_span.measure_mc_start,
                                disc_span.measure_mc_end,
                            ),
                            observed_facts={
                                "discontiguous_chord_event_count": len(chord_only_eids),
                                "active_measures_mc": disc_span.discontiguous_measure_mcs,
                            },
                        )
                    )

    # Generic detached sub-cell bridge nodes & edges
    detached_node_ids: list[str] = []
    for idx_det, det in enumerate(subcell_detachments, start=1):
        det_sp: ScoreCoordinateSpan = det["span"]
        det_node_id = (
            f"an.{score.work_id}.L3.detached_subcell.{det_sp.movement_id}.mc{det_sp.measure_mc_start}.{idx_det:02d}"
        )
        detached_node_ids.append(det_node_id)
        deps = [motor_establisher_node_id] if motor_establisher_node_id else []
        # Multi-parent support when a detached bridge sits at or near a section boundary!
        enclosing_secs = _find_enclosing_section_ids(
            det_sp.movement_id,
            max(1, det_sp.measure_mc_start - 1),
            min(
                len(mov_by_id[det_sp.movement_id].measures),
                det_sp.measure_mc_end + 1,
            ),
        )
        nodes.append(
            AnalyticalNode(
                node_id=det_node_id,
                layer=3,
                domain="motif_discovery_and_lineage",
                label=(
                    f"Detached Motor Tail Sub-Cell ({det_sp.movement_id}:{det_sp.part_id}:"
                    f"mc={det_sp.measure_mc_start} {det['staff_voice']})"
                ),
                provenance_source="automated_deterministic",
                responsibility_kind="coordinate_fact",
                analysis_status="hypothesis",
                capability_basis="implemented_deterministic",
                coordinate_spans=[det_sp],
                parent_node_ids=enclosing_secs,
                depends_on_node_ids=deps,
                observed_facts={
                    "pitches": det["pitches"],
                    "subcell_role": det["subcell_role"],
                },
            )
        )
        if motor_establisher_node_id:
            edges.append(
                LayerRelationEdge(
                    edge_id=f"ed.{motor_establisher_node_id}.split.{det_node_id}",
                    source_node_id=motor_establisher_node_id,
                    target_node_id=det_node_id,
                    direction="long_range_horizontal",
                    relation_type="accompaniment_subcell_detachment_candidate",
                    statistical_similarity=1.0,
                    derivation_status="plausible_derivation_hypothesis",
                    compositional_importance="candidate_subcell_or_fragment",
                    coordinate_evidence=[det_sp],
                    rationale="Exact diatonic/rhythmic 6-note tail of accompaniment motor recurs detached outside full motor statements.",
                )
            )

    # Generic reciprocal stream role-exchange nodes (MOT-12, FIX-03)
    role_swap_node_ids: list[str] = []
    for idx_rs, rs in enumerate(role_exchanges, start=1):
        mov_obj = mov_by_id[rs["movement_id"]]
        mc0, mc1 = rs["measure_mc_range"]
        rs_span = build_coordinate_span(score, mov_obj, mc0, mc1)
        rs_node_id = f"an.{score.work_id}.L2.role_exchange.{mov_obj.movement_id}.mc{mc0}.{idx_rs:02d}"
        role_swap_node_ids.append(rs_node_id)
        deps = [motor_establisher_node_id] if motor_establisher_node_id else []
        nodes.append(
            AnalyticalNode(
                node_id=rs_node_id,
                layer=2,
                domain="texture_density_and_role_exchange",
                label=(
                    f"Reciprocal Melody/Motor Stream Role Exchange ({mov_obj.movement_id}:mc={mc0}..{mc1} "
                    f"{rs['staff_voice_a']} <-> {rs['staff_voice_b']})"
                ),
                provenance_source="automated_deterministic",
                responsibility_kind="coordinate_fact",
                analysis_status="observed",
                capability_basis="implemented_deterministic",
                coordinate_spans=[rs_span],
                parent_node_ids=_find_enclosing_section_ids(mov_obj.movement_id, mc0, mc1),
                depends_on_node_ids=deps,
                observed_facts=rs,
                parameter_state=IntegratedParameterState(
                    register_band="wide_multi_register",
                    interaction_mode="role_inverted_dialogue",
                    interaction_rationale=(
                        f"Streams {rs['staff_voice_a']} and {rs['staff_voice_b']} swap melodic-motif "
                        f"and accompaniment-motor roles across mc={mc0 - 1}->{mc0} (hand allocation hypothetical without fingering)."
                    ),
                ),
            )
        )
        if motor_establisher_node_id:
            edges.append(
                LayerRelationEdge(
                    edge_id=f"ed.{motor_establisher_node_id}.swap.{rs_node_id}",
                    source_node_id=motor_establisher_node_id,
                    target_node_id=rs_node_id,
                    direction="simultaneous_vertical_combination",
                    relation_type="reciprocal_stream_role_exchange",
                    statistical_similarity=1.0,
                    derivation_status="observed_exact_recurrence_candidate",
                    compositional_importance="hand_or_role_inverted_counterpart",
                    coordinate_evidence=[rs_span],
                    rationale="Stream previously carrying melody adopts accompaniment motor while former motor stream states melodic motif.",
                )
            )

    # Pass 4 — Generic counter-coupled high-register quiet (pp/ppp) detection (reactive to score pitch/dynamic edits! T-05)
    quiet_tokens = {"pp", "ppp", "pppp", "leggierissimo"}
    for m_sum in discovered_motifs:
        if m_sum.pattern_class != "thematic_melodic_kernel" or len(m_sum.full_occurrences) < 2:
            continue
        base_sp = m_sum.full_occurrences[0]
        mov0 = mov_by_id[base_sp.movement_id]
        base_midis = [
            na.sounding_pitch.midi_number
            for m in mov0.measures
            if base_sp.measure_mc_start <= m.measure_mc <= base_sp.measure_mc_end
            for pm in m.part_measures
            for st in pm.staves
            for vc in st.voices
            for ev in vc.events
            if ev.event_id in set(base_sp.event_ids)
            for na in ev.notes
        ]
        if not base_midis:
            continue
        base_peak = max(base_midis)

        for occ_sp in m_sum.full_occurrences[1:]:
            mov_k = mov_by_id[occ_sp.movement_id]
            occ_midis: list[int] = []
            occ_dyns: list[str] = []
            occ_txts: list[str] = []
            for m in mov_k.measures:
                if occ_sp.measure_mc_start <= m.measure_mc <= occ_sp.measure_mc_end:
                    d_m, t_m = _extract_measure_dynamics_and_texts(m)
                    occ_dyns.extend(d_m)
                    occ_txts.extend(t_m)
                    for pm in m.part_measures:
                        for st in pm.staves:
                            for vc in st.voices:
                                for ev in vc.events:
                                    if ev.event_id in set(occ_sp.event_ids):
                                        occ_midis.extend(
                                            na.sounding_pitch.midi_number for na in ev.notes
                                        )
            if not occ_midis:
                continue
            shift_semi = max(occ_midis) - base_peak
            has_quiet = any(
                d.strip().lower() in quiet_tokens for d in occ_dyns
            ) or any(
                any(qt in t.lower() for qt in quiet_tokens) for t in occ_txts
            )
            if shift_semi >= 10 and has_quiet:
                cc_id = (
                    f"an.{score.work_id}.L5.counter_coupled_high_quiet."
                    f"{occ_sp.movement_id}.mc{occ_sp.measure_mc_start}.{m_sum.family_id}"
                )
                if any(n.node_id == cc_id for n in nodes):
                    continue
                nodes.append(
                    AnalyticalNode(
                        node_id=cc_id,
                        layer=5,
                        domain="form_phrase_and_expression_engines",
                        label=(
                            f"Counter-Coupled High-Register Quiet Return ({m_sum.family_id}, "
                            f"+{shift_semi} semitones with {', '.join(occ_dyns or occ_txts[:2])})"
                        ),
                        provenance_source="automated_deterministic",
                        analysis_status="observed",
                        capability_basis="observable_proxy_only",
                        coordinate_spans=[occ_sp],
                        parent_node_ids=_find_enclosing_section_ids(
                            occ_sp.movement_id, occ_sp.measure_mc_start, occ_sp.measure_mc_end
                        ),
                        observed_facts={
                            "motif_family_id": m_sum.family_id,
                            "register_shift_semitones_vs_earliest": shift_semi,
                            "observed_dynamics": occ_dyns,
                            "observed_texts": occ_txts,
                        },
                        parameter_state=IntegratedParameterState(
                            register_band="extreme_8va" if max(occ_midis) >= 88 else "high",
                            register_min_midi=min(occ_midis),
                            register_max_midi=max(occ_midis),
                            dynamic_marking=occ_dyns[0] if occ_dyns else "quiet_text_indication",
                            character_indication=", ".join(occ_txts[:2]) if occ_txts else None,
                            interaction_mode="counter_coupled_inward_poetic_apex",
                            interaction_rationale=(
                                f"Motif {m_sum.family_id} shifts +{shift_semi} semitones above its earliest statement "
                                f"while coupled with quiet markings ({occ_dyns or occ_txts})."
                            ),
                        ),
                    )
                )

    # Optionally compare or attach explicitly provenance-tagged reference annotations (FIX-03)
    ref_mode_recorded: Literal[
        "excluded_pure_automated",
        "compared_only_not_merged",
        "attached_with_explicit_provenance",
    ] = "excluded_pure_automated"
    if reference_annotation is not None and reference_mode == "attach_tagged_reference":
        ref_mode_recorded = "attached_with_explicit_provenance"
        existing_nids = {n.node_id for n in nodes}
        for rn in reference_annotation.reference_nodes:
            if rn.node_id not in existing_nids:
                nodes.append(
                    rn.model_copy(
                        update={"provenance_source": reference_annotation.provenance_source}
                    )
                )
        existing_eids = {e.edge_id for e in edges}
        all_nids = {n.node_id for n in nodes}
        for re_edge in reference_annotation.reference_edges:
            if (
                re_edge.edge_id not in existing_eids
                and re_edge.source_node_id in all_nids
                and re_edge.target_node_id in all_nids
            ):
                edges.append(
                    re_edge.model_copy(
                        update={"provenance_source": reference_annotation.provenance_source}
                    )
                )
        correspondences.extend(reference_annotation.edition_correspondences)
        deep_events.extend(
            d.model_copy(update={"provenance_source": reference_annotation.provenance_source})
            for d in reference_annotation.deep_event_analyses
            if set(d.depends_on_node_ids).issubset(all_nids)
        )
        choice_studies.extend(
            s.model_copy(update={"provenance_source": reference_annotation.provenance_source})
            for s in reference_annotation.compositional_choice_studies
            if set(s.depends_on_node_ids).issubset(all_nids)
        )
        creative_hyps.extend(reference_annotation.creative_hypotheses)
        competing_sets.extend(reference_annotation.competing_interpretations)
        open_questions.extend(reference_annotation.open_questions)
    elif reference_annotation is not None and reference_mode == "compare_only":
        ref_mode_recorded = "compared_only_not_merged"

    has_expressive_marks = any(
        bool(r.dynamic_and_text_markings) for r in survey_records
    ) or any(
        bool(mv.slur_spans or mv.hairpin_spans or mv.pedal_spans or mv.ottava_spans)
        for mv in score.movements
    )

    # Compute Pass 1..8 ledger strictly from actual executed outputs (PASS-01)
    def _build_pass_ledger(
        curr_nodes: list[AnalyticalNode],
        curr_edges: list[LayerRelationEdge],
        curr_deep: list[EventDeepAnalysisRecord],
        curr_studies: list[CompositionalChoiceStudy],
    ) -> list[PassExecutionRecord]:
        any_stale = (
            any(n.review_stale for n in curr_nodes)
            or any(d.review_stale for d in curr_deep)
            or any(s.review_stale for s in curr_studies)
        )
        rev_count = sum(len(n.retrospective_revisions) for n in curr_nodes)
        if not curr_deep and not curr_studies:
            p5_status = "deferred_unimplemented_engine"
            p5_summary = "No autonomous deep-event or counterfactual choice prose generated (generic prose engine deferred to MB-070/MB-100)."
        elif all(
            d.provenance_source == "project_curated_reference" for d in curr_deep
        ) and all(
            s.provenance_source == "project_curated_reference" for s in curr_studies
        ):
            p5_status = "review_pending_stale" if any_stale else "reference_attached_not_auto_generated"
            p5_summary = (
                f"Attached {len(curr_deep)} external project_curated_reference 10-question records and "
                f"{len(curr_studies)} choice studies (explicitly separated from automated output)."
            )
        else:
            p5_status = "review_pending_stale" if any_stale else "completed_bounded"
            p5_summary = f"Evaluated {len(curr_deep)} deep-event and {len(curr_studies)} choice records."

        p6_status = (
            "review_pending_stale"
            if any_stale
            else ("completed_bounded" if rev_count > 0 else "not_applicable_or_empty")
        )

        return [
            PassExecutionRecord(
                pass_number=1,
                pass_name="Pass 1: Whole-Work & Multi-Movement Overview",
                status="completed_bounded" if score.movements else "not_run",
                implemented_scope_summary=(
                    f"Indexed {len(score.movements)} movement(s) and observable tempo/meter/key landmark spans."
                ),
                deferred_scope_summary="Autonomous tonal-plan & FormGraph solver deferred to MB-040/MB-070.",
                produced_node_count=sum(1 for n in curr_nodes if n.layer in (7, 8, 9, 10)),
                produced_edge_count=len(score.movements),
            ),
            PassExecutionRecord(
                pass_number=2,
                pass_name="Pass 2: Exhaustive Local Measure & Voice Survey",
                status="completed_bounded" if survey_records else "not_run",
                implemented_scope_summary=(
                    f"Bijectively surveyed {len(survey_records)} (measure, voice) slices with zero work_id hardcoding."
                ),
                deferred_scope_summary="Roman-numeral/prototype harmony and hand-ergonomics solvers deferred to MB-040/MB-050.",
                produced_node_count=sum(1 for n in curr_nodes if n.layer in (1, 2)),
                produced_edge_count=0,
            ),
            PassExecutionRecord(
                pass_number=3,
                pass_name="Pass 3: Seedless & Curated Long-Range Motif, Fragment, and Role-Exchange Search",
                status="completed_bounded",
                implemented_scope_summary=(
                    f"Executed {motif_mode} search: {len(discovered_motifs)} motif/motor families, "
                    f"{len(subcell_detachments)} detached sub-cells, {len(co_occurrences)} co-occurrences, "
                    f"and {len(role_exchanges)} reciprocal role exchanges with symmetric null baselines."
                ),
                deferred_scope_summary="Multi-work corpus comparison awaits MB-030.",
                produced_node_count=sum(1 for n in curr_nodes if n.layer in (3, 6)),
                produced_edge_count=len(curr_edges),
                output_digest_sha256=search_ledger.get("seedless_result_digest_sha256"),
            ),
            PassExecutionRecord(
                pass_number=4,
                pass_name="Pass 4: Observable Expression, Breath, & Parameter-Coupling Survey",
                status="completed_bounded" if has_expressive_marks else "not_applicable_or_empty",
                implemented_scope_summary=(
                    "Indexed score-notated dynamics, hairpins, pedals, slurs, rests, ottavas, and counter-coupled high-quiet returns."
                    if has_expressive_marks
                    else "Score contains zero explicit dynamic/slur/hairpin/pedal/ottava markings; no expressive proxy nodes emitted."
                ),
                deferred_scope_summary="Continuous ExpressionCurve/PhraseGraph (MB-080) and recording alignment (MB-090) deferred.",
                produced_node_count=sum(1 for n in curr_nodes if n.layer == 5),
            ),
            PassExecutionRecord(
                pass_number=5,
                pass_name="Pass 5: Integrated 10-Question Event Deep Analysis & Choice Reverse-Analysis",
                status=p5_status,  # type: ignore[arg-type]
                implemented_scope_summary=p5_summary,
                deferred_scope_summary="Autonomous multi-theory prose & counterfactual score synthesis deferred to MB-070/MB-100.",
            ),
            PassExecutionRecord(
                pass_number=6,
                pass_name="Pass 6: Retrospective Re-interpretation & Dependency Propagation",
                status=p6_status,  # type: ignore[arg-type]
                implemented_scope_summary=(
                    f"Recorded {rev_count} algorithmic retrospective revision(s) and propagated dependency invalidation."
                    if rev_count > 0
                    else "No downstream accompaniment-to-bridge or role-exchange revisions triggered."
                ),
                deferred_scope_summary="Multi-movement cyclic re-interpretation expands in MB-030/MB-055.",
            ),
            PassExecutionRecord(
                pass_number=7,
                pass_name="Pass 7: Bijective Completeness, Symmetric Null-Model, & Honesty Audit",
                status="completed_bounded",
                implemented_scope_summary="Verified bijective event/notehead/span accounting, symmetric null statistics, and honesty gates.",
                deferred_scope_summary="Independent human musicologist review remains pending.",
            ),
            PassExecutionRecord(
                pass_number=8,
                pass_name="Pass 8: Compositional Principle Extraction & Creative Sandbox Seeding",
                status="deferred_unimplemented_engine",
                implemented_scope_summary=(
                    f"Retained {len(creative_hyps)} isolated creative sandbox hypotheses (historical promotion blocked)."
                ),
                deferred_scope_summary="Empirical MC/AB score-and-audio creative validation awaits MC-01..03 and MB-100+.",
            ),
        ]

    unit_kind = (
        "synthetic_test_unit"
        if score.is_synthetic_fixture
        else (
            "multi_movement_member"
            if len(score.movements) > 1
            else "cycle_member_piece"
        )
    )
    work_unit = AnalyticalWorkUnit(
        unit_id=f"UNIT_{score.work_id}__{score.edition_id}",
        parent_work_id=score.work_id,
        unit_kind=unit_kind,  # type: ignore[arg-type]
        title=f"{score.work_id} ({score.edition_id}) — {', '.join(m.title for m in score.movements)}",
        movement_ids=[m.movement_id for m in score.movements],
        primary_edition_id=score.edition_id,
        primary_score_version_id=score.score_version_id,
        compared_edition_ids=sorted(
            {
                c.target_span.edition_id
                for c in correspondences
                if c.target_span.work_id == score.work_id
                and c.target_span.edition_id != score.edition_id
            }
        ),
        source_accessibility="synthetic" if score.is_synthetic_fixture else "available",
        sample_research_role="Generic MB-035A/B bounded symbolic analysis unit.",
    )

    completion = WorkCompletionMatrix(
        score_acquisition_and_normalization=(
            "synthetic_fixture_in_memory"
            if score.is_synthetic_fixture
            else "normalized_single_edition_verified"
        ),
        event_inventory_survey="all_measures_voices_events_surveyed",
        local_musicological_analysis="bounded_symbolic_and_external_proxy_only",
        long_range_relational_analysis="motif_and_textural_arcs_mapped_bounded",
        independent_interpretive_audit="deterministic_null_and_completeness_audit_only",
        principle_extraction_and_validation=(
            "bounded_choice_and_hypothesis_candidates_only"
            if (choice_studies or creative_hyps)
            else "none"
        ),
        composition_engine_implementation="not_implemented",
        creative_transfer_validation="untested",
        detector_calibration_split=(
            "not_applicable"
            if (score.is_synthetic_fixture or motif_mode == "seedless_only" or benchmark is None)
            else "in_sample_calibrated"
        ),
        multimodal_score_and_audio_comprehension_status="symbolic_and_renderer_drift_logged_only",
    )

    initial_bundle = WorkAnalysisBundle(
        bundle_id=f"BND_{score.work_id}__{score.edition_id}_MB035B",
        gate_level=(
            "MB-035A_schema_and_memory_only"
            if score.is_synthetic_fixture
            else "MB-035B_bounded_real_slice"
        ),
        work_unit=work_unit,
        is_synthetic_fixture=score.is_synthetic_fixture,
        source_file_sha256=score.source_file_sha256,
        canonical_score_sha256=canonical_score_sha256,
        canonical_semantic_digest=canonical_semantic_digest,
        analysis_config={
            "motif_mode": motif_mode,
            "reference_mode": reference_mode,
            "null_trials": null_trials,
            "rng_seed": rng_seed,
            "engine_version": __version__,
        },
        reference_annotation_mode=ref_mode_recorded,
        capability_manifest=build_mb035b_capability_manifest(),
        pass_ledger=_build_pass_ledger(nodes, edges, deep_events, choice_studies),
        completion_matrix=completion,
        measure_voice_survey=survey_records,
        motif_search_ledger=search_ledger,
        discovered_motifs=discovered_motifs,
        co_occurrences=co_occurrences,
        graph=MultiLayerAnalysisGraph(
            nodes=nodes,
            edges=edges,
            edition_correspondences=correspondences,
        ),
        deep_event_analyses=deep_events,
        compositional_choice_studies=choice_studies,
        creative_hypotheses=creative_hyps,
        competing_interpretations=competing_sets,
        open_questions=open_questions,
    )

    store = WorkMemoryStore(initial_bundle)

    # Pass 6: Generic algorithmic retrospective revision if motor later detaches sub-cells or swaps roles!
    if motor_establisher_node_id is not None and (detached_node_ids or role_swap_node_ids):
        trigger_id = (role_swap_node_ids or detached_node_ids)[0]
        inv_rec = store.append_retrospective_revision(
            motor_establisher_node_id,
            RetrospectiveRevisionEntry(
                revision_id=f"rev.{score.work_id}.pass6.motor_structural_agency",
                triggered_by_node_id=trigger_id,
                pass_number=6,
                provenance_source="automated_deterministic",
                previous_role_summary="Initial Pass 2 classified accompaniment motor solely as local ostinato support.",
                revised_role_summary=(
                    f"Retains accompaniment-motor identity (excluded from false melodic lineage), "
                    f"while recording {len(detached_node_ids)} detached sub-cell bridge(s) and "
                    f"{len(role_swap_node_ids)} reciprocal stream role exchange(s) later in the work."
                ),
                rationale="Triggered automatically by downstream sub-cell detachment / reciprocal stream role exchange.",
            ),
        )
        # FIX-05 / R-01: Re-validate ONLY automated_deterministic coordinate_fact dependent nodes
        # against the actual CanonicalScore via coordinate_revalidation. Any computed_observation,
        # interpretation, or creative_choice dependent entities remain review_stale=True (pending_reanalysis
        # or stale) until genuine registered re-execution or curator/human review!
        if inv_rec is not None:
            node_by_id = {n.node_id: n for n in store.bundle.graph.nodes}
            for imp_nid in inv_rec.impacted_node_ids:
                imp_node = node_by_id[imp_nid]
                if (
                    imp_node.provenance_source == "automated_deterministic"
                    and imp_node.responsibility_kind == "coordinate_fact"
                ):
                    store.resolve_stale_entity(
                        target_entity_kind="node",
                        target_entity_id=imp_nid,
                        invalidation_id=inv_rec.invalidation_id,
                        resolution_method="coordinate_revalidation",
                        reviewer_type="automated_verifier",
                        reviewer_id="pass7_deterministic_coordinate_verifier",
                        score=score,
                        outcome_summary=(
                            "Re-validated event/note/time coordinates directly against CanonicalScore after "
                            "upstream motor agency annotation; coordinate facts remain invariant."
                        ),
                    )
                elif imp_node.provenance_source == "automated_deterministic":
                    store.mark_pending_reanalysis(
                        target_entity_kind="node",
                        target_entity_id=imp_nid,
                    )

    updated_ledger = _build_pass_ledger(
        store.bundle.graph.nodes,
        store.bundle.graph.edges,
        store.bundle.deep_event_analyses,
        store.bundle.compositional_choice_studies,
    )
    ref_comp: dict[str, Any] = {}
    if reference_annotation is not None and reference_mode in (
        "compare_only",
        "attach_tagged_reference",
    ):
        ref_comp = compare_bundle_against_reference_annotation(
            store.bundle, reference_annotation
        )

    final_bundle = store.bundle.model_copy(
        update={
            "pass_ledger": updated_ledger,
            "reference_comparison_summary": ref_comp,
        }
    )
    audit = verify_work_analysis_bundle_integrity(
        final_bundle,
        score,
        expected_canonical_file_sha256=canonical_score_sha256,
        expected_canonical_semantic_digest=canonical_semantic_digest,
    )
    return final_bundle.model_copy(update={"audit_summary": audit})


def verify_work_analysis_bundle_integrity(
    bundle: WorkAnalysisBundle,
    score: CanonicalScore,
    *,
    expected_canonical_file_sha256: str | None = None,
    expected_canonical_semantic_digest: str | None = None,
    expected_source_file_sha256: str | None = None,
    valid_claim_ids: set[str] | None = None,
    acquired_edition_ids: set[str] | None = None,
    require_zero_stale_for_gate: bool = False,
    strict_gate_mode: bool = False,
) -> dict[str, Any]:
    """Pass 7 bijective verifier catching missing/duplicate/relocated events & notes, span bounds, hash drift, and unreviewed stale clears (FIX-07, R-01, R-04d)."""
    from medtner.analysis.memory import REGISTERED_REEXECUTION_FUNCTIONS
    from medtner.analysis.models import compute_payload_digest
    from medtner.corpus.pipeline import compute_canonical_semantic_digest

    # 1. Identity & cryptographic hash provenance checks (R-04d strict boundary)
    if strict_gate_mode:
        if not expected_canonical_file_sha256:
            raise ValueError("strict_gate_mode requires expected_canonical_file_sha256.")
        if not expected_canonical_semantic_digest:
            raise ValueError("strict_gate_mode requires expected_canonical_semantic_digest.")
        if valid_claim_ids is None:
            raise ValueError("strict_gate_mode requires valid_claim_ids from authoritative knowledge SSOT.")
        if not bundle.is_synthetic_fixture:
            if not bundle.source_file_sha256 or not score.source_file_sha256:
                raise ValueError("strict_gate_mode requires non-null source_file_sha256 on real-work bundle and score.")
            if expected_source_file_sha256 is not None and bundle.source_file_sha256 != expected_source_file_sha256:
                raise ValueError(
                    f"strict_gate_mode source_file_sha256 mismatch: bundle={bundle.source_file_sha256!r} != raw={expected_source_file_sha256!r}."
                )
        recomputed_sem = compute_canonical_semantic_digest(score)
        if recomputed_sem != expected_canonical_semantic_digest:
            raise ValueError(
                f"strict_gate_mode semantic digest verification failed: recomputed {recomputed_sem!r} != expected {expected_canonical_semantic_digest!r}."
            )
        if bundle.canonical_semantic_digest != recomputed_sem:
            raise ValueError(
                f"strict_gate_mode bundle canonical_semantic_digest {bundle.canonical_semantic_digest!r} != recomputed {recomputed_sem!r}."
            )

    if bundle.work_unit.parent_work_id != score.work_id:
        raise ValueError(
            f"Bundle work_id {bundle.work_unit.parent_work_id!r} != score.work_id {score.work_id!r}."
        )
    if bundle.work_unit.primary_edition_id != score.edition_id:
        raise ValueError(
            f"Bundle edition_id {bundle.work_unit.primary_edition_id!r} != score.edition_id {score.edition_id!r}."
        )
    if (
        bundle.work_unit.primary_score_version_id != "unspecified"
        and bundle.work_unit.primary_score_version_id != score.score_version_id
    ):
        raise ValueError(
            f"Bundle score_version_id {bundle.work_unit.primary_score_version_id!r} != score.score_version_id {score.score_version_id!r}."
        )
    if bundle.source_file_sha256 is not None and score.source_file_sha256 is not None:
        if bundle.source_file_sha256 != score.source_file_sha256:
            raise ValueError(
                f"Bundle source_file_sha256 ({bundle.source_file_sha256}) != score ({score.source_file_sha256})."
            )
    if expected_canonical_file_sha256 is not None:
        if bundle.canonical_score_sha256 != expected_canonical_file_sha256:
            raise ValueError(
                f"CanonicalScore byte SHA-256 mismatch: bundle records {bundle.canonical_score_sha256!r}, "
                f"actual input file is {expected_canonical_file_sha256!r}."
            )
    if expected_canonical_semantic_digest is not None and bundle.canonical_semantic_digest is not None:
        if bundle.canonical_semantic_digest != expected_canonical_semantic_digest:
            raise ValueError(
                f"CanonicalScore semantic digest mismatch: bundle records {bundle.canonical_semantic_digest!r}, "
                f"actual score is {expected_canonical_semantic_digest!r}."
            )

    # 2. Build authoritative score inventory keyed by exact coordinates
    expected_slice_events: dict[tuple[str, int, str, int, str], list[str]] = {}
    expected_slice_notes: dict[tuple[str, int, str, int, str], list[str]] = {}
    event_meta: dict[str, tuple[str, int, str, str, int, str, Fraction, Fraction, set[str]]] = {}
    note_to_event: dict[str, str] = {}
    measure_bounds_by_mov: dict[tuple[str, int], tuple[str, Fraction, Fraction]] = {}
    total_score_measures = 0
    total_score_noteheads = 0
    total_score_rests = 0

    for mov in score.movements:
        total_score_measures += len(mov.measures)
        cum_qn = Fraction(0, 1)
        for m in mov.measures:
            m_start_qn = cum_qn
            m_end_qn = cum_qn + m.actual_duration_qn.as_fraction()
            cum_qn = m_end_qn
            measure_bounds_by_mov[(mov.movement_id, m.measure_mc)] = (
                m.measure_printed,
                m_start_qn,
                m_end_qn,
            )
            for pm in m.part_measures:
                for st in pm.staves:
                    for vc in st.voices:
                        if not vc.events:
                            continue
                        s_key = (
                            mov.movement_id,
                            m.measure_mc,
                            pm.part_id,
                            st.staff_number,
                            vc.voice_id,
                        )
                        e_list: list[str] = []
                        n_list: list[str] = []
                        for ev in vc.events:
                            e_list.append(ev.event_id)
                            ev_nids: set[str] = set()
                            if ev.kind == "rest":
                                total_score_rests += 1
                            else:
                                total_score_noteheads += len(ev.notes)
                                for na in ev.notes:
                                    if na.note_id:
                                        n_list.append(na.note_id)
                                        ev_nids.add(na.note_id)
                                        note_to_event[na.note_id] = ev.event_id
                            ev_on = ev.onset_in_movement_qn.as_fraction()
                            ev_end = ev_on + ev.duration_qn.as_fraction()
                            event_meta[ev.event_id] = (
                                mov.movement_id,
                                m.measure_mc,
                                m.measure_printed,
                                pm.part_id,
                                st.staff_number,
                                vc.voice_id,
                                ev_on,
                                ev_end,
                                ev_nids,
                            )
                        expected_slice_events[s_key] = e_list
                        expected_slice_notes[s_key] = n_list

    # 3. Bijective Pass 2 survey verification (detects same-count swap/delete+duplicate/relocation!)
    seen_survey_keys: set[tuple[str, int, str, int, str]] = set()
    survey_all_events: list[str] = []
    for rec in bundle.measure_voice_survey:
        r_key = (
            rec.movement_id,
            rec.measure_mc,
            rec.part_id,
            rec.staff_number,
            rec.voice_id,
        )
        if r_key in seen_survey_keys:
            raise ValueError(f"Duplicate MeasureVoiceSurveyRecord slice key: {r_key}")
        seen_survey_keys.add(r_key)
        if r_key not in expected_slice_events:
            raise ValueError(
                f"Survey contains nonexistent or empty score voice slice: {r_key}"
            )
        exp_eids = expected_slice_events[r_key]
        if rec.event_ids != exp_eids:
            missing_e = [e for e in exp_eids if e not in set(rec.event_ids)]
            extra_e = [e for e in rec.event_ids if e not in set(exp_eids)]
            dups_e = [e for e, c in Counter(rec.event_ids).items() if c > 1]
            raise ValueError(
                f"Bijective event mismatch in slice {r_key}: missing={missing_e[:5]}, "
                f"extra_or_relocated={extra_e[:5]}, duplicates={dups_e[:5]}"
            )
        exp_nids = expected_slice_notes[r_key]
        if rec.note_ids and rec.note_ids != exp_nids:
            raise ValueError(
                f"Bijective note_id mismatch in slice {r_key}: expected {len(exp_nids)} exact notes, got {rec.note_ids[:5]}"
            )
        if rec.notehead_count != len(exp_nids):
            raise ValueError(
                f"Survey notehead_count ({rec.notehead_count}) != actual ({len(exp_nids)}) in {r_key}."
            )
        survey_all_events.extend(rec.event_ids)

    missing_slices = sorted(set(expected_slice_events) - seen_survey_keys)
    if missing_slices:
        raise ValueError(f"Survey missed active voice slices: {missing_slices[:10]}")

    surveyed_measures = {(r.movement_id, r.measure_mc) for r in bundle.measure_voice_survey}
    expected_measures = {
        (mov.movement_id, m.measure_mc)
        for mov in score.movements
        for m in mov.measures
        if any(vc.events for pm in m.part_measures for st in pm.staves for vc in st.voices)
    }
    if expected_measures - surveyed_measures:
        raise ValueError(
            f"Survey missed measures with events: {sorted(expected_measures - surveyed_measures)[:10]}"
        )

    # 4. Exhaustive coordinate span validator across ALL bundle entities
    verified_spans_count = 0
    pending_external_spans_count = 0
    known_acquired_editions = acquired_edition_ids or {score.edition_id}

    def _verify_span(sp: ScoreCoordinateSpan, owner_label: str) -> None:
        nonlocal verified_spans_count, pending_external_spans_count
        if sp.work_id != score.work_id or sp.edition_id != score.edition_id:
            pending_external_spans_count += 1
            return

        if sp.score_version_id != score.score_version_id:
            raise ValueError(
                f"{owner_label} span score_version_id {sp.score_version_id!r} != {score.score_version_id!r}."
            )
        b_start = measure_bounds_by_mov.get((sp.movement_id, sp.measure_mc_start))
        b_end = measure_bounds_by_mov.get((sp.movement_id, sp.measure_mc_end))
        if b_start is None or b_end is None:
            raise ValueError(
                f"{owner_label} references nonexistent movement/measure ({sp.movement_id}, {sp.measure_mc_start}..{sp.measure_mc_end})."
            )
        if sp.measure_printed_start != b_start[0] or sp.measure_printed_end != b_end[0]:
            raise ValueError(
                f"{owner_label} printed measure mismatch: span=({sp.measure_printed_start}..{sp.measure_printed_end}) "
                f"vs score=({b_start[0]}..{b_end[0]})."
            )

        span_t0 = (
            sp.onset_start_in_movement_qn.as_fraction()
            if sp.onset_start_in_movement_qn is not None
            else b_start[1]
        )
        span_t1 = (
            sp.end_in_movement_qn.as_fraction()
            if sp.end_in_movement_qn is not None
            else b_end[2]
        )
        if span_t0 < b_start[1] or span_t1 > b_end[2]:
            raise ValueError(
                f"{owner_label} time bounds [{span_t0}, {span_t1}] exceed measure bounds [{b_start[1]}, {b_end[2]}]."
            )

        if len(set(sp.event_ids)) != len(sp.event_ids):
            raise ValueError(f"{owner_label} contains duplicate event_ids in span.")

        span_eid_set = set(sp.event_ids)
        for eid in sp.event_ids:
            meta = event_meta.get(eid)
            if meta is None:
                raise ValueError(f"{owner_label} references nonexistent event_id {eid!r}.")
            ev_mov, ev_mc, _ev_mn, ev_part, ev_staff, ev_voice, ev_on, _ev_end, _ev_nids = meta
            if ev_mov != sp.movement_id:
                raise ValueError(
                    f"{owner_label} event {eid!r} belongs to movement {ev_mov!r}, not {sp.movement_id!r}."
                )
            if not (sp.measure_mc_start <= ev_mc <= sp.measure_mc_end):
                raise ValueError(
                    f"{owner_label} event {eid!r} at mc={ev_mc} lies outside span mc={sp.measure_mc_start}..{sp.measure_mc_end}."
                )
            if sp.is_discontiguous_event_set and sp.discontiguous_measure_mcs:
                if ev_mc not in sp.discontiguous_measure_mcs:
                    raise ValueError(
                        f"{owner_label} event {eid!r} at mc={ev_mc} missing from discontiguous_measure_mcs {sp.discontiguous_measure_mcs}."
                    )
            if sp.part_id is not None and ev_part != sp.part_id:
                raise ValueError(
                    f"{owner_label} event {eid!r} belongs to part {ev_part!r}, not {sp.part_id!r}."
                )
            if sp.staff_number is not None and ev_staff != sp.staff_number:
                raise ValueError(
                    f"{owner_label} event {eid!r} belongs to staff {ev_staff}, not {sp.staff_number}."
                )
            if sp.voice_id is not None and ev_voice != sp.voice_id:
                raise ValueError(
                    f"{owner_label} event {eid!r} belongs to voice {ev_voice!r}, not {sp.voice_id!r}."
                )
            if not (span_t0 <= ev_on <= span_t1):
                raise ValueError(
                    f"{owner_label} event {eid!r} onset {ev_on} lies outside span time [{span_t0}, {span_t1}]."
                )

        for nid in sp.note_ids:
            owner_eid = note_to_event.get(nid)
            if owner_eid is None:
                raise ValueError(f"{owner_label} references nonexistent note_id {nid!r}.")
            if span_eid_set and owner_eid not in span_eid_set:
                raise ValueError(
                    f"{owner_label} note_id {nid!r} belongs to event {owner_eid!r}, which is not in span.event_ids!"
                )
            ev_mov, ev_mc, _, ev_part, ev_staff, ev_voice, _, _, _ = event_meta[owner_eid]
            if ev_mov != sp.movement_id or not (sp.measure_mc_start <= ev_mc <= sp.measure_mc_end):
                raise ValueError(
                    f"{owner_label} note_id {nid!r} lies outside span movement/measure bounds."
                )
            if sp.part_id is not None and ev_part != sp.part_id:
                raise ValueError(f"{owner_label} note_id {nid!r} part mismatch.")
            if sp.staff_number is not None and ev_staff != sp.staff_number:
                raise ValueError(f"{owner_label} note_id {nid!r} staff mismatch.")
            if sp.voice_id is not None and ev_voice != sp.voice_id:
                raise ValueError(f"{owner_label} note_id {nid!r} voice mismatch.")

        verified_spans_count += 1

    node_ids_set = {n.node_id for n in bundle.graph.nodes}

    def _verify_readings(readings: list[InterpretiveReading], owner_label: str) -> None:
        if valid_claim_ids is None:
            return
        for rd in readings:
            for ref in rd.supporting_evidence_refs:
                if ref not in valid_claim_ids:
                    raise ValueError(
                        f"{owner_label} reading {rd.reading_id!r} references nonexistent claim ID {ref!r}."
                    )

    for node in bundle.graph.nodes:
        for sp in node.coordinate_spans:
            _verify_span(sp, f"Node {node.node_id}")
        _verify_readings(node.interpretive_readings, f"Node {node.node_id}")

    for edge in bundle.graph.edges:
        for sp in edge.coordinate_evidence:
            _verify_span(sp, f"Edge {edge.edge_id}")

    for corr in bundle.graph.edition_correspondences:
        _verify_span(corr.source_span, f"Correspondence {corr.correspondence_id} source")
        _verify_span(corr.target_span, f"Correspondence {corr.correspondence_id} target")
        if corr.verification_status == "verified_symbolic":
            if (
                corr.source_span.edition_id not in known_acquired_editions
                or corr.target_span.edition_id not in known_acquired_editions
            ):
                raise ValueError(
                    f"Correspondence {corr.correspondence_id!r} claims verified_symbolic on unacquired edition!"
                )

    for dm in bundle.discovered_motifs:
        for sp in dm.full_occurrences:
            _verify_span(sp, f"Motif {dm.family_id} full_occurrence")
        for sp in dm.fragment_occurrences:
            _verify_span(sp, f"Motif {dm.family_id} fragment_occurrence")
        for sp in dm.anchor_spans:
            _verify_span(sp, f"Motif {dm.family_id} anchor_span")

    for de in bundle.deep_event_analyses:
        missing_dep = [nid for nid in de.depends_on_node_ids if nid not in node_ids_set]
        if missing_dep:
            raise ValueError(
                f"DeepEvent {de.record_id!r} depends on unknown node_ids {missing_dep}."
            )
        for sp in de.coordinate_spans:
            _verify_span(sp, f"DeepEvent {de.record_id}")
        _verify_readings(de.q9_alternative_readings_or_choices, f"DeepEvent {de.record_id}")

    for st in bundle.compositional_choice_studies:
        missing_dep = [nid for nid in st.depends_on_node_ids if nid not in node_ids_set]
        if missing_dep:
            raise ValueError(
                f"ChoiceStudy {st.study_id!r} depends on unknown node_ids {missing_dep}."
            )
        for sp in st.coordinate_spans:
            _verify_span(sp, f"ChoiceStudy {st.study_id}")
        _verify_readings(st.pluralistic_perspectives, f"ChoiceStudy {st.study_id}")

    for ci in bundle.competing_interpretations:
        for sp in ci.coordinate_spans:
            _verify_span(sp, f"CompetingInterpretation {ci.conflict_id}")
        _verify_readings(ci.readings, f"CompetingInterpretation {ci.conflict_id}")

    for oq in bundle.open_questions:
        for sp in oq.coordinate_spans:
            _verify_span(sp, f"OpenQuestion {oq.question_id}")

    # 5. FIX-05 / R-01 Stale & Resolution Cryptographic Audit
    # Every entity ever invalidated MUST either remain review_stale=True OR carry a valid StaleReviewResolutionRecord
    # bound to the LATEST invalidation, ALL current upstream ancestor digests, current target post-review digest,
    # and genuine execution/revalidation evidence!
    mem_helper = WorkMemoryStore(bundle)
    cur_node_map = {n.node_id: n for n in mem_helper.bundle.graph.nodes}
    score_payload_digest = compute_payload_digest(score.model_dump(mode="json"))
    resolutions_by_target: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for res in bundle.stale_review_resolutions:
        resolutions_by_target[(res.target_entity_kind, res.target_entity_id)].append(res)

    latest_inv_by_target: dict[tuple[str, str], str] = {}
    for inv in bundle.invalidation_history:
        for nid in inv.impacted_node_ids:
            latest_inv_by_target[("node", nid)] = inv.invalidation_id
        for did in inv.impacted_deep_event_ids:
            latest_inv_by_target[("deep_event", did)] = inv.invalidation_id
        for sid in inv.impacted_choice_study_ids:
            latest_inv_by_target[("choice_study", sid)] = inv.invalidation_id

    def _audit_resolved_entity(
        kind: Literal["node", "deep_event", "choice_study"],
        eid: str,
        entity: Any,
        expected_up_digests: dict[str, str],
    ) -> None:
        res_list = resolutions_by_target.get((kind, eid), [])
        if not res_list:
            raise ValueError(
                f"Unjustified stale clearance on {kind} {eid!r}: review_stale=False without StaleReviewResolutionRecord!"
            )
        latest_res = res_list[-1]
        expected_inv_id = latest_inv_by_target[(kind, eid)]
        if latest_res.invalidation_id != expected_inv_id:
            raise ValueError(
                f"Outdated stale resolution on {kind} {eid!r}: resolution references {latest_res.invalidation_id!r}, "
                f"but latest invalidation is {expected_inv_id!r}!"
            )
        if latest_res.target_responsibility_kind != entity.responsibility_kind:
            raise ValueError(
                f"Responsibility kind mismatch on {kind} {eid!r}: resolution={latest_res.target_responsibility_kind!r} "
                f"!= entity={entity.responsibility_kind!r}."
            )
        cur_target_digest = entity.compute_content_digest()
        if latest_res.target_post_review_digest_sha256 != cur_target_digest:
            raise ValueError(
                f"Post-review tampering detected on {kind} {eid!r}: current content digest {cur_target_digest!r} "
                f"!= reviewed post_review_digest {latest_res.target_post_review_digest_sha256!r}!"
            )
        if latest_res.reviewed_upstream_digests != expected_up_digests:
            raise ValueError(
                f"Outdated stale resolution on {kind} {eid!r}: upstream dependencies changed or missing after review!"
            )
        if latest_res.resolution_method == "coordinate_revalidation":
            if latest_res.reexecution_score_digest_sha256 != score_payload_digest:
                raise ValueError(
                    f"Outdated coordinate_revalidation on {kind} {eid!r}: score digest changed since revalidation!"
                )
        elif latest_res.resolution_method == "deterministic_reexecution":
            fn_ref = latest_res.reexecution_function_ref
            if not fn_ref or fn_ref not in REGISTERED_REEXECUTION_FUNCTIONS:
                raise ValueError(
                    f"Unregistered deterministic_reexecution function {fn_ref!r} on {kind} {eid!r}!"
                )
            spec = REGISTERED_REEXECUTION_FUNCTIONS[fn_ref]
            if spec.allowed_responsibility_kind != entity.responsibility_kind:
                raise ValueError(
                    f"Function {fn_ref!r} responsibility {spec.allowed_responsibility_kind!r} != {entity.responsibility_kind!r}."
                )
            if latest_res.reexecution_score_digest_sha256 != score_payload_digest:
                raise ValueError(
                    f"Outdated deterministic_reexecution on {kind} {eid!r}: score digest changed since execution!"
                )
            if kind == "node" and latest_res.reexecution_output_payload:
                for k_out, v_out in latest_res.reexecution_output_payload.items():
                    if k_out.startswith("recomputed_") and entity.observed_facts.get(k_out) != v_out:
                        raise ValueError(
                            f"Re-execution output mismatch on node {eid!r}: observed_facts[{k_out!r}] != reexecution payload!"
                        )

    for (kind, eid) in sorted(latest_inv_by_target):
        if kind == "node":
            n_obj = cur_node_map.get(eid)
            if n_obj is None or n_obj.review_stale:
                continue
            incoming_src = {e.source_node_id for e in bundle.graph.edges if e.target_node_id == eid}
            exp_ups = mem_helper._compute_upstream_digests_for_node_ids(
                sorted(set(n_obj.depends_on_node_ids) | set(n_obj.parent_node_ids) | incoming_src)
            )
            if not exp_ups:
                exp_ups = {n_obj.node_id: n_obj.content_digest_sha256}
            _audit_resolved_entity("node", eid, n_obj, exp_ups)
        elif kind == "deep_event":
            d_obj = next((d for d in bundle.deep_event_analyses if d.record_id == eid), None)
            if d_obj is None or d_obj.review_stale:
                continue
            exp_ups = mem_helper._compute_upstream_digests_for_node_ids(list(d_obj.depends_on_node_ids))
            _audit_resolved_entity("deep_event", eid, d_obj, exp_ups)
        elif kind == "choice_study":
            s_obj = next((s for s in bundle.compositional_choice_studies if s.study_id == eid), None)
            if s_obj is None or s_obj.review_stale:
                continue
            exp_ups = mem_helper._compute_upstream_digests_for_node_ids(list(s_obj.depends_on_node_ids))
            _audit_resolved_entity("choice_study", eid, s_obj, exp_ups)

    stale_node_ids = sorted(n.node_id for n in bundle.graph.nodes if n.review_stale)
    stale_deep_ids = sorted(d.record_id for d in bundle.deep_event_analyses if d.review_stale)
    stale_study_ids = sorted(s.study_id for s in bundle.compositional_choice_studies if s.review_stale)
    total_unresolved_stale = len(stale_node_ids) + len(stale_deep_ids) + len(stale_study_ids)

    if require_zero_stale_for_gate and total_unresolved_stale > 0:
        raise ValueError(
            f"Completion gate blocked by {total_unresolved_stale} unresolved review_stale entities: "
            f"nodes={stale_node_ids}, deep_events={stale_deep_ids}, choice_studies={stale_study_ids}"
        )

    role_counts = Counter(r.observable_role for r in bundle.measure_voice_survey)
    cap_counts = Counter(c.status for c in bundle.capability_manifest)

    return {
        "passed": True,
        "movements_surveyed": len(score.movements),
        "measures_surveyed": len(surveyed_measures),
        "total_measures_expected": total_score_measures,
        "unique_events_accounted": len(event_meta),
        "noteheads_accounted": total_score_noteheads,
        "rests_accounted": total_score_rests,
        "coordinate_spans_verified": verified_spans_count,
        "external_unacquired_spans_pending_collation": pending_external_spans_count,
        "role_distribution_by_measure_voice": dict(sorted(role_counts.items())),
        "capability_status_counts": dict(sorted(cap_counts.items())),
        "graph_node_count": len(bundle.graph.nodes),
        "graph_edge_count": len(bundle.graph.edges),
        "multi_parent_node_count": sum(
            1 for n in bundle.graph.nodes if len(n.parent_node_ids) > 1
        ),
        "discontiguous_span_count": sum(
            1
            for n in bundle.graph.nodes
            for sp in n.coordinate_spans
            if sp.is_discontiguous_event_set
        ),
        "retrospective_revision_count": sum(
            len(n.retrospective_revisions) for n in bundle.graph.nodes
        ),
        "invalidation_records_logged": len(bundle.invalidation_history),
        "stale_resolutions_verified": len(bundle.stale_review_resolutions),
        "unresolved_stale_count": total_unresolved_stale,
        "unresolved_stale_entities": {
            "nodes": stale_node_ids,
            "deep_events": stale_deep_ids,
            "choice_studies": stale_study_ids,
        },
    }


ANNOTATION_TAG_PREFIX = "[medtner-analysis]"


def strip_analysis_annotations_from_musicxml(musicxml_text: str) -> str:
    """Remove [medtner-analysis] overlay <direction> elements to verify 100% preservation of underlying score content (ANN-05)."""
    root = ET.fromstring(musicxml_text)
    for part_el in root.findall("./part"):
        for m_el in part_el.findall("./measure"):
            to_remove = []
            for ch in list(m_el):
                if ch.tag == "direction":
                    words_el = ch.find("./direction-type/words")
                    if (
                        words_el is not None
                        and words_el.text
                        and words_el.text.startswith(ANNOTATION_TAG_PREFIX)
                    ):
                        to_remove.append(ch)
            for rem in to_remove:
                m_el.remove(rem)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def export_annotated_musicxml(
    score: CanonicalScore,
    bundle: WorkAnalysisBundle,
    *,
    movement_index: int | None = None,
    verify_content_preservation: bool = True,
) -> str:
    """Export W3C XSD-valid annotated MusicXML targeting exact (part_id, staff_number, measure_mc) without silent movement[0] truncation (ANN-01, SCORE-05)."""
    if len(score.movements) > 1 and movement_index is None:
        raise ValueError(
            f"Score {score.work_id!r} has {len(score.movements)} movements; specify movement_index or use export_annotated_movements_to_musicxml."
        )
    eff_idx = 0 if movement_index is None else movement_index
    base_xml = export_canonical_to_musicxml(score, movement_index=eff_idx)
    mov = score.movements[eff_idx]
    root = ET.fromstring(base_xml)

    # Map canonical part_id -> XML part element (P1, P2, ... in exact score.parts order!)
    part_els = root.findall("./part")
    xml_part_by_canonical_id: dict[str, ET.Element] = {}
    for p_def, p_el in zip(score.parts, part_els):
        xml_part_by_canonical_id[p_def.part_id] = p_el
    default_part_id = score.parts[0].part_id

    # Key annotations by (part_id, measure_mc) -> list of (staff_number, label)
    anns_by_part_mc: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for node in bundle.graph.nodes:
        if node.layer not in (2, 3, 5, 7):
            continue
        for sp in node.coordinate_spans:
            if (
                sp.work_id == score.work_id
                and sp.edition_id == score.edition_id
                and sp.movement_id == mov.movement_id
            ):
                target_pid = sp.part_id or default_part_id
                staff_no = sp.staff_number or 1
                short_tag = f"{ANNOTATION_TAG_PREFIX}[L{node.layer}] {node.label[:64]}"
                bucket = anns_by_part_mc[(target_pid, sp.measure_mc_start)]
                if (staff_no, short_tag) not in bucket and len(bucket) < 3:
                    bucket.append((staff_no, short_tag))

    mc_by_xml_index = [m.measure_mc for m in mov.measures]
    for pid, p_el in xml_part_by_canonical_id.items():
        measure_els = p_el.findall("./measure")
        for idx_zero, m_el in enumerate(measure_els):
            if idx_zero >= len(mc_by_xml_index):
                break
            real_mc = mc_by_xml_index[idx_zero]
            items = anns_by_part_mc.get((pid, real_mc))
            if not items:
                continue
            insert_pos = 0
            for ch_i, ch in enumerate(list(m_el)):
                if ch.tag == "attributes":
                    insert_pos = ch_i + 1
            for st_num, tag_txt in reversed(items):
                dir_el = ET.Element("direction", {"placement": "above"})
                dt_el = ET.SubElement(dir_el, "direction-type")
                w_el = ET.SubElement(dt_el, "words", {"font-style": "italic"})
                w_el.text = tag_txt
                s_el = ET.SubElement(dir_el, "staff")
                s_el.text = str(st_num)
                m_el.insert(insert_pos, dir_el)

    xml_out = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        + ET.tostring(root, encoding="unicode")
        + "\n"
    )
    validate_musicxml_4_0_xsd(xml_out)

    if verify_content_preservation:
        stripped_xml = strip_analysis_annotations_from_musicxml(xml_out)
        rec_mov_score = parse_musicxml_to_canonical(musicxml_text=stripped_xml, strict=True)
        single_orig = score.model_copy(update={"movements": [mov]})
        rt = compare_canonical_scores(single_orig, rec_mov_score, require_source_sha256=False)
        rt.assert_passed()

    return xml_out


def export_annotated_movements_to_musicxml(
    score: CanonicalScore,
    bundle: WorkAnalysisBundle,
) -> list[tuple[str, str]]:
    """Export all movements of an analyzed CanonicalScore as (movement_id, annotated_musicxml) pairs (SCORE-05)."""
    return [
        (
            mov.movement_id,
            export_annotated_musicxml(score, bundle, movement_index=idx),
        )
        for idx, mov in enumerate(score.movements)
    ]


def render_holistic_analysis_markdown(bundle: WorkAnalysisBundle) -> str:
    """Render a transparent Markdown summary including ALL Q1-Q10 fields, provenance sources, and null-model metrics."""
    aud = bundle.audit_summary
    lines: list[str] = [
        f"# Holistic Bounded Analysis Report — `{bundle.work_unit.parent_work_id}` (`{bundle.work_unit.primary_edition_id}`)",
        "",
        "> [!IMPORTANT]",
        f"> **Gate & Honesty Disclosure**: `{bundle.gate_level}` | `reference_annotation_mode = {bundle.reference_annotation_mode}` | "
        "`generalization_to_medtner_corpus_permitted = false`. "
        "Automated symbolic/motif/role-exchange observations are strictly separated from externalized `project_curated_reference` annotations "
        "and deferred engines (`MB-040`–`MB-090`).",
        "",
        "## 1. Bijective Measure & Event Accounting",
        f"- **Analytical Unit**: `{bundle.work_unit.unit_id}` (`{bundle.work_unit.unit_kind}`)",
        f"- **Score Version**: `{bundle.work_unit.primary_score_version_id}`",
        f"- **Source File SHA-256**: `{bundle.source_file_sha256}`",
        f"- **CanonicalScore Byte SHA-256**: `{bundle.canonical_score_sha256}`",
        f"- **Movements Surveyed**: `{aud.get('movements_surveyed')}` | **Measures Surveyed**: `{aud.get('measures_surveyed')}/{aud.get('total_measures_expected')}`",
        f"- **Unique Events Accounted**: `{aud.get('unique_events_accounted')}` | **Noteheads Accounted**: `{aud.get('noteheads_accounted')}` | **Rests Accounted**: `{aud.get('rests_accounted')}`",
        f"- **Multi-Layer Graph**: `{aud.get('graph_node_count')}` nodes, `{aud.get('graph_edge_count')}` edges (`{aud.get('multi_parent_node_count')}` multi-parent, `{aud.get('discontiguous_span_count')}` discontiguous spans, `{aud.get('retrospective_revision_count')}` Pass-6 revisions, `{aud.get('unresolved_stale_count', 0)}` unresolved stale)",
        "",
        "## 2. Capability Honesty Matrix",
        "",
        "| Domain | Status | Implemented in MB-035B | Deferred Target |",
        "| :--- | :---: | :--- | :---: |",
    ]
    for cap in bundle.capability_manifest:
        impl_txt = "; ".join(cap.implemented_features) or "-"
        lines.append(
            f"| `{cap.domain}` | `{cap.status}` | {impl_txt} | `{cap.target_ticket or '-'}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Discovered Motif & Accompaniment-Motor Families (Symmetric Null Models)",
            "",
            "| Family ID | Mode | Class | Full / Frag | Exact(P+R) / Adaptive | Staff Xfer / Role Swap | Markov E / p (unadj / max-adj) | Derivation | Importance |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for dm in bundle.discovered_motifs:
        fw_txt = (
            f"{dm.familywise_adjusted_null_p_value:.4f}"
            if dm.familywise_adjusted_null_p_value is not None
            else "n/a"
        )
        lines.append(
            f"| `{dm.family_id}` | `{dm.discovery_mode}` | `{dm.pattern_class}` | "
            f"`{dm.occurrence_count}` / `{dm.fragment_occurrence_count}` | "
            f"`{dm.exact_pitch_and_rhythm_transposition_count}` / `{dm.context_adaptive_mutation_count}` | "
            f"`{dm.inner_voice_or_hand_transfer_count}` / `{dm.true_role_exchange_count}` | "
            f"`{dm.context_preserving_markov_null_expected:.2f}` / `{dm.context_preserving_null_p_value:.4f}` (`{fw_txt}`) | "
            f"`{dm.derivation_status}` | `{dm.compositional_importance}` |"
        )

    if bundle.deep_event_analyses:
        lines.extend(["", "## 4. Deep Event Analyses (Complete Q1–Q10 Protocol)", ""])
        for de in bundle.deep_event_analyses:
            q9_txt = "; ".join(f"[{r.analytical_framework}] {r.summary}" for r in de.q9_alternative_readings_or_choices) or "None recorded"
            lines.extend(
                [
                    f"### `{de.record_id}` — {de.title} (`provenance={de.provenance_source}`, `stale={de.review_stale}`)",
                    f"- **Q1 (Observed Score Fact)**: {de.q1_what_happens_in_score_fact}",
                    f"- **Q2 (Antecedent Links)**: {'; '.join(de.q2_antecedent_material_links_fact) or '-'}",
                    f"- **Q3a (Preserved Elements)**: {'; '.join(de.q3_preserved_elements_fact) or '-'}",
                    f"- **Q3b (Transformed Elements)**: {'; '.join(de.q3_transformed_elements_fact) or '-'}",
                    f"- **Q4 (Musical Function)**: {de.q4_musical_function_interpretation}",
                    f"- **Q5 (Why Effective Here)**: {de.q5_why_effective_at_position_interpretation}",
                    f"- **Q6 (Cross-Domain Interaction)**: {de.q6_cross_domain_interaction_interpretation}",
                    f"- **Q7 (Neighboring Phrase Impact)**: {de.q7_neighboring_phrase_impact_interpretation}",
                    f"- **Q8 (Whole-Work Arc Connection)**: {de.q8_whole_work_arc_connection_interpretation}",
                    f"- **Q9 (Alternative Readings/Choices)**: {q9_txt}",
                    f"- **Composer Intent Guard**: `{de.composer_intent_certainty}` ({de.composer_intent_hypothesis})",
                    f"- **Q10 (Transferable Principle Candidate)**: {de.q10_transferable_principle_candidate}",
                    f"- **Deferred Domains Disclosed**: `{', '.join(de.unimplemented_domains_disclosed)}`",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "",
                "## 4. Deep Event Analyses (Q1–Q10)",
                "- Purely automated mode (`reference_annotation_mode = "
                + bundle.reference_annotation_mode
                + "`): autonomous 10-question musicological prose generation is deferred (`MB-070`/`MB-100`).",
                "",
            ]
        )

    lines.extend(["## 5. Pass Execution Ledger (Passes 1–8)", ""])
    for pr in bundle.pass_ledger:
        lines.append(
            f"- **Pass {pr.pass_number} ({pr.pass_name})** — `{pr.status}`: {pr.implemented_scope_summary} "
            + (f"*(Deferred: {pr.deferred_scope_summary})*" if pr.deferred_scope_summary else "")
        )

    return "\n".join(lines) + "\n"
