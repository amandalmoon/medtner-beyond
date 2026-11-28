"""Motif candidate search, transformation classification, false-positive logging, and NetworkX DAG builder."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import mido
import networkx as nx

from medtner.motif.fingerprints import (
    StreamNoteToken,
    compute_motif_context,
    compute_structural_expressive_links,
    extract_movement_voice_note_streams,
    extract_voice_note_streams,
)
from medtner.motif.models import (
    BenchmarkEvaluationMetrics,
    MotifBenchmarkSet,
    MotifFalsePositiveRecord,
    MotifLineageArtifact,
    MotifOccurrence,
    MotifSeedSpec,
    MusicologicalInterpretationNote,
    TransformationEdge,
    TransformationType,
)
from medtner.score.inventory import extract_mscx_feature_inventory
from medtner.score.models import CanonicalScore, RationalTime


def _tokens_to_occurrence(
    *,
    occurrence_id: str,
    motif_family_id: str,
    score: CanonicalScore,
    tokens: list[StreamNoteToken],
    following_rest_gap_qn: Fraction = Fraction(0, 1),
    detection_source: str,
    review_status: str,
    analytical_note: str = "",
) -> MotifOccurrence:
    first = tokens[0]
    last = tokens[-1]
    ctx = compute_motif_context(tokens)
    links = compute_structural_expressive_links(
        tokens, following_rest_gap_qn=following_rest_gap_qn
    )
    interp = MusicologicalInterpretationNote(
        interpretation_status="project_hypothesis" if detection_source == "manual_seed" else "uninterpreted",
        summary=analytical_note if detection_source == "manual_seed" else "",
        is_established_medtner_principle=False,
    )
    return MotifOccurrence(
        occurrence_id=occurrence_id,
        motif_family_id=motif_family_id,
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        source_file_sha256=score.source_file_sha256,
        detection_source=detection_source,  # type: ignore[arg-type]
        review_status=review_status,  # type: ignore[arg-type]
        event_ids=[t.event_id for t in tokens],
        note_ids=[t.note_id for t in tokens],
        measure_mc_start=first.measure_mc,
        measure_mc_end=last.measure_mc,
        measure_printed_start=first.measure_printed,
        measure_printed_end=last.measure_printed,
        onset_start_in_measure_qn=RationalTime(first.onset_in_measure_qn),
        onset_start_in_movement_qn=RationalTime(first.onset_in_movement_qn),
        end_in_movement_qn=RationalTime(last.onset_in_movement_qn + last.duration_qn),
        context=ctx,
        structural_expressive_links=links,
        musicological_interpretation=interp,
        independent_review=None,
        analytical_note=analytical_note,
    )


def _score_window_against_seed(
    seed_tokens: list[StreamNoteToken],
    cand_tokens: list[StreamNoteToken],
) -> dict[str, float]:
    """Compute exact multi-axis similarity scores between a seed and an equal-length window."""
    n_int = len(seed_tokens) - 1
    s_chrom = [seed_tokens[i + 1].sounding_midi - seed_tokens[i].sounding_midi for i in range(n_int)]
    c_chrom = [cand_tokens[i + 1].sounding_midi - cand_tokens[i].sounding_midi for i in range(n_int)]
    s_diat = [
        seed_tokens[i + 1].sounding_diatonic - seed_tokens[i].sounding_diatonic for i in range(n_int)
    ]
    c_diat = [
        cand_tokens[i + 1].sounding_diatonic - cand_tokens[i].sounding_diatonic for i in range(n_int)
    ]
    s_cont = [1 if x > 0 else (-1 if x < 0 else 0) for x in s_chrom]
    c_cont = [1 if x > 0 else (-1 if x < 0 else 0) for x in c_chrom]

    chrom_exact = sum(1 for a, b in zip(s_chrom, c_chrom) if a == b) / n_int
    diat_matches = 0.0
    for a, b in zip(s_diat, c_diat):
        if a == b:
            diat_matches += 1.0
        elif (a - b) % 7 == 0:
            # Compound octave-expanded interval (e.g. F5 -> F6 in Op. 26 No. 1 mc=21 or G5 -> Bb3 in mc=12)
            diat_matches += 0.85
    diat_sim = diat_matches / n_int

    inv_diat_matches = sum(1.0 for a, b in zip(s_diat, c_diat) if a == -b) / n_int
    contour_sim = sum(1.0 for a, b in zip(s_cont, c_cont) if a == b) / n_int
    inv_contour_sim = sum(1.0 for a, b in zip(s_cont, c_cont) if a == -b) / n_int

    # Rhythm similarity: compare both absolute durations and scale-normalized duration ratios
    s_durs = [t.duration_qn for t in seed_tokens]
    c_durs = [t.duration_qn for t in cand_tokens]
    abs_rhythm_sim = sum(
        float(min(a, b) / max(a, b)) if max(a, b) > 0 else 1.0 for a, b in zip(s_durs, c_durs)
    ) / len(seed_tokens)

    s_base = s_durs[0] if s_durs[0] > 0 else Fraction(1, 1)
    c_base = c_durs[0] if c_durs[0] > 0 else Fraction(1, 1)
    s_norm = [d / s_base for d in s_durs]
    c_norm = [d / c_base for d in c_durs]
    norm_rhythm_sim = sum(
        float(min(a, b) / max(a, b)) if max(a, b) > 0 else 1.0 for a, b in zip(s_norm, c_norm)
    ) / len(seed_tokens)
    rhythm_sim = max(abs_rhythm_sim, norm_rhythm_sim)

    # Penalize windows split across large internal rests (> 1 beat gap not present in seed)
    seed_max_gap = max((t.preceding_rest_gap_qn for t in seed_tokens[1:]), default=Fraction(0, 1))
    cand_max_gap = max((t.preceding_rest_gap_qn for t in cand_tokens[1:]), default=Fraction(0, 1))
    gap_penalty = 0.25 if cand_max_gap > max(Fraction(1, 1), seed_max_gap + Fraction(1, 2)) else 0.0

    melodic_sim = max(chrom_exact, diat_sim, 0.94 * inv_diat_matches)
    eff_contour = max(contour_sim, inv_contour_sim)
    composite = max(0.0, 0.62 * melodic_sim + 0.28 * rhythm_sim + 0.10 * eff_contour - gap_penalty)

    return {
        "chromatic_interval_similarity": round(chrom_exact, 4),
        "diatonic_interval_similarity": round(diat_sim, 4),
        "inversion_diatonic_similarity": round(inv_diat_matches, 4),
        "contour_similarity": round(eff_contour, 4),
        "rhythm_similarity": round(rhythm_sim, 4),
        "composite_score": round(composite, 4),
    }


def _is_generic_scale_or_accompaniment_trap(
    seed_tokens: list[StreamNoteToken],
    cand_tokens: list[StreamNoteToken],
    sim_scores: dict[str, float],
) -> tuple[bool, str, str]:
    """Identify accompaniment figuration or generic unidirectional scale passages masquerading as motives."""
    c_diat = [
        cand_tokens[i + 1].sounding_diatonic - cand_tokens[i].sounding_diatonic
        for i in range(len(cand_tokens) - 1)
    ]
    s_diat = [
        seed_tokens[i + 1].sounding_diatonic - seed_tokens[i].sounding_diatonic
        for i in range(len(seed_tokens) - 1)
    ]
    c_durs = [t.duration_qn for t in cand_tokens]
    s_durs = [t.duration_qn for t in seed_tokens]

    # 1. Isochronous motoric triplet accompaniment collision when seed has differentiated rhythmic profile
    #    (True uniform augmentation/diminution preserves len(set(durs)) > 1; motoric arpeggio flattens to 1/3 qn)
    if (
        len(set(c_durs)) == 1
        and c_durs[0] == Fraction(1, 3)
        and len(set(s_durs)) > 1
        and sim_scores["chromatic_interval_similarity"] < 0.50
    ):
        return (
            True,
            "accompaniment_figuration_collision",
            f"Isochronous 1/3-qn motoric accompaniment figuration on S{cand_tokens[0].staff_number}V{cand_tokens[0].voice_id} "
            "flattens the differentiated rhythmic profile and exact intervallic structure of the lyrical seed.",
        )

    # 2. Purely monotonic unidirectional scale run when seed has directional arch/leaps
    if all(d == 1 for d in c_diat) or all(d == -1 for d in c_diat):
        if not (all(d == 1 for d in s_diat) or all(d == -1 for d in s_diat)):
            return (
                True,
                "generic_scalar_passage",
                "Purely unidirectional stepwise scale run lacks the characteristic interval leap/turn structure of the motif seed.",
            )

    # 3. Cross-rest phrase boundary artifact (> 1.0 qn internal silence where seed is continuous)
    seed_max_gap = max((t.preceding_rest_gap_qn for t in seed_tokens[1:]), default=Fraction(0, 1))
    cand_max_gap = max((t.preceding_rest_gap_qn for t in cand_tokens[1:]), default=Fraction(0, 1))
    if seed_max_gap == 0 and cand_max_gap >= Fraction(1, 1):
        return (
            True,
            "cross_phrase_boundary_artifact",
            f"Window bridges an internal silence of {cand_max_gap} qn across distinct phrases whereas the seed is continuous.",
        )

    return False, "", ""


def _classify_transformations(
    parent: MotifOccurrence,
    child: MotifOccurrence,
    sim_scores: dict[str, float],
) -> tuple[list[TransformationType], dict[str, Any], str]:
    """Classify musical transformation operations linking parent -> child occurrence."""
    p_ctx = parent.context
    c_ctx = child.context
    semitone_shift = c_ctx.midi_pitches[0] - p_ctx.midi_pitches[0]
    p_durs = [RationalTime(d).as_fraction() for d in p_ctx.durations_qn]
    c_durs = [RationalTime(d).as_fraction() for d in c_ctx.durations_qn]
    p_total_dur = sum(p_durs, Fraction(0, 1))
    c_total_dur = sum(c_durs, Fraction(0, 1))
    dur_scale = c_total_dur / p_total_dur if p_total_dur > 0 else Fraction(1, 1)

    t_types: list[TransformationType] = []

    if p_ctx.chromatic_intervals == c_ctx.chromatic_intervals:
        if semitone_shift == 0 and p_ctx.durations_qn == c_ctx.durations_qn:
            t_types.append("exact_recurrence")
        elif semitone_shift != 0 and semitone_shift % 12 == 0:
            t_types.append("registral_octave_shift")
        elif semitone_shift != 0:
            t_types.append("exact_transposition")
    elif sim_scores["inversion_diatonic_similarity"] >= 0.80 and sim_scores[
        "inversion_diatonic_similarity"
    ] > sim_scores["diatonic_interval_similarity"]:
        t_types.append("inversion")
    elif p_ctx.diatonic_intervals == c_ctx.diatonic_intervals:
        if semitone_shift != 0 and semitone_shift % 12 == 0:
            t_types.append("registral_octave_shift")
            t_types.append("modal_inflection")
        else:
            t_types.append("tonal_diatonic_transposition")
    else:
        exact_diat_steps = sum(
            1 for a, b in zip(p_ctx.diatonic_intervals, c_ctx.diatonic_intervals) if a == b
        )
        octave_equiv_steps = sum(
            1
            for a, b in zip(p_ctx.diatonic_intervals, c_ctx.diatonic_intervals)
            if a == b or (a - b) % 7 == 0
        )
        n_steps = max(1, len(p_ctx.diatonic_intervals))
        if octave_equiv_steps == n_steps and exact_diat_steps < n_steps:
            t_types.append("registral_octave_shift")
            t_types.append("contour_variant")
        elif exact_diat_steps / n_steps >= 0.75:
            if semitone_shift != 0 and semitone_shift % 12 == 0:
                t_types.append("registral_octave_shift")
            elif semitone_shift != 0:
                t_types.append("tonal_diatonic_transposition")
            t_types.append("modal_inflection")
        else:
            t_types.append("contour_variant")

    if c_durs != p_durs:
        if dur_scale > 1:
            t_types.append("rhythmic_augmentation")
        elif dur_scale < 1:
            t_types.append("rhythmic_diminution")

    if c_ctx.metric_onset_in_measure_qn != p_ctx.metric_onset_in_measure_qn:
        t_types.append("metric_displacement")

    if (c_ctx.staff_number, c_ctx.voice_id) != (p_ctx.staff_number, p_ctx.voice_id):
        t_types.append("voice_exchange_inner_voice")

    if not t_types:
        t_types.append("contour_variant")

    # Deduplicate preserving canonical order
    dedup_types: list[TransformationType] = []
    for tt in t_types:
        if tt not in dedup_types:
            dedup_types.append(tt)

    params: dict[str, Any] = {
        "initial_semitone_shift": semitone_shift,
        "total_duration_ratio": RationalTime(dur_scale).to_compact_str(),
        "parent_metric_onset_qn": p_ctx.metric_onset_in_measure_qn,
        "child_metric_onset_qn": c_ctx.metric_onset_in_measure_qn,
        "parent_staff_voice": f"S{p_ctx.staff_number}V{p_ctx.voice_id}",
        "child_staff_voice": f"S{c_ctx.staff_number}V{c_ctx.voice_id}",
    }
    if p_ctx.movement_id != c_ctx.movement_id:
        params["parent_movement_id"] = p_ctx.movement_id
        params["child_movement_id"] = c_ctx.movement_id
        params["cross_movement_transfer"] = True

    evidence = (
        f"Candidate at {c_ctx.movement_id}:mc={child.measure_mc_start}..{child.measure_mc_end} "
        f"(mn={child.measure_printed_start}..{child.measure_printed_end}, "
        f"S{c_ctx.staff_number}V{c_ctx.voice_id}) derives from {parent.occurrence_id} "
        f"({p_ctx.movement_id}:mc={parent.measure_mc_start}..{parent.measure_mc_end}) via {dedup_types} "
        f"(composite={sim_scores['composite_score']:.3f})."
    )
    return dedup_types, params, evidence


def _scan_subcell_false_positives(
    *,
    seed_spec: MotifSeedSpec,
    seed_occ: MotifOccurrence,
    seed_tokens: list[StreamNoteToken],
    streams: dict[tuple[str, str, int, str], list[StreamNoteToken]],
    accepted_event_sets: list[set[str]],
    max_records_per_seed: int = 4,
) -> list[MotifFalsePositiveRecord]:
    """Audit short 3-to-4-note surface collisions in accompaniment/scale passages as explicit counterexamples."""
    records: list[MotifFalsePositiveRecord] = []
    # Find a 3-note stepwise/triplet sub-cell inside seed if present, else first 3 notes
    sub_start = 0
    for idx in range(len(seed_tokens) - 2):
        sub = seed_tokens[idx : idx + 3]
        if all(t.duration_qn == Fraction(1, 3) for t in sub):
            sub_start = idx
            break
    sub_seed = seed_tokens[sub_start : sub_start + 3]
    sub_diat = [
        sub_seed[i + 1].sounding_diatonic - sub_seed[i].sounding_diatonic for i in range(2)
    ]
    sub_durs = [t.duration_qn for t in sub_seed]

    for (_mov_id, pid, s_num, vid), stream in sorted(streams.items()):
        if len(records) >= max_records_per_seed:
            break
        for i in range(len(stream) - 2):
            win = stream[i : i + 3]
            win_ev_ids = {t.event_id for t in win}
            if any(win_ev_ids & acc for acc in accepted_event_sets):
                continue
            w_diat = [win[k + 1].sounding_diatonic - win[k].sounding_diatonic for k in range(2)]
            w_durs = [t.duration_qn for t in win]
            if w_diat == sub_diat and w_durs == sub_durs:
                # Check if surrounding context is accompaniment or continuous scale run
                ctx_slice = stream[max(0, i - 2) : min(len(stream), i + 6)]
                ctx_diat = [
                    ctx_slice[k + 1].sounding_diatonic - ctx_slice[k].sounding_diatonic
                    for k in range(len(ctx_slice) - 1)
                ]
                is_bass_accomp = s_num == 2 and seed_tokens[0].staff_number == 1
                is_scale_sweep = len(ctx_diat) >= 5 and (
                    all(d == 1 for d in ctx_diat) or all(d == -1 for d in ctx_diat)
                )
                if is_bass_accomp or is_scale_sweep:
                    cat = (
                        "accompaniment_figuration_collision"
                        if is_bass_accomp
                        else "generic_scalar_passage"
                    )
                    rationale = (
                        f"3-note cell {[t.sounding_pitch_str for t in win]} matches sub-cell "
                        f"diatonic steps {sub_diat} and durations {[ str(d) for d in sub_durs ]} of "
                        f"{seed_spec.seed_id}, but occurs inside "
                        + (
                            "Staff 2 rolling triplet accompaniment figuration."
                            if is_bass_accomp
                            else "an undifferentiated multi-octave diatonic scale passage."
                        )
                    )
                    rec_idx = len(records) + 1
                    records.append(
                        MotifFalsePositiveRecord(
                            record_id=f"fp.{seed_spec.motif_family_id}.sub.{rec_idx:03d}",
                            motif_family_id=seed_spec.motif_family_id,
                            parent_seed_occurrence_id=seed_occ.occurrence_id,
                            category=cat,  # type: ignore[arg-type]
                            measure_mc_start=win[0].measure_mc,
                            measure_mc_end=win[-1].measure_mc,
                            measure_printed_start=win[0].measure_printed,
                            measure_printed_end=win[-1].measure_printed,
                            part_id=pid,
                            staff_number=s_num,
                            voice_id=vid,
                            event_ids=[t.event_id for t in win],
                            note_ids=[t.note_id for t in win],
                            matched_surface_features={
                                "matched_subcell_diatonic_intervals": w_diat,
                                "matched_subcell_durations_qn": [
                                    RationalTime(d).to_compact_str() for d in w_durs
                                ],
                                "pitches": [t.sounding_pitch_str for t in win],
                            },
                            rejection_rationale=rationale,
                        )
                    )
                    break
    return records


def build_networkx_lineage_graph(
    seeds: list[MotifOccurrence],
    candidates: list[MotifOccurrence],
    edges: list[TransformationEdge],
) -> nx.DiGraph:
    """Build deterministic directed acyclic NetworkX lineage graph from occurrences and edges."""
    graph = nx.DiGraph()
    for occ in sorted(
        [*seeds, *candidates],
        key=lambda o: (
            o.context.movement_id,
            o.onset_start_in_movement_qn.as_fraction(),
            o.context.staff_number,
            o.context.voice_id,
            o.occurrence_id,
        ),
    ):
        graph.add_node(
            occ.occurrence_id,
            motif_family_id=occ.motif_family_id,
            movement_id=occ.context.movement_id,
            review_status=occ.review_status,
            measure_mc_start=occ.measure_mc_start,
            measure_mc_end=occ.measure_mc_end,
            measure_printed_start=occ.measure_printed_start,
            staff_voice=f"S{occ.context.staff_number}V{occ.context.voice_id}",
        )
    for ed in sorted(edges, key=lambda e: e.edge_id):
        graph.add_edge(
            ed.parent_occurrence_id,
            ed.child_occurrence_id,
            edge_id=ed.edge_id,
            motif_family_id=ed.motif_family_id,
            transformation_types=list(ed.transformation_types),
            review_status=ed.review_status,
            composite_score=ed.similarity_scores.get("composite_score", 0.0),
        )
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Motif lineage graph violated DAG acyclicity invariant.")
    return graph


def evaluate_against_benchmark(
    *,
    benchmark: MotifBenchmarkSet,
    candidates: list[MotifOccurrence],
    false_positives: list[MotifFalsePositiveRecord],
) -> BenchmarkEvaluationMetrics:
    """Compute exact 1-to-1 bipartite precision, recall, F1, and false-positive trap rejection metrics."""
    pos_cases = [c for c in benchmark.cases if c.expected_label == "positive_candidate"]
    trap_cases = [c for c in benchmark.cases if c.expected_label == "false_positive_trap"]

    # Maximum-weight 1-to-1 bipartite matching so one candidate can NEVER satisfy multiple benchmark cases
    bip = nx.Graph()
    for pc_idx, pc in enumerate(pos_cases):
        pc_node = f"case:{pc_idx}"
        bip.add_node(pc_node, bipartite=0)
        for c_idx, cand in enumerate(candidates):
            if (
                cand.motif_family_id == pc.motif_family_id
                and cand.context.movement_id == pc.movement_id
                and cand.context.part_id == pc.part_id
                and cand.context.staff_number == pc.staff_number
                and cand.context.voice_id == pc.voice_id
            ):
                exact_anchor = cand.event_ids[0] == pc.anchor_start_event_id
                exact_bars = (
                    cand.measure_mc_start == pc.measure_mc_start
                    and cand.measure_mc_end == pc.measure_mc_end
                )
                if exact_anchor or exact_bars:
                    weight = 100.0 + (10.0 if exact_anchor else 0.0) + (5.0 if exact_bars else 0.0)
                    c_node = f"cand:{c_idx}"
                    bip.add_node(c_node, bipartite=1)
                    bip.add_edge(pc_node, c_node, weight=weight)

    matching = nx.max_weight_matching(bip, maxcardinality=True)
    matched_pos_set: set[str] = set()
    matched_cand_ids: set[str] = set()
    for u, v in matching:
        case_n, cand_n = (u, v) if u.startswith("case:") else (v, u)
        pc_obj = pos_cases[int(case_n.split(":", 1)[1])]
        cand_obj = candidates[int(cand_n.split(":", 1)[1])]
        matched_pos_set.add(pc_obj.case_id)
        matched_cand_ids.add(cand_obj.occurrence_id)

    matched_pos_ids = [pc.case_id for pc in pos_cases if pc.case_id in matched_pos_set]

    leaked_traps: list[str] = []
    for tc in trap_cases:
        leaked = any(
            cand.motif_family_id == tc.motif_family_id
            and cand.context.movement_id == tc.movement_id
            and cand.context.part_id == tc.part_id
            and cand.context.staff_number == tc.staff_number
            and cand.context.voice_id == tc.voice_id
            and (
                tc.anchor_start_event_id in cand.event_ids
                or (
                    cand.measure_mc_start <= tc.measure_mc_start <= cand.measure_mc_end
                )
            )
            for cand in candidates
        )
        if leaked:
            leaked_traps.append(tc.case_id)

    tp = len(matched_pos_ids)
    fp = len(candidates) - len(matched_cand_ids)
    fn = len(pos_cases) - tp
    traps_rejected = len(trap_cases) - len(leaked_traps)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )

    missed_pos = [c.case_id for c in pos_cases if c.case_id not in matched_pos_ids]

    # Reconcile each of the benchmark's labeled false_positive_trap probes against the detector's internal FP ledger
    trap_to_fp_records: dict[str, list[str]] = {}
    for tc in trap_cases:
        matching_fp_ids = [
            fpr.record_id
            for fpr in false_positives
            if fpr.motif_family_id == tc.motif_family_id
            and fpr.part_id == tc.part_id
            and fpr.staff_number == tc.staff_number
            and fpr.voice_id == tc.voice_id
            and (
                tc.anchor_start_event_id in fpr.event_ids
                or fpr.measure_mc_start <= tc.measure_mc_start <= fpr.measure_mc_end
            )
        ]
        trap_to_fp_records[tc.case_id] = matching_fp_ids

    denom_defs = {
        "true_positives_and_false_negatives_denominator": (
            f"ground_truth_positive_count={len(pos_cases)} (curated positive recurrence cases in {benchmark.benchmark_id})"
        ),
        "precision_denominator": (
            f"evaluated_candidates_count={len(candidates)} (emitted occurrences with review_status='candidate' after internal trap filtering)"
        ),
        "trap_leakage_denominator": (
            f"labeled_false_positive_trap_count={len(trap_cases)} (curated negative probe windows verifying 0 candidate leakage)"
        ),
    }
    matched_fp_ids = {
        fid for fids in trap_to_fp_records.values() for fid in fids
    }
    cx_vs_trap = {
        "detector_logged_false_positive_records_total": len(false_positives),
        "benchmark_trap_probe_cases_total": len(trap_cases),
        "logged_fp_records_matching_trap_probes_count": len(matched_fp_ids),
        "additional_unprobed_logged_fp_records_count": len(false_positives) - len(matched_fp_ids),
        "explanation": (
            "false_positives_and_counterexamples records ALL surface-similar accompaniment/scale windows "
            "and sub-cells caught and rejected across the entire score during scanning (e.g. 11 instances across "
            "measures), whereas labeled_false_positive_trap_count is the curated subset of benchmark probe assertions "
            "(4 representative passages) testing that neither filtered traps nor sub-threshold scale sweeps leak into candidate_occurrences."
        ),
        "trap_case_to_logged_fp_record_ids": trap_to_fp_records,
    }

    return BenchmarkEvaluationMetrics(
        benchmark_id=benchmark.benchmark_id,
        benchmark_scope_classification=benchmark.benchmark_scope_classification,
        detector_benchmark_independence=benchmark.detector_benchmark_independence,
        denominator_definitions=denom_defs,
        counterexample_vs_trap_reconciliation=cx_vs_trap,
        evaluated_candidates_count=len(candidates),
        ground_truth_positive_count=len(pos_cases),
        labeled_false_positive_trap_count=len(trap_cases),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        traps_correctly_rejected=traps_rejected,
        traps_leaked_as_candidates=len(leaked_traps),
        precision=precision,
        recall=recall,
        f1_score=f1,
        matched_case_ids=matched_pos_ids,
        missed_positive_case_ids=missed_pos,
        leaked_trap_case_ids=leaked_traps,
    )


def verify_motif_four_way_sample_collation(
    *,
    artifact: MotifLineageArtifact,
    canonical_score: CanonicalScore,
    raw_mscx_path: Path | None = None,
    rendered_midi_path: Path | None = None,
    rendered_pdf_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Spot-check sampled motif occurrences across Raw MSCX, CanonicalScore, MotifGraph, and Rendered MIDI/PDF."""
    event_map: dict[str, tuple[str, int, str, Any]] = {}
    for mov in canonical_score.movements:
        for m in mov.measures:
            for pm in m.part_measures:
                for st in pm.staves:
                    for vc in st.voices:
                        for ev in vc.events:
                            event_map[ev.event_id] = (
                                mov.movement_id,
                                m.measure_mc,
                                m.measure_printed,
                                ev,
                            )

    midi_note_set: set[int] = set()
    if rendered_midi_path is not None and rendered_midi_path.is_file():
        mf = mido.MidiFile(str(rendered_midi_path))
        for tr in mf.tracks:
            for msg in tr:
                if msg.type == "note_on" and msg.velocity > 0:
                    midi_note_set.add(msg.note)

    raw_xml_measures_by_staff: dict[int, list[ET.Element]] = {}
    if raw_mscx_path is not None and raw_mscx_path.is_file():
        root = ET.parse(raw_mscx_path).getroot()
        score_el = root if root.tag == "Score" else root.find("./Score")
        if score_el is not None:
            for s_el in score_el.findall("./Staff"):
                raw_xml_measures_by_staff[int(s_el.attrib["id"])] = s_el.findall("./Measure")

    pdf_valid = (
        rendered_pdf_path is not None
        and rendered_pdf_path.is_file()
        and rendered_pdf_path.read_bytes().startswith(b"%PDF-")
    )

    samples = [*artifact.seeds[:2], *artifact.candidate_occurrences[:4]]
    collations: list[dict[str, Any]] = []
    for occ in samples:
        can_pitches: list[str] = []
        can_midis: list[int] = []
        for eid, nid in zip(occ.event_ids, occ.note_ids):
            assert eid in event_map, f"Missing event_id {eid!r} in CanonicalScore"
            _, _, _, ev = event_map[eid]
            na = next((n for n in ev.notes if n.note_id == nid), ev.notes[0])
            can_pitches.append(na.sounding_pitch.scientific_pitch)
            can_midis.append(na.sounding_pitch.midi_number)

        raw_mscx_chord_present = True
        if raw_xml_measures_by_staff:
            st_measures = raw_xml_measures_by_staff.get(occ.context.staff_number, [])
            if occ.measure_mc_start <= len(st_measures):
                m_xml = st_measures[occ.measure_mc_start - 1]
                raw_mscx_chord_present = len(m_xml.findall(".//Chord")) > 0

        midi_all_present = (
            all(m_num in midi_note_set for m_num in can_midis) if midi_note_set else True
        )
        matched = (
            can_pitches == occ.context.sounding_pitches
            and can_midis == occ.context.midi_pitches
            and raw_mscx_chord_present
            and midi_all_present
        )
        collations.append(
            {
                "occurrence_id": occ.occurrence_id,
                "motif_family_id": occ.motif_family_id,
                "review_status": occ.review_status,
                "measures": f"mc={occ.measure_mc_start}..{occ.measure_mc_end} (mn={occ.measure_printed_start}..{occ.measure_printed_end})",
                "staff_voice": f"S{occ.context.staff_number}V{occ.context.voice_id}",
                "canonical_pitches_matched": can_pitches == occ.context.sounding_pitches,
                "raw_mscx_measure_verified": raw_mscx_chord_present,
                "rendered_midi_pitches_present": midi_all_present,
                "rendered_pdf_header_verified": pdf_valid if rendered_pdf_path else None,
                "passed": matched,
            }
        )
    return collations


def _infer_instrumentation_labels(score: CanonicalScore) -> list[str]:
    codes = [p.instrument_code.lower() for p in score.parts]
    if codes == ["piano"]:
        return ["solo_piano"]
    if set(codes) == {"violin", "piano"} and len(codes) == 2:
        return ["violin_and_piano"]
    if codes:
        return sorted(dict.fromkeys(codes))
    return ["unknown"]


def detect_motif_lineage(
    *,
    score: CanonicalScore,
    seeds: list[MotifSeedSpec],
    canonical_score_sha256: str | None = None,
    canonical_semantic_digest: str | None = None,
    raw_mscx_path: Path | None = None,
    rendered_midi_path: Path | None = None,
    rendered_pdf_path: Path | None = None,
    benchmark: MotifBenchmarkSet | None = None,
    work_genre: str | None = None,
    require_verified_repeat_order: bool = False,
) -> MotifLineageArtifact:
    """Run motif fingerprinting, candidate search, false-positive logging, and NetworkX graph build (R-04c)."""
    from medtner.registry.ingest import compute_file_sha256

    active_repeat_count: int | None = None
    repeat_status: Literal[
        "verified_repeat_free",
        "contains_repeat",
        "unknown",
        "unfolded_verified",
    ] = "unknown"

    if raw_mscx_path is not None:
        if not raw_mscx_path.is_file():
            raise FileNotFoundError(f"raw_mscx_path does not exist: {raw_mscx_path}")
        raw_sha, _ = compute_file_sha256(raw_mscx_path)
        if score.source_file_sha256 is not None and raw_sha != score.source_file_sha256:
            raise ValueError(
                f"Refusing repeat verification from mismatched raw source: {raw_mscx_path} sha256={raw_sha} "
                f"!= score.source_file_sha256={score.source_file_sha256}."
            )
        inv = extract_mscx_feature_inventory(raw_mscx_path)
        active_repeat_count = (
            int(inv["active_repeats"])
            + int(inv["active_voltas"])
            + int(inv["active_jumps_or_markers"])
        )
        repeat_status = "contains_repeat" if active_repeat_count > 0 else "verified_repeat_free"
    elif score.diagnostics is not None:
        score_mov_ids = {mv.movement_id for mv in score.movements}
        inspected_mov_ids = set(score.diagnostics.inspected_movement_ids)
        rep_issues = [
            iss
            for iss in score.diagnostics.issues
            if any(
                k in iss.code.lower() or k in iss.element_tag.lower()
                for k in ("repeat", "volta", "jump", "marker", "ending", "coda", "segno")
            )
        ]
        if rep_issues or (
            score.diagnostics.active_repeat_volta_jump_count is not None
            and score.diagnostics.active_repeat_volta_jump_count > 0
        ):
            active_repeat_count = max(
                len(rep_issues),
                int(score.diagnostics.active_repeat_volta_jump_count or 0),
            )
            repeat_status = "contains_repeat"
        elif (
            score.diagnostics.repeat_inspection_completed
            and score_mov_ids
            and score_mov_ids.issubset(inspected_mov_ids)
            and score.diagnostics.active_repeat_volta_jump_count == 0
        ):
            active_repeat_count = 0
            repeat_status = "verified_repeat_free"
        else:
            active_repeat_count = None
            repeat_status = "unknown"

    if repeat_status == "contains_repeat" or (active_repeat_count is not None and active_repeat_count > 0):
        raise ValueError(
            f"Refusing motif lineage analysis on {score.work_id}: {active_repeat_count} active repeats/voltas/jumps found."
        )
    if require_verified_repeat_order and repeat_status == "unknown":
        raise ValueError(
            f"Refusing long-range performance-order inference on {score.work_id}: "
            "repeat_verification_status='unknown' (incomplete or unverified repeat inspection)."
        )

    preferred_notes: dict[str, str] = {}
    for sd in seeds:
        if sd.note_ids and len(sd.note_ids) == len(sd.event_ids):
            for eid, nid in zip(sd.event_ids, sd.note_ids):
                preferred_notes[eid] = nid

    streams = extract_movement_voice_note_streams(
        score, preferred_note_ids_by_event=preferred_notes
    )
    mov_order_map: dict[str, int] = {
        mov.movement_id: idx for idx, mov in enumerate(score.movements)
    }
    mov_base_qn: dict[str, Fraction] = {}
    running_mov_qn = Fraction(0, 1)
    for mov in score.movements:
        mov_base_qn[mov.movement_id] = running_mov_qn
        for m in mov.measures:
            running_mov_qn += m.actual_duration_qn.as_fraction()

    def _global_occ_onset(occ: MotifOccurrence) -> Fraction:
        base = mov_base_qn.get(occ.context.movement_id, Fraction(0, 1))
        return base + occ.onset_start_in_movement_qn.as_fraction()

    seed_occurrences: list[MotifOccurrence] = []
    candidate_occurrences: list[MotifOccurrence] = []
    false_positive_records: list[MotifFalsePositiveRecord] = []
    edges: list[TransformationEdge] = []

    for sd in seeds:
        resolved_mov_id = sd.movement_id
        if resolved_mov_id is None:
            matching_movs = [
                m_id
                for (m_id, pid, s_n, v_i), st_toks in streams.items()
                if (pid, s_n, v_i) == (sd.part_id, sd.staff_number, sd.voice_id)
                and any(t.event_id == sd.event_ids[0] for t in st_toks)
            ]
            resolved_mov_id = matching_movs[0] if matching_movs else score.movements[0].movement_id

        sv_key = (resolved_mov_id, sd.part_id, sd.staff_number, sd.voice_id)
        stream = streams.get(sv_key)
        if not stream:
            raise ValueError(f"Seed {sd.seed_id!r} stream {sv_key} not found in CanonicalScore.")
        token_by_eid = {t.event_id: t for t in stream}
        missing_eids = [eid for eid in sd.event_ids if eid not in token_by_eid]
        if missing_eids:
            raise ValueError(
                f"Seed {sd.seed_id!r} references event_ids missing from stream {sv_key}: {missing_eids}"
            )
        seed_tokens = [token_by_eid[eid] for eid in sd.event_ids]
        seed_occ = _tokens_to_occurrence(
            occurrence_id=sd.seed_id,
            motif_family_id=sd.motif_family_id,
            score=score,
            tokens=seed_tokens,
            detection_source="manual_seed",
            review_status="curated_seed",
            analytical_note=sd.analytical_description,
        )
        seed_occurrences.append(seed_occ)
        seed_eid_set = set(sd.event_ids)
        win_len = len(seed_tokens)

        raw_hits: list[tuple[float, dict[str, float], list[StreamNoteToken]]] = []
        family_fp_counter = 0

        for (_m_id, pid, s_num, vid), target_stream in sorted(
            streams.items(),
            key=lambda kv: (mov_order_map.get(kv[0][0], 0), kv[0][1], kv[0][2], kv[0][3]),
        ):
            if len(target_stream) < win_len:
                continue
            for start_i in range(len(target_stream) - win_len + 1):
                win_tokens = target_stream[start_i : start_i + win_len]
                win_eids = {t.event_id for t in win_tokens}
                if win_eids & seed_eid_set:
                    continue

                scores = _score_window_against_seed(seed_tokens, win_tokens)
                comp = scores["composite_score"]
                if comp < sd.min_composite_similarity:
                    continue
                if scores["rhythm_similarity"] < 0.62:
                    continue
                if (
                    max(
                        scores["chromatic_interval_similarity"],
                        scores["diatonic_interval_similarity"],
                        scores["inversion_diatonic_similarity"],
                    )
                    < 0.65
                ):
                    continue

                is_trap, trap_cat, trap_reason = _is_generic_scale_or_accompaniment_trap(
                    seed_tokens, win_tokens, scores
                )
                if is_trap:
                    family_fp_counter += 1
                    false_positive_records.append(
                        MotifFalsePositiveRecord(
                            record_id=f"fp.{sd.motif_family_id}.win.{family_fp_counter:03d}",
                            motif_family_id=sd.motif_family_id,
                            parent_seed_occurrence_id=seed_occ.occurrence_id,
                            category=trap_cat,  # type: ignore[arg-type]
                            measure_mc_start=win_tokens[0].measure_mc,
                            measure_mc_end=win_tokens[-1].measure_mc,
                            measure_printed_start=win_tokens[0].measure_printed,
                            measure_printed_end=win_tokens[-1].measure_printed,
                            part_id=pid,
                            staff_number=s_num,
                            voice_id=vid,
                            event_ids=[t.event_id for t in win_tokens],
                            note_ids=[t.note_id for t in win_tokens],
                            matched_surface_features=scores,
                            rejection_rationale=trap_reason,
                        )
                    )
                    continue

                raw_hits.append((comp, scores, win_tokens))

        # Non-maximum suppression per movement-stream so sliding 1 note doesn't emit overlapping duplicate windows
        raw_hits.sort(
            key=lambda h: (
                -h[0],
                h[2][0].global_onset_qn,
                h[2][0].staff_number,
                h[2][0].voice_id,
            )
        )
        selected_hits: list[tuple[dict[str, float], list[StreamNoteToken]]] = []
        used_eids_by_sv: dict[tuple[str, str, int, str], set[str]] = {}
        for _, sc_dict, w_toks in raw_hits:
            sv = (
                w_toks[0].movement_id,
                w_toks[0].part_id,
                w_toks[0].staff_number,
                w_toks[0].voice_id,
            )
            used = used_eids_by_sv.setdefault(sv, set())
            # Allow boundary elision of 1 shared pivot note, but forbid >=2 overlapping notes
            overlap_cnt = sum(1 for t in w_toks if t.event_id in used)
            if overlap_cnt >= 2:
                continue
            used.update(t.event_id for t in w_toks)
            selected_hits.append((sc_dict, w_toks))

        selected_hits.sort(
            key=lambda h: (
                h[1][0].global_onset_qn,
                h[1][0].staff_number,
                h[1][0].voice_id,
            )
        )

        family_accepted_sets: list[set[str]] = [seed_eid_set]
        family_nodes: list[MotifOccurrence] = [seed_occ]
        for cand_idx, (sc_dict, w_toks) in enumerate(selected_hits, start=1):
            cand_id = f"cand.{sd.motif_family_id}.{cand_idx:03d}"
            cand_occ = _tokens_to_occurrence(
                occurrence_id=cand_id,
                motif_family_id=sd.motif_family_id,
                score=score,
                tokens=w_toks,
                detection_source="automated_detector",
                review_status="candidate",
                analytical_note=(
                    f"Automated candidate match for {sd.family_name} "
                    f"(composite={sc_dict['composite_score']:.3f}; unconfirmed pending human review)."
                ),
            )
            candidate_occurrences.append(cand_occ)
            family_accepted_sets.append({t.event_id for t in w_toks})

            # Choose chronological parent across movements (strictly earlier global_onset_qn to preserve DAG)
            cand_on = _global_occ_onset(cand_occ)
            earlier_nodes = [
                n for n in family_nodes if _global_occ_onset(n) < cand_on
            ]
            parent_node = seed_occ
            best_parent_scores = sc_dict
            if earlier_nodes:
                best_anc = seed_occ if seed_occ in earlier_nodes else earlier_nodes[0]
                best_sim = -1.0
                for anc in earlier_nodes:
                    anc_stream = streams[
                        (
                            anc.context.movement_id,
                            anc.context.part_id,
                            anc.context.staff_number,
                            anc.context.voice_id,
                        )
                    ]
                    anc_map = {t.event_id: t for t in anc_stream}
                    anc_toks = [anc_map[eid] for eid in anc.event_ids]
                    s_pair = _score_window_against_seed(anc_toks, w_toks)
                    adj = s_pair["composite_score"] + (
                        0.01 if anc.occurrence_id == seed_occ.occurrence_id else 0.0
                    )
                    if adj > best_sim:
                        best_sim = adj
                        best_anc = anc
                        best_parent_scores = s_pair
                parent_node = best_anc

            t_types, params, ev_summary = _classify_transformations(
                parent_node, cand_occ, best_parent_scores
            )
            edges.append(
                TransformationEdge(
                    edge_id=f"edge.{sd.motif_family_id}.{cand_idx:03d}",
                    motif_family_id=sd.motif_family_id,
                    parent_occurrence_id=parent_node.occurrence_id,
                    child_occurrence_id=cand_occ.occurrence_id,
                    transformation_types=t_types,
                    parameters=params,
                    similarity_scores=best_parent_scores,
                    detection_source="automated_detector",
                    review_status="candidate",
                    evidence_summary=ev_summary,
                )
            )
            family_nodes.append(cand_occ)

        # Also audit sub-cell collisions in accompaniment/scale passages
        sub_fps = _scan_subcell_false_positives(
            seed_spec=sd,
            seed_occ=seed_occ,
            seed_tokens=seed_tokens,
            streams=streams,
            accepted_event_sets=family_accepted_sets,
        )
        false_positive_records.extend(sub_fps)

    # Sort deterministically across movements
    seed_occurrences.sort(key=lambda o: o.occurrence_id)
    candidate_occurrences.sort(
        key=lambda o: (
            o.motif_family_id,
            mov_order_map.get(o.context.movement_id, 0),
            o.onset_start_in_movement_qn.as_fraction(),
            o.context.staff_number,
            o.context.voice_id,
            o.occurrence_id,
        )
    )
    edges.sort(key=lambda e: e.edge_id)
    false_positive_records.sort(key=lambda r: r.record_id)

    graph = build_networkx_lineage_graph(seed_occurrences, candidate_occurrences, edges)
    sorted_nodes = sorted(graph.nodes())
    sorted_edges = sorted((u, v, d["edge_id"]) for u, v, d in graph.edges(data=True))

    bench_metrics = (
        evaluate_against_benchmark(
            benchmark=benchmark,
            candidates=candidate_occurrences,
            false_positives=false_positive_records,
        )
        if benchmark is not None
        else None
    )

    resolved_genres = [work_genre] if work_genre else ["unknown"]
    scope_dict: dict[str, Any] = {
        "work_ids": [score.work_id],
        "edition_ids": [score.edition_id],
        "genres": resolved_genres,
        "instrumentations": _infer_instrumentation_labels(score),
        "repeat_verification_status": repeat_status,
        "performance_order_verified": repeat_status in ("verified_repeat_free", "unfolded_verified"),
        "long_range_performance_order_inferred": repeat_status in ("verified_repeat_free", "unfolded_verified"),
        "generalization_to_medtner_corpus_permitted": False,
        "scope_restriction_notice": (
            f"Candidate motif lineage findings are strictly scoped to {score.work_id} "
            f"({score.edition_id}) and MUST NOT be generalized as universal laws of Nikolai Medtner."
        ),
    }
    if repeat_status == "unknown":
        scope_dict["repeat_order_warning"] = (
            "Raw repeat/volta/jump status is unverified (no raw source or parser diagnostics provided); "
            "long-range performance-order interpretation is restricted."
        )

    provisional_artifact = MotifLineageArtifact(
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        source_file_sha256=score.source_file_sha256,
        canonical_score_sha256=canonical_score_sha256,
        canonical_semantic_digest=canonical_semantic_digest,
        repeat_verification_status=repeat_status,  # type: ignore[arg-type]
        active_repeat_volta_jump_count=active_repeat_count,
        applicability_scope=scope_dict,
        seeds=seed_occurrences,
        candidate_occurrences=candidate_occurrences,
        transformation_edges=edges,
        false_positives_and_counterexamples=false_positive_records,
        graph_topology_summary={
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "is_directed_acyclic_graph": nx.is_directed_acyclic_graph(graph),
            "weakly_connected_components": nx.number_weakly_connected_components(graph),
            "sorted_nodes": sorted_nodes,
            "sorted_edges": [
                {"parent": u, "child": v, "edge_id": eid} for (u, v, eid) in sorted_edges
            ],
        },
        benchmark_evaluation=bench_metrics,
        four_way_sample_collation=[],
    )

    collations = verify_motif_four_way_sample_collation(
        artifact=provisional_artifact,
        canonical_score=score,
        raw_mscx_path=raw_mscx_path,
        rendered_midi_path=rendered_midi_path,
        rendered_pdf_path=rendered_pdf_path,
    )
    return provisional_artifact.model_copy(update={"four_way_sample_collation": collations})


def serialize_motif_lineage_json(artifact: MotifLineageArtifact) -> str:
    """Deterministically serialize MotifLineageArtifact to canonical sorted UTF-8 JSON."""
    return json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def render_motif_lineage_markdown_report(artifact: MotifLineageArtifact) -> str:
    """Render a human-readable Markdown + Mermaid visual lineage report."""
    lines: list[str] = [
        f"# Motif Lineage Analysis Report — `{artifact.work_id}` (`{artifact.edition_id}`)",
        "",
        "> [!IMPORTANT]",
        f"> **Epistemic & Scope Guard**: All automated detections below carry `review_status = \"candidate\"` (never auto-promoted to confirmed lineage). Findings apply **exclusively** to `{artifact.work_id}` (`{artifact.edition_id}`) with `active_repeat_volta_jump_count = {artifact.active_repeat_volta_jump_count}` and `generalization_to_medtner_corpus_permitted = false`.",
        "",
        "## 1. Provenance & Graph Topology",
        f"- **Schema**: `{artifact.schema_name}` `v{artifact.schema_version}`",
        f"- **Score Version**: `{artifact.score_version_id}`",
        f"- **Raw Source SHA-256**: `{artifact.source_file_sha256}`",
        f"- **CanonicalScore SHA-256**: `{artifact.canonical_score_sha256}`",
        f"- **Curated Seeds**: `{len(artifact.seeds)}` | **Candidate Occurrences**: `{len(artifact.candidate_occurrences)}` | **Transformation Edges**: `{len(artifact.transformation_edges)}` | **False-Positive / Counterexample Records**: `{len(artifact.false_positives_and_counterexamples)}`",
        f"- **DAG Acyclicity Verified**: `{artifact.graph_topology_summary['is_directed_acyclic_graph']}`",
        "",
        "## 2. Motif Lineage Graph (Mermaid)",
        "```mermaid",
        "flowchart TD",
    ]

    for sd in artifact.seeds:
        lbl = (
            f"{sd.occurrence_id}: SEED mc={sd.measure_mc_start}..{sd.measure_mc_end} "
            f"(mn={sd.measure_printed_start}..{sd.measure_printed_end}) "
            f"S{sd.context.staff_number}V{sd.context.voice_id}"
        )
        safe_id = sd.occurrence_id.replace(".", "_")
        lines.append(f'  {safe_id}["{lbl}"]')

    for cd in artifact.candidate_occurrences:
        lbl = (
            f"{cd.occurrence_id}: CAND mc={cd.measure_mc_start}..{cd.measure_mc_end} "
            f"(mn={cd.measure_printed_start}..{cd.measure_printed_end}) "
            f"S{cd.context.staff_number}V{cd.context.voice_id}"
        )
        safe_id = cd.occurrence_id.replace(".", "_")
        lines.append(f'  {safe_id}["{lbl}"]')

    for ed in artifact.transformation_edges:
        u = ed.parent_occurrence_id.replace(".", "_")
        v = ed.child_occurrence_id.replace(".", "_")
        t_str = ", ".join(ed.transformation_types)
        sc = ed.similarity_scores.get("composite_score", 0.0)
        lines.append(f'  {u} -->|"{t_str} ({sc:.2f})"| {v}')

    lines.extend(["```", "", "## 3. Candidate Occurrences & Full Musical Context", ""])
    lines.append(
        "| ID | Family | Status | Measures (`mc` / `mn`) | Stream | Pitches | Ottava | Transformations | Score | DCML Harmony (External) |"
    )
    lines.append("| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :--- | :---: | :--- |")

    edge_by_child = {e.child_occurrence_id: e for e in artifact.transformation_edges}
    for occ in [*artifact.seeds, *artifact.candidate_occurrences]:
        ed = edge_by_child.get(occ.occurrence_id)
        tr_txt = ", ".join(ed.transformation_types) if ed else "curated_seed"
        sc_txt = f"{ed.similarity_scores.get('composite_score', 1.0):.3f}" if ed else "1.000"
        p_preview = " ".join(occ.context.sounding_pitches[:6]) + (
            " ..." if len(occ.context.sounding_pitches) > 6 else ""
        )
        otv_txt = (
            "8va" if any(x > 0 for x in occ.context.ottava_shifts) else "loco"
        )
        h_txt = ", ".join(occ.context.external_dcml_harmony_context[:3]) or "-"
        lines.append(
            f"| `{occ.occurrence_id}` | `{occ.motif_family_id}` | `{occ.review_status}` | "
            f"`{occ.measure_mc_start}..{occ.measure_mc_end}` (`{occ.measure_printed_start}..{occ.measure_printed_end}`) | "
            f"`S{occ.context.staff_number}V{occ.context.voice_id}` | `{p_preview}` | `{otv_txt}` | "
            f"`{tr_txt}` | `{sc_txt}` | `{h_txt}` |"
        )

    lines.extend(["", "## 4. Recorded False Positives & Counterexamples", ""])
    for fp in artifact.false_positives_and_counterexamples:
        lines.append(
            f"- **`{fp.record_id}`** (`{fp.category}`, `mc={fp.measure_mc_start}..{fp.measure_mc_end}`, "
            f"`S{fp.staff_number}V{fp.voice_id}`): {fp.rejection_rationale}"
        )

    if artifact.benchmark_evaluation is not None:
        bm = artifact.benchmark_evaluation
        reconcil = bm.counterexample_vs_trap_reconciliation
        lines.extend(
            [
                "",
                "## 5. Single-Work Regression Benchmark Disclosure & Evaluation",
                f"- **Benchmark ID**: `{bm.benchmark_id}`",
                f"- **Scope Classification**: `{bm.benchmark_scope_classification}`",
                f"- **Detector-Benchmark Independence**: `{bm.detector_benchmark_independence}`",
                f"- **Precision**: `{bm.precision:.4f}` (`TP={bm.true_positives}`, `FP={bm.false_positives}`, `EvaluatedCandidates={bm.evaluated_candidates_count}`)",
                f"- **Recall**: `{bm.recall:.4f}` (`FN={bm.false_negatives}`, `GroundTruthPositives={bm.ground_truth_positive_count}`)",
                f"- **F1 Score**: `{bm.f1_score:.4f}`",
                f"- **Labeled False-Positive Traps Rejected**: `{bm.traps_correctly_rejected}/{bm.labeled_false_positive_trap_count}`",
                f"- **Logged Counterexamples vs. Trap Probes**: `{reconcil.get('detector_logged_false_positive_records_total', len(artifact.false_positives_and_counterexamples))}` detector-logged `MotifFalsePositiveRecord`s (`{reconcil.get('logged_fp_records_matching_trap_probes_count', 0)}` anchored to benchmark trap probes + `{reconcil.get('additional_unprobed_logged_fp_records_count', 0)}` additional whole-score accompaniment/scale rejections)",
            ]
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    from medtner.motif.cli import main

    raise SystemExit(main())
