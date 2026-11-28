"""Three-capability motif analysis with strict seedless independence, epistemic guards, and symmetric null models (MB-035A/B)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from fractions import Fraction
from typing import Any, Literal

from medtner.analysis.models import (
    DiscoveredMotifSummary,
    NullModelEvaluationSummary,
    ScoreCoordinateSpan,
)
from medtner.motif.fingerprints import StreamNoteToken, extract_movement_voice_note_streams
from medtner.motif.models import MotifSeedSpec
from medtner.score.models import CanonicalScore, RationalTime

DiscoveryExecutionMode = Literal["seedless_only", "curated_retrieval", "reconciliation"]
NullMatchMode = Literal["exact_diatonic_and_rhythm", "tolerant_seed_similarity"]


def _derive_deterministic_seed(*parts: Any, base_seed: int = 2601) -> tuple[int, str]:
    raw = json.dumps([base_seed, *parts], sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:16], 16), digest[:16]


def _tokens_to_span(
    score: CanonicalScore,
    tokens: list[StreamNoteToken],
    *,
    discontiguous: bool = False,
) -> ScoreCoordinateSpan:
    first = tokens[0]
    last = tokens[-1]
    disc_mcs = sorted({t.measure_mc for t in tokens}) if discontiguous else []
    return ScoreCoordinateSpan(
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        movement_id=first.movement_id,
        part_id=first.part_id,
        staff_number=first.staff_number,
        voice_id=first.voice_id,
        measure_mc_start=first.measure_mc,
        measure_mc_end=last.measure_mc,
        measure_printed_start=first.measure_printed,
        measure_printed_end=last.measure_printed,
        onset_start_in_movement_qn=RationalTime(first.onset_in_movement_qn),
        end_in_movement_qn=RationalTime(last.onset_in_movement_qn + last.duration_qn),
        event_ids=[t.event_id for t in tokens],
        note_ids=[t.note_id for t in tokens],
        is_discontiguous_event_set=discontiguous,
        discontiguous_measure_mcs=disc_mcs,
        source_file_sha256=score.source_file_sha256,
    )


def _diatonic_intervals(tokens: list[StreamNoteToken]) -> tuple[int, ...]:
    return tuple(
        tokens[i + 1].sounding_diatonic - tokens[i].sounding_diatonic
        for i in range(len(tokens) - 1)
    )


def _chromatic_intervals(tokens: list[StreamNoteToken]) -> tuple[int, ...]:
    return tuple(
        tokens[i + 1].sounding_midi - tokens[i].sounding_midi
        for i in range(len(tokens) - 1)
    )


def _normalized_dur_tuple_from_durs(durs: list[Fraction]) -> tuple[Fraction, ...]:
    base = durs[0] if durs and durs[0] > 0 else Fraction(1, 1)
    return tuple((d / base) if d > 0 else Fraction(0, 1) for d in durs)


def _normalized_dur_tuple(tokens: list[StreamNoteToken]) -> tuple[Fraction, ...]:
    return _normalized_dur_tuple_from_durs([t.duration_qn for t in tokens])


def _has_large_internal_gap(
    tokens: list[StreamNoteToken], max_gap_qn: Fraction = Fraction(1, 1)
) -> bool:
    return any(t.preceding_rest_gap_qn >= max_gap_qn for t in tokens[1:])


def _is_pure_unidirectional_scale(diat_ints: tuple[int, ...]) -> bool:
    return bool(diat_ints) and (all(d == 1 for d in diat_ints) or all(d == -1 for d in diat_ints))


def _melodic_distinctiveness(tokens: list[StreamNoteToken]) -> float:
    """Compute intrinsic melodic/rhythmic distinctiveness in [0, 1]."""
    diat = _diatonic_intervals(tokens)
    durs = [t.duration_qn for t in tokens]
    if not diat:
        return 0.0
    unique_ints = len(set(diat)) / len(diat)
    has_leap = 1.0 if any(abs(d) >= 2 for d in diat) else 0.35
    sign_changes = sum(
        1
        for i in range(len(diat) - 1)
        if (diat[i] > 0 and diat[i + 1] < 0)
        or (diat[i] < 0 and diat[i + 1] > 0)
        or (diat[i] == 0 and diat[i + 1] != 0)
    )
    contour_turn_score = min(1.0, (sign_changes + 1) / max(2, len(diat) // 2))
    dur_diversity = min(1.0, len(set(durs)) / 2.5)
    head_salience = 1.0 if (tokens[0].preceding_rest_gap_qn > 0 or tokens[0].active_slur_ids) else 0.7
    raw = (
        0.28 * unique_ints
        + 0.24 * has_leap
        + 0.22 * contour_turn_score
        + 0.16 * dur_diversity
        + 0.10 * head_salience
    )
    if _is_pure_unidirectional_scale(diat):
        raw *= 0.25
    return round(min(1.0, max(0.0, raw)), 4)


def extract_chord_interior_streams(
    score: CanonicalScore,
) -> dict[tuple[str, str, int, str], list[StreamNoteToken]]:
    """Extract lower/middle chord-interior note streams explicitly tagged as heuristic inner-chord paths."""
    interior_streams: dict[tuple[str, str, int, str], list[StreamNoteToken]] = {}
    global_base_qn = Fraction(0, 1)
    for mov in score.movements:
        mov_dur = Fraction(0, 1)
        for m in mov.measures:
            ts_str = f"{m.time_signature.beats}/{m.time_signature.beat_type}"
            mov_dur += m.actual_duration_qn.as_fraction()
            for pm in m.part_measures:
                for st in pm.staves:
                    for vc in st.voices:
                        low_key = (
                            mov.movement_id,
                            pm.part_id,
                            st.staff_number,
                            f"{vc.voice_id}_chord_low",
                        )
                        bucket = interior_streams.setdefault(low_key, [])
                        prev_end: Fraction | None = None
                        for ev in vc.events:
                            if ev.kind != "chord" or len(ev.notes) < 2:
                                continue
                            sorted_atoms = sorted(
                                ev.notes,
                                key=lambda n: (
                                    n.sounding_pitch.midi_number,
                                    n.sounding_pitch.diatonic_number,
                                ),
                            )
                            low_atom = sorted_atoms[0]
                            ev_on_mov = ev.onset_in_movement_qn.as_fraction()
                            ev_dur = ev.duration_qn.as_fraction()
                            gap = (
                                max(Fraction(0, 1), ev_on_mov - prev_end)
                                if prev_end is not None
                                else Fraction(0, 1)
                            )
                            prev_end = ev_on_mov + ev_dur
                            snp = low_atom.staff_notated_pitch or low_atom.written_pitch
                            bucket.append(
                                StreamNoteToken(
                                    part_id=pm.part_id,
                                    staff_number=st.staff_number,
                                    voice_id=vc.voice_id,
                                    measure_mc=m.measure_mc,
                                    measure_printed=m.measure_printed,
                                    time_signature_str=ts_str,
                                    event_id=ev.event_id,
                                    note_id=low_atom.note_id or f"nt.{ev.event_id}.i0",
                                    onset_in_measure_qn=ev.onset_in_measure_qn.as_fraction(),
                                    onset_in_movement_qn=ev_on_mov,
                                    duration_qn=ev_dur,
                                    preceding_rest_gap_qn=gap,
                                    written_pitch_str=low_atom.written_pitch.scientific_pitch,
                                    sounding_pitch_str=low_atom.sounding_pitch.scientific_pitch,
                                    staff_notated_pitch_str=snp.scientific_pitch,
                                    sounding_midi=low_atom.sounding_pitch.midi_number,
                                    sounding_diatonic=low_atom.sounding_pitch.diatonic_number,
                                    ottava_shift=low_atom.ottava_shift_octaves,
                                    beam_state=ev.beam_state,
                                    stem_direction=ev.stem_direction,
                                    articulations=tuple(ev.articulations),
                                    active_slur_ids=(),
                                    external_dcml_harmonies=(),
                                    local_dynamic=ev.dynamic_context,
                                    hairpin_kinds=(),
                                    staff_texts=tuple(ev.staff_text),
                                    fermata=ev.fermata,
                                    movement_id=mov.movement_id,
                                    movement_number=mov.movement_number,
                                    global_onset_qn=global_base_qn + ev_on_mov,
                                )
                            )
        global_base_qn += mov_dur
    return {k: v for k, v in interior_streams.items() if len(v) >= 4}


def _window_matches_spec(
    *,
    win_diat_pitches: list[int],
    win_durs: list[Fraction],
    win_gaps: list[Fraction] | None,
    target_diat_intervals: tuple[int, ...],
    target_durs: list[Fraction],
    target_norm_durs: tuple[Fraction, ...],
    match_mode: NullMatchMode,
) -> bool:
    """Unified window predicate shared identically by observed scanning and null-model scanning (STAT-01)."""
    k = len(target_diat_intervals) + 1
    if len(win_diat_pitches) != k or len(win_durs) != k:
        return False
    if win_gaps is not None and any(g >= Fraction(1, 1) for g in win_gaps[1:]):
        return False

    w_diat = tuple(win_diat_pitches[i + 1] - win_diat_pitches[i] for i in range(k - 1))
    if _is_pure_unidirectional_scale(w_diat):
        return False

    w_norm = _normalized_dur_tuple_from_durs(win_durs)
    if match_mode == "exact_diatonic_and_rhythm":
        return w_diat == target_diat_intervals and w_norm == target_norm_durs

    # Tolerant seed similarity mode (identical thresholds for observed & null!)
    if (
        len(set(win_durs)) == 1
        and win_durs[0] <= Fraction(1, 3)
        and len(set(target_durs)) > 1
        and w_diat != target_diat_intervals
    ):
        return False

    abs_r = sum(
        float(min(a, b) / max(a, b)) if max(a, b) > 0 else 1.0
        for a, b in zip(target_durs, win_durs)
    ) / k
    norm_r = sum(
        float(min(a, b) / max(a, b)) if max(a, b) > 0 else 1.0
        for a, b in zip(target_norm_durs, w_norm)
    ) / k
    if max(abs_r, norm_r) < 0.62:
        return False

    n_int = len(target_diat_intervals)
    diat_ratio = sum(
        1.0 if a == b else (0.85 if (a - b) % 7 == 0 else 0.0)
        for a, b in zip(target_diat_intervals, w_diat)
    ) / n_int
    inv_ratio = sum(1.0 for a, b in zip(target_diat_intervals, w_diat) if a == -b) / n_int
    return max(diat_ratio, 0.94 * inv_ratio) >= 0.72


def count_non_overlapping_matches_in_series(
    series_list: list[tuple[list[int], list[Fraction], list[Fraction] | None]],
    *,
    target_diat_intervals: tuple[int, ...],
    target_durs: list[Fraction],
    target_norm_durs: tuple[Fraction, ...],
    match_mode: NullMatchMode,
) -> int:
    """Count greedy non-overlapping occurrences across a fixed list of streams using the exact same matcher."""
    k = len(target_diat_intervals) + 1
    total = 0
    for pitches, durs, gaps in series_list:
        n = len(pitches)
        idx = 0
        while idx <= n - k:
            g_slice = gaps[idx : idx + k] if gaps is not None else None
            if _window_matches_spec(
                win_diat_pitches=pitches[idx : idx + k],
                win_durs=durs[idx : idx + k],
                win_gaps=g_slice,
                target_diat_intervals=target_diat_intervals,
                target_durs=target_durs,
                target_norm_durs=target_norm_durs,
                match_mode=match_mode,
            ):
                total += 1
                idx += k
                continue
            idx += 1
    return total


def _max_exact_kgram_count_in_series(
    series_list: list[tuple[list[int], list[Fraction], list[Fraction] | None]],
    k: int,
    *,
    is_motor: bool = False,
) -> int:
    """Compute the maximum non-overlapping recurrence count over ALL candidate k-grams in a synthetic score (STAT-02)."""
    counts: dict[tuple[tuple[int, ...], tuple[Fraction, ...]], int] = defaultdict(int)
    for pitches, durs, gaps in series_list:
        n = len(pitches)
        last_end_by_key: dict[tuple[tuple[int, ...], tuple[Fraction, ...]], int] = {}
        for idx in range(n - k + 1):
            if gaps is not None and any(g >= Fraction(1, 1) for g in gaps[idx + 1 : idx + k]):
                continue
            w_durs = durs[idx : idx + k]
            is_fast_iso = len(set(w_durs)) == 1 and w_durs[0] <= Fraction(1, 3)
            if is_motor and not (len(set(w_durs)) == 1 and w_durs[0] <= Fraction(1, 2)):
                continue
            if not is_motor and is_fast_iso:
                continue
            w_diat = tuple(pitches[idx + j + 1] - pitches[idx + j] for j in range(k - 1))
            if _is_pure_unidirectional_scale(w_diat):
                continue
            key = (w_diat, _normalized_dur_tuple_from_durs(w_durs))
            if idx < last_end_by_key.get(key, -1):
                continue
            counts[key] += 1
            last_end_by_key[key] = idx + k
    return max(counts.values(), default=0)


def _quantile_95(values: list[int]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return float(s[max(0, pos)])


def evaluate_pattern_against_null_models(
    *,
    target_diatonic_intervals: tuple[int, ...],
    target_durations: list[Fraction],
    streams: dict[tuple[str, str, int, str], list[StreamNoteToken]],
    match_mode: NullMatchMode = "exact_diatonic_and_rhythm",
    statistical_test_scope: Literal[
        "exploratory_post_selection_adjusted", "pre_specified_seed_test"
    ] = "pre_specified_seed_test",
    discovery_mode: Literal["seedless", "curated", "reconciliation"] = "seedless",
    evaluation_split: Literal["in_sample", "development", "held_out"] = "development",
    reference_conditioning: Literal[
        "unconditioned", "conditioned_on_curated_reference"
    ] = "unconditioned",
    max_stat_adjustment_scope: Literal[
        "within_length_exploratory", "cross_length_exploratory", "none"
    ] | None = None,
    candidate_pool_size: int = 1,
    is_motor_pattern: bool = False,
    trials: int = 160,
    rng_seed: int = 2601,
    precomputed_max_null_counts: list[int] | None = None,
) -> NullModelEvaluationSummary:
    """Symmetric, reproducible IID & 1st-order diatonic-step Markov null evaluation (STAT-01..06, R-04b)."""
    if trials <= 0:
        raise ValueError(f"null_trials must be >= 1, got {trials}.")

    resolved_max_scope: Literal[
        "within_length_exploratory", "cross_length_exploratory", "none"
    ] = (
        max_stat_adjustment_scope
        if max_stat_adjustment_scope is not None
        else (
            "within_length_exploratory"
            if statistical_test_scope == "exploratory_post_selection_adjusted"
            else "none"
        )
    )
    agg_notes = [
        f"window_length_k={len(target_diatonic_intervals) + 1}",
        f"pattern_routing={'motor_iso_le_1/2_qn' if is_motor_pattern else 'melodic_excluding_iso_le_1/3_qn'}",
        "non_overlapping_greedy_scan_shared_between_observed_and_null",
        "internal_rest_gap_cutoff_ge_1_qn_and_pure_unidirectional_scale_excluded",
        (
            "max_stat_adjustment_covers_fixed_length_k_only_not_full_multi_length_search"
            if resolved_max_scope == "within_length_exploratory"
            else f"max_stat_adjustment_scope={resolved_max_scope}"
        ),
    ]

    k = len(target_diatonic_intervals) + 1
    target_norm_durs = _normalized_dur_tuple_from_durs(target_durations)
    seed_int, seed_hex = _derive_deterministic_seed(
        target_diatonic_intervals,
        [str(d) for d in target_durations],
        match_mode,
        trials,
        base_seed=rng_seed,
    )
    min_p = round(1.0 / (trials + 1), 6)

    ordered_streams = [
        toks for _, toks in sorted(streams.items()) if len(toks) >= k
    ]
    observed_series = [
        (
            [t.sounding_diatonic for t in toks],
            [t.duration_qn for t in toks],
            [t.preceding_rest_gap_qn for t in toks],
        )
        for toks in ordered_streams
    ]
    observed_count = count_non_overlapping_matches_in_series(
        observed_series,
        target_diat_intervals=target_diatonic_intervals,
        target_durs=target_durations,
        target_norm_durs=target_norm_durs,
        match_mode=match_mode,
    )

    all_diatonic_pitches: list[int] = []
    all_durs: list[Fraction] = []
    step_transitions: dict[int, list[int]] = defaultdict(list)
    unigram_steps: list[int] = []
    stream_specs: list[tuple[int, list[Fraction], list[Fraction], int, int]] = []

    for toks in ordered_streams:
        d_list = [t.sounding_diatonic for t in toks]
        r_list = [t.duration_qn for t in toks]
        g_list = [t.preceding_rest_gap_qn for t in toks]
        all_diatonic_pitches.extend(d_list)
        all_durs.extend(r_list)
        steps = [d_list[i + 1] - d_list[i] for i in range(len(d_list) - 1)]
        unigram_steps.extend(steps)
        for i in range(len(steps) - 1):
            step_transitions[steps[i]].append(steps[i + 1])
        stream_specs.append((len(toks), r_list, g_list, min(d_list), max(d_list)))

    if not stream_specs or not unigram_steps:
        return NullModelEvaluationSummary(
            match_mode=match_mode,
            statistical_test_scope="insufficient_stream_length",
            discovery_mode=discovery_mode,
            evaluation_split=evaluation_split,
            reference_conditioning=reference_conditioning,
            max_stat_adjustment_scope=resolved_max_scope,
            trials=trials,
            rng_seed_hex=seed_hex,
            observed_non_overlapping_count=observed_count,
            candidate_pool_size=max(1, candidate_pool_size),
            min_resolvable_p_value=min_p,
            iid_expected=0.0,
            iid_std=0.0,
            iid_p95=0.0,
            iid_exceed_count=0,
            context_markov_expected=0.0,
            context_markov_std=0.0,
            context_markov_p95=0.0,
            context_markov_exceed_count=0,
            unadjusted_p_value=1.0,
            familywise_max_stat_p_value=1.0
            if statistical_test_scope == "exploratory_post_selection_adjusted"
            else None,
            preserved_properties=[],
            destroyed_properties=["insufficient_tokens_for_window_k"],
            observed_vs_null_aggregation_notes=agg_notes,
        )

    rng = random.Random(seed_int)
    iid_counts: list[int] = []
    ctx_counts: list[int] = []
    local_max_counts: list[int] = []

    need_max_scan = (
        statistical_test_scope == "exploratory_post_selection_adjusted"
        and precomputed_max_null_counts is None
    )

    for _ in range(trials):
        iid_series: list[tuple[list[int], list[Fraction], list[Fraction] | None]] = []
        ctx_series: list[tuple[list[int], list[Fraction], list[Fraction] | None]] = []

        for length, exact_durs, exact_gaps, min_d, max_d in stream_specs:
            sp_iid = [rng.choice(all_diatonic_pitches) for _ in range(length)]
            sd_iid = [rng.choice(all_durs) for _ in range(length)]
            iid_series.append((sp_iid, sd_iid, exact_gaps))

            curr_p = max(min_d, min(max_d, rng.choice(all_diatonic_pitches)))
            sp_ctx = [curr_p]
            prev_step = rng.choice(unigram_steps)
            for _ in range(length - 1):
                next_candidates = step_transitions.get(prev_step) or unigram_steps
                step = rng.choice(next_candidates)
                nxt_p = curr_p + step
                if nxt_p < min_d or nxt_p > max_d:
                    step = -step if (min_d <= curr_p - step <= max_d) else 0
                    nxt_p = curr_p + step
                sp_ctx.append(nxt_p)
                curr_p = nxt_p
                prev_step = step
            ctx_series.append((sp_ctx, exact_durs, exact_gaps))

        iid_counts.append(
            count_non_overlapping_matches_in_series(
                iid_series,
                target_diat_intervals=target_diatonic_intervals,
                target_durs=target_durations,
                target_norm_durs=target_norm_durs,
                match_mode=match_mode,
            )
        )
        ctx_counts.append(
            count_non_overlapping_matches_in_series(
                ctx_series,
                target_diat_intervals=target_diatonic_intervals,
                target_durs=target_durations,
                target_norm_durs=target_norm_durs,
                match_mode=match_mode,
            )
        )
        if need_max_scan:
            local_max_counts.append(
                _max_exact_kgram_count_in_series(ctx_series, k, is_motor=is_motor_pattern)
            )

    iid_exceed = sum(1 for c in iid_counts if c >= observed_count)
    ctx_exceed = sum(1 for c in ctx_counts if c >= observed_count)
    unadj_p = round(min(1.0, (ctx_exceed + 1) / (trials + 1)), 6)

    fw_p: float | None = None
    if statistical_test_scope == "exploratory_post_selection_adjusted":
        max_dist = (
            precomputed_max_null_counts
            if precomputed_max_null_counts is not None
            else local_max_counts
        )
        max_exceed = sum(1 for m_c in max_dist if m_c >= observed_count)
        fw_p = round(min(1.0, (max_exceed + 1) / (trials + 1)), 6)

    return NullModelEvaluationSummary(
        match_mode=match_mode,
        statistical_test_scope=statistical_test_scope,
        discovery_mode=discovery_mode,
        evaluation_split=evaluation_split,
        reference_conditioning=reference_conditioning,
        max_stat_adjustment_scope=resolved_max_scope,
        trials=trials,
        rng_seed_hex=seed_hex,
        observed_non_overlapping_count=observed_count,
        candidate_pool_size=max(1, candidate_pool_size),
        min_resolvable_p_value=min_p,
        iid_expected=round(statistics.fmean(iid_counts), 4),
        iid_std=round(statistics.pstdev(iid_counts), 4),
        iid_p95=round(_quantile_95(iid_counts), 4),
        iid_exceed_count=iid_exceed,
        context_markov_expected=round(statistics.fmean(ctx_counts), 4),
        context_markov_std=round(statistics.pstdev(ctx_counts), 4),
        context_markov_p95=round(_quantile_95(ctx_counts), 4),
        context_markov_exceed_count=ctx_exceed,
        unadjusted_p_value=unadj_p,
        familywise_max_stat_p_value=fw_p,
        preserved_properties=[
            "exact_per_stream_note_durations",
            "exact_per_stream_rest_gap_positions",
            "empirical_first_order_diatonic_step_transitions",
            "per_stream_register_bounds",
        ],
        destroyed_properties=[
            "vertical_harmonic_chord_progression_alignment",
            "long_range_formal_phrase_repetition_plan",
        ],
        observed_vs_null_aggregation_notes=agg_notes,
    )


def _precompute_max_kgram_null_distributions(
    streams: dict[tuple[str, str, int, str], list[StreamNoteToken]],
    *,
    lengths: tuple[int, ...],
    is_motor: bool,
    trials: int,
    rng_seed: int,
) -> dict[int, list[int]]:
    """Precompute familywise max-kgram distributions once per k so post-selected motifs are evaluated efficiently."""
    result: dict[int, list[int]] = {}
    for k in lengths:
        ordered = [toks for _, toks in sorted(streams.items()) if len(toks) >= k]
        if not ordered:
            result[k] = [0] * trials
            continue
        all_p: list[int] = []
        unigram_s: list[int] = []
        trans: dict[int, list[int]] = defaultdict(list)
        specs: list[tuple[int, list[Fraction], list[Fraction], int, int]] = []
        for toks in ordered:
            d_l = [t.sounding_diatonic for t in toks]
            r_l = [t.duration_qn for t in toks]
            g_l = [t.preceding_rest_gap_qn for t in toks]
            all_p.extend(d_l)
            st = [d_l[i + 1] - d_l[i] for i in range(len(d_l) - 1)]
            unigram_s.extend(st)
            for i in range(len(st) - 1):
                trans[st[i]].append(st[i + 1])
            specs.append((len(toks), r_l, g_l, min(d_l), max(d_l)))
        if not unigram_s:
            result[k] = [0] * trials
            continue
        s_int, _ = _derive_deterministic_seed("max_kgram_dist", k, is_motor, trials, base_seed=rng_seed)
        rng = random.Random(s_int)
        max_list: list[int] = []
        for _ in range(trials):
            ctx_series: list[tuple[list[int], list[Fraction], list[Fraction] | None]] = []
            for length, exact_durs, exact_gaps, min_d, max_d in specs:
                curr_p = max(min_d, min(max_d, rng.choice(all_p)))
                sp_ctx = [curr_p]
                prev_s = rng.choice(unigram_s)
                for _ in range(length - 1):
                    cands = trans.get(prev_s) or unigram_s
                    step = rng.choice(cands)
                    nxt_p = curr_p + step
                    if nxt_p < min_d or nxt_p > max_d:
                        step = -step if (min_d <= curr_p - step <= max_d) else 0
                        nxt_p = curr_p + step
                    sp_ctx.append(nxt_p)
                    curr_p = nxt_p
                    prev_s = step
                ctx_series.append((sp_ctx, exact_durs, exact_gaps))
            max_list.append(_max_exact_kgram_count_in_series(ctx_series, k, is_motor=is_motor))
        result[k] = max_list
    return result


def discover_seedless_motifs(
    score: CanonicalScore,
    *,
    null_trials: int = 160,
    rng_seed: int = 2601,
    max_selected_melodic: int = 8,
    max_selected_motor: int = 1,
    max_catalog_entries: int | None = None,
    evaluation_split: Literal["in_sample", "development", "held_out"] = "development",
) -> dict[str, Any]:
    """Purely seedless discovery over CanonicalScore with ZERO access to curated seeds or benchmark files (MOT-01, R-04a/b)."""
    if null_trials <= 0:
        raise ValueError(f"null_trials must be >= 1, got {null_trials}.")
    if max_selected_melodic < 1:
        raise ValueError(f"max_selected_melodic must be >= 1, got {max_selected_melodic}.")
    if max_selected_motor < 1:
        raise ValueError(f"max_selected_motor must be >= 1, got {max_selected_motor}.")
    if max_catalog_entries is not None and max_catalog_entries < 1:
        raise ValueError(f"max_catalog_entries must be >= 1 or None, got {max_catalog_entries}.")

    # Unconditioned stream extraction: preferred_note_ids_by_event is strictly None!
    streams = extract_movement_voice_note_streams(score, preferred_note_ids_by_event=None)
    mov_order = {mv.movement_id: idx for idx, mv in enumerate(score.movements)}

    def _window_sort_key(w: list[StreamNoteToken]) -> tuple[int, Fraction, str, int, str]:
        t0 = w[0]
        return (
            mov_order.get(t0.movement_id, 0),
            t0.onset_in_movement_qn,
            t0.part_id,
            t0.staff_number,
            t0.voice_id,
        )

    melodic_window_lengths = (5, 6, 8)
    motor_window_lengths = (12, 6)

    filter_counts: dict[str, int] = defaultdict(int)
    total_melodic_windows_scanned = 0
    total_motor_windows_scanned = 0

    melodic_clusters: dict[
        tuple[tuple[int, ...], tuple[Fraction, ...]], list[list[StreamNoteToken]]
    ] = defaultdict(list)
    motor_clusters: dict[tuple[tuple[int, ...], Fraction], list[list[StreamNoteToken]]] = (
        defaultdict(list)
    )

    for (_mov_id, _pid, _s_num, _vid), toks in sorted(streams.items()):
        for k in melodic_window_lengths:
            if len(toks) < k:
                continue
            last_end_by_key: dict[tuple[tuple[int, ...], tuple[Fraction, ...]], int] = {}
            for i in range(len(toks) - k + 1):
                total_melodic_windows_scanned += 1
                win = toks[i : i + k]
                if _has_large_internal_gap(win):
                    filter_counts["rejected_internal_rest_gap"] += 1
                    continue
                diat = _diatonic_intervals(win)
                if _is_pure_unidirectional_scale(diat):
                    filter_counts["rejected_pure_unidirectional_scale"] += 1
                    continue
                durs = [t.duration_qn for t in win]
                if len(set(durs)) == 1 and durs[0] <= Fraction(1, 3):
                    filter_counts["routed_isochronous_fast_motor"] += 1
                    continue
                norm_d = _normalized_dur_tuple(win)
                key = (diat, norm_d)
                if i < last_end_by_key.get(key, -1):
                    filter_counts["deduplicated_same_stream_overlap"] += 1
                    continue
                melodic_clusters[key].append(win)
                last_end_by_key[key] = i + k

        for k_mot in motor_window_lengths:
            if len(toks) < k_mot:
                continue
            i = 0
            while i <= len(toks) - k_mot:
                total_motor_windows_scanned += 1
                win = toks[i : i + k_mot]
                durs = [t.duration_qn for t in win]
                if (
                    len(set(durs)) == 1
                    and durs[0] <= Fraction(1, 2)
                    and not _has_large_internal_gap(win)
                ):
                    diat = _diatonic_intervals(win)
                    if not _is_pure_unidirectional_scale(diat):
                        motor_clusters[(diat, durs[0])].append(win)
                        i += k_mot
                        continue
                i += 1

    ranked_seedless_melodic: list[
        tuple[float, tuple[int, ...], tuple[Fraction, ...], list[list[StreamNoteToken]]]
    ] = []
    for (diat, norm_d), raw_occs in melodic_clusters.items():
        occ_list = sorted(raw_occs, key=_window_sort_key)
        distinct_measures = {(w[0].movement_id, w[0].measure_mc) for w in occ_list}
        if len(distinct_measures) < 2:
            filter_counts["rejected_single_measure_non_recurring"] += 1
            continue
        dist_score = _melodic_distinctiveness(occ_list[0])
        if dist_score < 0.45:
            filter_counts["rejected_low_melodic_distinctiveness"] += 1
            continue
        mc_vals = sorted(w[0].measure_mc for w in occ_list)
        dispersion = min(1.0, (mc_vals[-1] - mc_vals[0]) / 12.0) if len(mc_vals) > 1 else 0.0
        rank_val = (
            dist_score
            * (1.0 + 0.35 * math.log2(len(distinct_measures)))
            * (0.7 + 0.3 * dispersion)
        )
        ranked_seedless_melodic.append((rank_val, diat, norm_d, occ_list))

    ranked_seedless_melodic.sort(key=lambda x: (-x[0], _window_sort_key(x[3][0])))

    selected_seedless_melodic: list[list[list[StreamNoteToken]]] = []
    retained_catalog_ledger: list[dict[str, Any]] = []
    covered_seed_events_by_cand: list[tuple[str, set[str]]] = []
    melodic_status_counts: dict[str, int] = {
        "selected": 0,
        "suppressed_by_overlap": 0,
        "not_selected_due_to_limit": 0,
        "other_explicitly_excluded": 0,
    }

    for rank_idx, (rank_score, diat, _norm_d, occ_list) in enumerate(
        ranked_seedless_melodic, start=1
    ):
        cand_id = f"cand.mel.{rank_idx:03d}"
        rep_eids = {t.event_id for t in occ_list[0]}
        suppressor_id: str | None = None
        for prev_cid, prev_eids in covered_seed_events_by_cand:
            if len(rep_eids & prev_eids) >= max(2, len(rep_eids) // 2):
                suppressor_id = prev_cid
                break

        if suppressor_id is not None:
            sel_status = "suppressed_by_overlap"
            sel_rationale = f"Representative span overlaps >=50% with higher-ranked selected candidate {suppressor_id}."
            filter_counts["suppressed_overlapping_cluster_kept_in_ledger"] += 1
        elif len(selected_seedless_melodic) < max_selected_melodic:
            sel_status = "selected"
            sel_rationale = (
                f"Selected as representative melodic family #{len(selected_seedless_melodic) + 1} "
                f"(rank #{rank_idx}, score={rank_score:.4f}, non-overlapping with prior selections)."
            )
            covered_seed_events_by_cand.append((cand_id, rep_eids))
            selected_seedless_melodic.append(occ_list)
        else:
            sel_status = "not_selected_due_to_limit"
            sel_rationale = (
                f"Qualified non-overlapping candidate excluded solely by selection_limit_melodic={max_selected_melodic}."
            )
            filter_counts["not_selected_due_to_melodic_limit"] += 1

        melodic_status_counts[sel_status] += 1
        retained_catalog_ledger.append(
            {
                "candidate_id": cand_id,
                "rank_position": rank_idx,
                "length_notes": len(occ_list[0]),
                "diatonic_intervals": list(diat),
                "occurrence_count": len(occ_list),
                "earliest_measure_mc": occ_list[0][0].measure_mc,
                "earliest_stream": f"{occ_list[0][0].movement_id}:{occ_list[0][0].part_id}:S{occ_list[0][0].staff_number}V{occ_list[0][0].voice_id}",
                "rank_score": round(rank_score, 4),
                "selection_status": sel_status,
                "selection_rationale": sel_rationale,
                "suppressed_by_candidate_id": suppressor_id,
                "suppressed_by_higher_rank_overlap": suppressor_id is not None,
            }
        )

    ranked_motors: list[tuple[int, tuple[int, ...], Fraction, list[list[StreamNoteToken]]]] = []
    for (m_diat, m_dur), m_occs in motor_clusters.items():
        sorted_m_occs = sorted(m_occs, key=_window_sort_key)
        distinct_bars = {(w[0].movement_id, w[0].measure_mc) for w in sorted_m_occs}
        if len(distinct_bars) >= 3:
            ranked_motors.append((len(distinct_bars), m_diat, m_dur, sorted_m_occs))
    ranked_motors.sort(key=lambda x: (-len(x[1]), -x[0], _window_sort_key(x[3][0])))

    selected_motors: list[tuple[int, tuple[int, ...], Fraction, list[list[StreamNoteToken]]]] = []
    motor_catalog_ledger: list[dict[str, Any]] = []
    covered_motor_events_by_cand: list[tuple[str, set[str]]] = []
    motor_status_counts: dict[str, int] = {
        "selected": 0,
        "suppressed_by_overlap": 0,
        "not_selected_due_to_limit": 0,
        "other_explicitly_excluded": 0,
    }
    for m_rank_idx, (m_bars, m_diat, m_dur, m_occs) in enumerate(ranked_motors, start=1):
        m_cid = f"cand.mot.{m_rank_idx:03d}"
        m_rep_eids = {t.event_id for t in m_occs[0]}
        m_sup_id: str | None = None
        for prev_cid, prev_eids in covered_motor_events_by_cand:
            if len(m_rep_eids & prev_eids) >= max(2, len(m_rep_eids) // 2):
                m_sup_id = prev_cid
                break
        if m_sup_id is not None:
            m_status = "suppressed_by_overlap"
            m_rat = f"Motor candidate overlaps >=50% with higher-ranked selected motor {m_sup_id}."
            filter_counts["suppressed_overlapping_motor_kept_in_ledger"] += 1
        elif len(selected_motors) < max_selected_motor:
            m_status = "selected"
            m_rat = (
                f"Selected as structural accompaniment motor #{len(selected_motors) + 1} "
                f"(rank #{m_rank_idx}, distinct_bars={m_bars}, len={len(m_occs[0])})."
            )
            covered_motor_events_by_cand.append((m_cid, m_rep_eids))
            selected_motors.append((m_bars, m_diat, m_dur, m_occs))
        else:
            m_status = "not_selected_due_to_limit"
            m_rat = f"Qualified motor candidate excluded solely by selection_limit_motor={max_selected_motor}."
            filter_counts["not_selected_due_to_motor_limit"] += 1

        motor_status_counts[m_status] += 1
        motor_catalog_ledger.append(
            {
                "candidate_id": m_cid,
                "rank_position": m_rank_idx,
                "length_notes": len(m_occs[0]),
                "unit_duration_qn": RationalTime(m_dur).to_compact_str(),
                "diatonic_intervals": list(m_diat),
                "occurrence_count": len(m_occs),
                "distinct_measures_count": m_bars,
                "earliest_measure_mc": m_occs[0][0].measure_mc,
                "earliest_stream": f"{m_occs[0][0].movement_id}:{m_occs[0][0].part_id}:S{m_occs[0][0].staff_number}V{m_occs[0][0].voice_id}",
                "selection_status": m_status,
                "selection_rationale": m_rat,
                "suppressed_by_candidate_id": m_sup_id,
            }
        )

    used_mel_lengths = tuple(sorted({len(occs[0]) for occs in selected_seedless_melodic}))
    max_mel_dists = _precompute_max_kgram_null_distributions(
        streams,
        lengths=used_mel_lengths,
        is_motor=False,
        trials=null_trials,
        rng_seed=rng_seed,
    )

    seedless_summaries: list[DiscoveredMotifSummary] = []
    subcell_detachments: list[dict[str, Any]] = []

    for idx_sl, sl_occs in enumerate(selected_seedless_melodic, start=1):
        earliest = sl_occs[0]
        sl_diat = _diatonic_intervals(earliest)
        sl_chrom = _chromatic_intervals(earliest)
        sl_durs = [t.duration_qn for t in earliest]
        sl_norm_d = _normalized_dur_tuple(earliest)
        home_stream = (
            earliest[0].movement_id,
            earliest[0].part_id,
            earliest[0].staff_number,
            earliest[0].voice_id,
        )

        exact_c = sum(1 for w in sl_occs[1:] if _chromatic_intervals(w) == sl_chrom)
        exact_pr = sum(
            1
            for w in sl_occs[1:]
            if _chromatic_intervals(w) == sl_chrom and _normalized_dur_tuple(w) == sl_norm_d
        )
        adap_c = len(sl_occs) - 1 - exact_c
        staff_voice_xfer = sum(
            1
            for w in sl_occs[1:]
            if (w[0].part_id, w[0].staff_number, w[0].voice_id)
            != (home_stream[1], home_stream[2], home_stream[3])
        )
        part_xfer = sum(1 for w in sl_occs[1:] if w[0].part_id != home_stream[1])

        null_eval = evaluate_pattern_against_null_models(
            target_diatonic_intervals=sl_diat,
            target_durations=sl_durs,
            streams=streams,
            match_mode="exact_diatonic_and_rhythm",
            statistical_test_scope="exploratory_post_selection_adjusted",
            discovery_mode="seedless",
            evaluation_split=evaluation_split,
            reference_conditioning="unconditioned",
            max_stat_adjustment_scope="within_length_exploratory",
            candidate_pool_size=max(1, len(melodic_clusters)),
            is_motor_pattern=False,
            trials=null_trials,
            rng_seed=rng_seed,
            precomputed_max_null_counts=max_mel_dists.get(len(earliest)),
        )
        full_spans = [_tokens_to_span(score, w) for w in sl_occs]
        seedless_summaries.append(
            DiscoveredMotifSummary(
                family_id=f"SEEDLESS_MELODIC_{idx_sl:02d}",
                provenance_source="automated_deterministic",
                discovery_mode="seedless_discovered",
                pattern_class="thematic_melodic_kernel",
                representative_pitches=[t.sounding_pitch_str for t in earliest],
                chromatic_intervals=list(sl_chrom),
                diatonic_intervals=list(sl_diat),
                durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in earliest],
                occurrence_count=len(full_spans),
                fragment_occurrence_count=0,
                exact_transposition_count=exact_c,
                exact_pitch_and_rhythm_transposition_count=exact_pr,
                context_adaptive_mutation_count=adap_c,
                subcell_split_or_combination_count=0,
                inner_voice_or_hand_transfer_count=staff_voice_xfer,
                cross_part_transfer_count=part_xfer,
                iid_permutation_null_expected=null_eval.iid_expected,
                context_preserving_markov_null_expected=null_eval.context_markov_expected,
                context_preserving_null_p_value=null_eval.unadjusted_p_value,
                familywise_adjusted_null_p_value=null_eval.familywise_max_stat_p_value,
                statistical_distinctiveness_score=_melodic_distinctiveness(earliest),
                derivation_status="plausible_derivation_hypothesis",
                compositional_importance="candidate_recurring_melodic_material",
                functional_summary=(
                    f"Seedless candidate {len(earliest)}-note melodic figure first appearing at "
                    f"{earliest[0].movement_id}:{earliest[0].part_id}:mc={earliest[0].measure_mc} "
                    f"S{earliest[0].staff_number}V{earliest[0].voice_id} ({len(full_spans)} full occurrences)."
                ),
                earliest_occurrence_span=full_spans[0],
                representative_span=full_spans[0],
                full_occurrences=full_spans,
                fragment_occurrences=[],
                anchor_spans=full_spans[:10],
                null_evaluation=null_eval,
            )
        )

    if selected_motors:
        _, mot_diat, mot_dur, mot_occs = selected_motors[0]
        earliest_mot = mot_occs[0]  # Chronologically earliest (e.g., mc=2 S2V1!)
        mot_chrom = _chromatic_intervals(earliest_mot)
        mot_durs = [t.duration_qn for t in earliest_mot]
        mot_norm_d = _normalized_dur_tuple(earliest_mot)
        motor_eids = {t.event_id for w in mot_occs for t in w}
        home_mot_stream = (
            earliest_mot[0].part_id,
            earliest_mot[0].staff_number,
            earliest_mot[0].voice_id,
        )

        # Transfers strictly measured relative to chronological home stream (e.g. mc=2 S2V1 -> mc=43 S1V1 = 1!)
        staff_transfers = [
            w
            for w in mot_occs[1:]
            if (w[0].part_id, w[0].staff_number, w[0].voice_id) != home_mot_stream
        ]
        part_transfers_mot = sum(1 for w in mot_occs[1:] if w[0].part_id != home_mot_stream[0])
        exact_m = sum(1 for w in mot_occs[1:] if _chromatic_intervals(w) == mot_chrom)
        exact_pr_m = sum(
            1
            for w in mot_occs[1:]
            if _chromatic_intervals(w) == mot_chrom and _normalized_dur_tuple(w) == mot_norm_d
        )
        adap_m = len(mot_occs) - 1 - exact_m

        detached_tail_windows: list[list[StreamNoteToken]] = []
        if len(earliest_mot) >= 8:
            tail_toks = earliest_mot[-6:]
            tail_diat = _diatonic_intervals(tail_toks)
            tail_norm_d = _normalized_dur_tuple(tail_toks)
            for (_m_id, pid, s_num, vid), st_toks in sorted(streams.items()):
                if len(st_toks) < 6:
                    continue
                i = 0
                while i <= len(st_toks) - 6:
                    w6 = st_toks[i : i + 6]
                    if {t.event_id for t in w6} & motor_eids or _has_large_internal_gap(w6):
                        i += 1
                        continue
                    if (
                        _diatonic_intervals(w6) == tail_diat
                        and _normalized_dur_tuple(w6) == tail_norm_d
                    ):
                        detached_tail_windows.append(w6)
                        subcell_detachments.append(
                            {
                                "parent_motor_family_id": "MOTIF_STRUCTURAL_ACCOMP_MOTOR_01",
                                "subcell_role": "oscillating_tail_bridge_detachment",
                                "movement_id": w6[0].movement_id,
                                "part_id": pid,
                                "measure_mc_start": w6[0].measure_mc,
                                "measure_mc_end": w6[-1].measure_mc,
                                "measure_printed_start": w6[0].measure_printed,
                                "staff_voice": f"S{s_num}V{vid}",
                                "pitches": [t.sounding_pitch_str for t in w6],
                                "span": _tokens_to_span(score, w6),
                            }
                        )
                        i += 6
                        continue
                    i += 1

        max_mot_dist = _precompute_max_kgram_null_distributions(
            streams,
            lengths=(len(earliest_mot),),
            is_motor=True,
            trials=null_trials,
            rng_seed=rng_seed,
        )
        null_mot = evaluate_pattern_against_null_models(
            target_diatonic_intervals=mot_diat,
            target_durations=mot_durs,
            streams=streams,
            match_mode="exact_diatonic_and_rhythm",
            statistical_test_scope="exploratory_post_selection_adjusted",
            discovery_mode="seedless",
            evaluation_split=evaluation_split,
            reference_conditioning="unconditioned",
            max_stat_adjustment_scope="within_length_exploratory",
            candidate_pool_size=max(1, len(motor_clusters)),
            is_motor_pattern=True,
            trials=null_trials,
            rng_seed=rng_seed,
            precomputed_max_null_counts=max_mot_dist.get(len(earliest_mot)),
        )
        full_mot_spans = [_tokens_to_span(score, w) for w in mot_occs]
        frag_mot_spans = [_tokens_to_span(score, dw) for dw in detached_tail_windows]
        display_anchors = [
            full_mot_spans[0],
            *[_tokens_to_span(score, sw) for sw in staff_transfers],
            *frag_mot_spans,
        ]
        # Deduplicate display_anchors while keeping full_occurrences and fragment_occurrences exact!
        seen_anchor_keys: set[tuple[str, tuple[str, ...]]] = set()
        unique_anchors: list[ScoreCoordinateSpan] = []
        for sp in display_anchors:
            ak = (sp.movement_id, tuple(sp.event_ids))
            if ak not in seen_anchor_keys:
                seen_anchor_keys.add(ak)
                unique_anchors.append(sp)

        seedless_summaries.append(
            DiscoveredMotifSummary(
                family_id="MOTIF_STRUCTURAL_ACCOMP_MOTOR_01",
                provenance_source="automated_deterministic",
                discovery_mode="seedless_discovered",
                pattern_class="structural_accompaniment_motor",
                representative_pitches=[t.sounding_pitch_str for t in earliest_mot],
                chromatic_intervals=list(mot_chrom),
                diatonic_intervals=list(mot_diat),
                durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in earliest_mot],
                occurrence_count=len(full_mot_spans),
                fragment_occurrence_count=len(frag_mot_spans),
                exact_transposition_count=exact_m,
                exact_pitch_and_rhythm_transposition_count=exact_pr_m,
                context_adaptive_mutation_count=adap_m,
                subcell_split_or_combination_count=len(frag_mot_spans),
                inner_voice_or_hand_transfer_count=len(staff_transfers),
                cross_part_transfer_count=part_transfers_mot,
                iid_permutation_null_expected=null_mot.iid_expected,
                context_preserving_markov_null_expected=null_mot.context_markov_expected,
                context_preserving_null_p_value=null_mot.unadjusted_p_value,
                familywise_adjusted_null_p_value=null_mot.familywise_max_stat_p_value,
                statistical_distinctiveness_score=0.58,
                derivation_status="shared_accompaniment_or_genre_idiom",
                compositional_importance="structural_accompaniment_motor",
                functional_summary=(
                    f"Continuous {len(earliest_mot)}-note ({RationalTime(mot_dur).to_compact_str()} qn) accompaniment motor "
                    f"established at {earliest_mot[0].movement_id}:{earliest_mot[0].part_id}:mc={earliest_mot[0].measure_mc} "
                    f"S{earliest_mot[0].staff_number}V{earliest_mot[0].voice_id}: {len(full_mot_spans)} full statements, "
                    f"{len(staff_transfers)} staff/voice transfer(s) (hand allocation hypothetical without fingering), "
                    f"and {len(frag_mot_spans)} detached 6-note tail sub-cell occurrence(s)."
                ),
                earliest_occurrence_span=full_mot_spans[0],
                representative_span=full_mot_spans[0],
                full_occurrences=full_mot_spans,
                fragment_occurrences=frag_mot_spans,
                anchor_spans=unique_anchors,
                null_evaluation=null_mot,
            )
        )

    stored_melodic_catalog = (
        retained_catalog_ledger[:max_catalog_entries]
        if max_catalog_entries is not None
        else retained_catalog_ledger
    )
    stored_motor_catalog = (
        motor_catalog_ledger[:max_catalog_entries]
        if max_catalog_entries is not None
        else motor_catalog_ledger
    )
    mel_omitted = len(retained_catalog_ledger) - len(stored_melodic_catalog)
    mot_omitted = len(motor_catalog_ledger) - len(stored_motor_catalog)

    ledger = {
        "mode": "seedless_only",
        "evaluation_split": evaluation_split,
        "melodic_window_lengths": list(melodic_window_lengths),
        "motor_window_lengths": list(motor_window_lengths),
        "selection_limit_melodic": max_selected_melodic,
        "selection_limit_motor": max_selected_motor,
        "catalog_storage_limit": max_catalog_entries,
        "total_melodic_windows_scanned": total_melodic_windows_scanned,
        "total_motor_windows_scanned": total_motor_windows_scanned,
        "raw_melodic_clusters_count": len(melodic_clusters),
        "raw_motor_clusters_count": len(motor_clusters),
        "qualified_melodic_clusters_count": len(ranked_seedless_melodic),
        "melodic_selection_status_counts": melodic_status_counts,
        "melodic_catalog_recorded_count": len(stored_melodic_catalog),
        "melodic_catalog_truncated": mel_omitted > 0,
        "melodic_catalog_omitted_count": mel_omitted,
        "melodic_catalog_truncation_reason": (
            f"catalog_storage_limit={max_catalog_entries}" if mel_omitted > 0 else None
        ),
        "qualified_motor_clusters_count": len(ranked_motors),
        "motor_selection_status_counts": motor_status_counts,
        "motor_catalog_recorded_count": len(stored_motor_catalog),
        "motor_catalog_truncated": mot_omitted > 0,
        "motor_catalog_omitted_count": mot_omitted,
        "motor_catalog_truncation_reason": (
            f"catalog_storage_limit={max_catalog_entries}" if mot_omitted > 0 else None
        ),
        "selected_melodic_families_count": sum(
            1 for s in seedless_summaries if s.pattern_class == "thematic_melodic_kernel"
        ),
        "selected_motor_families_count": sum(
            1 for s in seedless_summaries if s.pattern_class == "structural_accompaniment_motor"
        ),
        "filter_rejection_counts": dict(sorted(filter_counts.items())),
        "full_candidate_cluster_catalog": stored_melodic_catalog,
        "full_motor_candidate_catalog": stored_motor_catalog,
    }
    digest_payload = json.dumps(
        [m.model_dump(mode="json") for m in seedless_summaries],
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    ledger["seedless_result_digest_sha256"] = hashlib.sha256(digest_payload).hexdigest()

    return {
        "discovered_motifs": seedless_summaries,
        "subcell_detachments": subcell_detachments,
        "search_ledger": ledger,
    }


def _detect_co_occurrences_and_role_exchanges(
    summaries: list[DiscoveredMotifSummary],
) -> tuple[list[DiscoveredMotifSummary], list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify temporal co-occurrences (MOT-14) and true reciprocal stream role exchanges (MOT-12)."""
    all_occ_items: list[tuple[str, str, ScoreCoordinateSpan]] = []
    for s in summaries:
        for sp in s.full_occurrences:
            all_occ_items.append((s.family_id, s.pattern_class, sp))

    # Map (movement_id, part_id, staff_number, voice_id, measure_mc) -> pattern_classes active
    bar_stream_roles: dict[tuple[str, str | None, int | None, str | None, int], set[str]] = (
        defaultdict(set)
    )
    for _fid, p_cls, sp in all_occ_items:
        for mc in range(sp.measure_mc_start, sp.measure_mc_end + 1):
            bar_stream_roles[(sp.movement_id, sp.part_id, sp.staff_number, sp.voice_id, mc)].add(
                p_cls
            )

    co_occurrences: list[dict[str, Any]] = []
    role_exchanges: list[dict[str, Any]] = []
    co_occ_counter: dict[str, int] = defaultdict(int)
    role_ex_counter: dict[str, int] = defaultdict(int)

    for i_idx in range(len(all_occ_items)):
        fam_a, cls_a, sp_a = all_occ_items[i_idx]
        if sp_a.onset_start_in_movement_qn is None or sp_a.end_in_movement_qn is None:
            continue
        a0 = sp_a.onset_start_in_movement_qn.as_fraction()
        a1 = sp_a.end_in_movement_qn.as_fraction()
        stream_a = (sp_a.movement_id, sp_a.part_id, sp_a.staff_number, sp_a.voice_id)

        for j_idx in range(i_idx + 1, len(all_occ_items)):
            fam_b, cls_b, sp_b = all_occ_items[j_idx]
            if fam_a == fam_b or sp_a.movement_id != sp_b.movement_id:
                continue
            stream_b = (sp_b.movement_id, sp_b.part_id, sp_b.staff_number, sp_b.voice_id)
            if stream_a == stream_b:
                continue
            if sp_b.onset_start_in_movement_qn is None or sp_b.end_in_movement_qn is None:
                continue
            b0 = sp_b.onset_start_in_movement_qn.as_fraction()
            b1 = sp_b.end_in_movement_qn.as_fraction()
            ov_start = max(a0, b0)
            ov_end = min(a1, b1)
            if ov_end - ov_start < Fraction(1, 2):
                continue

            mc_ov_start = max(sp_a.measure_mc_start, sp_b.measure_mc_start)
            mc_ov_end = min(sp_a.measure_mc_end, sp_b.measure_mc_end)
            prev_mc = mc_ov_start - 1

            # Check if Stream A and Stream B swapped melody vs accompaniment-motor roles from prev_mc!
            is_reciprocal_swap = False
            if prev_mc >= 1 and {cls_a, cls_b} == {
                "thematic_melodic_kernel",
                "structural_accompaniment_motor",
            }:
                prev_a = bar_stream_roles.get((*stream_a, prev_mc), set())
                prev_b = bar_stream_roles.get((*stream_b, prev_mc), set())
                if cls_b in prev_a and cls_a in prev_b:
                    is_reciprocal_swap = True

            rel_kind = (
                "reciprocal_role_exchange_co_occurrence"
                if is_reciprocal_swap
                else "temporal_co_occurrence"
            )
            rec = {
                "relation_kind": rel_kind,
                "family_a": fam_a,
                "family_b": fam_b,
                "movement_id": sp_a.movement_id,
                "part_a": sp_a.part_id,
                "part_b": sp_b.part_id,
                "cross_instrument_part": sp_a.part_id != sp_b.part_id,
                "staff_voice_a": f"S{sp_a.staff_number}V{sp_a.voice_id}",
                "staff_voice_b": f"S{sp_b.staff_number}V{sp_b.voice_id}",
                "measure_mc_range": [mc_ov_start, mc_ov_end],
                "overlap_duration_qn": RationalTime(ov_end - ov_start).to_compact_str(),
            }
            co_occurrences.append(rec)
            co_occ_counter[fam_a] += 1
            co_occ_counter[fam_b] += 1
            if is_reciprocal_swap:
                role_exchanges.append(rec)
                role_ex_counter[fam_a] += 1
                role_ex_counter[fam_b] += 1

    updated: list[DiscoveredMotifSummary] = []
    for s in summaries:
        updated.append(
            s.model_copy(
                update={
                    "co_occurrence_count": co_occ_counter.get(s.family_id, 0),
                    "true_role_exchange_count": role_ex_counter.get(s.family_id, 0),
                }
            )
        )
    return updated, co_occurrences, role_exchanges


def discover_and_trace_motifs(
    score: CanonicalScore,
    *,
    curated_seeds: list[MotifSeedSpec] | None = None,
    mode: DiscoveryExecutionMode = "reconciliation",
    null_trials: int = 160,
    rng_seed: int = 2601,
) -> dict[str, Any]:
    """Execute separated motif discovery/retrieval modes with symmetric null models and zero epistemic auto-promotion."""
    # Step 1: Always run pure unconditioned seedless discovery when mode is seedless_only or reconciliation
    seedless_pack = discover_seedless_motifs(
        score, null_trials=null_trials, rng_seed=rng_seed
    )
    seedless_motifs: list[DiscoveredMotifSummary] = seedless_pack["discovered_motifs"]
    subcell_detachments: list[dict[str, Any]] = seedless_pack["subcell_detachments"]
    search_ledger: dict[str, Any] = dict(seedless_pack["search_ledger"])
    search_ledger["requested_mode"] = mode

    if mode == "seedless_only" or not curated_seeds:
        final_motifs, co_occs, role_swaps = _detect_co_occurrences_and_role_exchanges(
            seedless_motifs
        )
        return {
            "discovered_motifs": final_motifs,
            "subcell_detachments": subcell_detachments,
            "simultaneous_combinations": co_occs,
            "co_occurrences": co_occs,
            "role_exchanges": role_swaps,
            "search_ledger": search_ledger,
        }

    # Step 2: Separate curated-seed retrieval stream extraction (never mutating seedless_pack!)
    preferred_notes: dict[str, str] = {}
    for sd in curated_seeds:
        if sd.note_ids and len(sd.note_ids) == len(sd.event_ids):
            for eid, nid in zip(sd.event_ids, sd.note_ids):
                preferred_notes[eid] = nid

    curated_streams = extract_movement_voice_note_streams(
        score, preferred_note_ids_by_event=preferred_notes
    )
    chord_interior = extract_chord_interior_streams(score)
    all_search_streams = {**curated_streams, **chord_interior}
    mov_order = {mv.movement_id: idx for idx, mv in enumerate(score.movements)}

    token_lookup: dict[tuple[str, str, int, str, str], StreamNoteToken] = {
        (mov_id, pid, s_num, vid, t.event_id): t
        for (mov_id, pid, s_num, vid), toks in curated_streams.items()
        for t in toks
    }

    reconciled_summaries: list[DiscoveredMotifSummary] = []
    matched_seedless_ids: set[str] = set()

    for sd in curated_seeds:
        resolved_mov = sd.movement_id or score.movements[0].movement_id
        seed_toks = [
            token_lookup[(resolved_mov, sd.part_id, sd.staff_number, sd.voice_id, eid)]
            for eid in sd.event_ids
            if (resolved_mov, sd.part_id, sd.staff_number, sd.voice_id, eid) in token_lookup
        ]
        if len(seed_toks) < 3:
            # Fallback by event_id across movements if sd.movement_id was omitted
            by_eid = {t.event_id: t for toks in curated_streams.values() for t in toks}
            seed_toks = [by_eid[eid] for eid in sd.event_ids if eid in by_eid]
        if len(seed_toks) < 3:
            continue

        s_diat = _diatonic_intervals(seed_toks)
        s_chrom = _chromatic_intervals(seed_toks)
        s_durs = [t.duration_qn for t in seed_toks]
        s_norm_d = _normalized_dur_tuple(seed_toks)
        seed_eids = {t.event_id for t in seed_toks}
        home_stream = (
            seed_toks[0].part_id,
            seed_toks[0].staff_number,
            seed_toks[0].voice_id,
        )

        converged = False
        if mode == "reconciliation":
            for sl_m in seedless_motifs:
                if sl_m.pattern_class != "thematic_melodic_kernel":
                    continue
                sl_eids = {eid for sp in sl_m.full_occurrences for eid in sp.event_ids}
                if len(seed_eids & sl_eids) >= 3:
                    converged = True
                    matched_seedless_ids.add(sl_m.family_id)

        win_len = len(seed_toks)
        occ_windows: list[list[StreamNoteToken]] = [seed_toks]

        for (_m_id, _pid, _s_num, _vid), st_toks in sorted(all_search_streams.items()):
            if len(st_toks) < win_len:
                continue
            i = 0
            while i <= len(st_toks) - win_len:
                w = st_toks[i : i + win_len]
                w_eids = {t.event_id for t in w}
                if w_eids & seed_eids:
                    i += 1
                    continue
                if _window_matches_spec(
                    win_diat_pitches=[t.sounding_diatonic for t in w],
                    win_durs=[t.duration_qn for t in w],
                    win_gaps=[t.preceding_rest_gap_qn for t in w],
                    target_diat_intervals=s_diat,
                    target_durs=s_durs,
                    target_norm_durs=s_norm_d,
                    match_mode="tolerant_seed_similarity",
                ):
                    if any({t.event_id for t in prev_w} == w_eids for prev_w in occ_windows):
                        i += 1
                        continue
                    occ_windows.append(w)
                    i += max(1, win_len - 1)
                    continue
                i += 1

        occ_windows.sort(
            key=lambda w: (
                mov_order.get(w[0].movement_id, 0),
                w[0].onset_in_movement_qn,
                w[0].part_id,
                w[0].staff_number,
                w[0].voice_id,
            )
        )

        exact_trans_cnt = sum(
            1
            for w in occ_windows
            if {t.event_id for t in w} != seed_eids and _chromatic_intervals(w) == s_chrom
        )
        exact_pr_cnt = sum(
            1
            for w in occ_windows
            if {t.event_id for t in w} != seed_eids
            and _chromatic_intervals(w) == s_chrom
            and _normalized_dur_tuple(w) == s_norm_d
        )
        adaptive_mut_cnt = max(0, len(occ_windows) - 1 - exact_trans_cnt)
        staff_voice_xfer = sum(
            1
            for w in occ_windows
            if {t.event_id for t in w} != seed_eids
            and (w[0].part_id, w[0].staff_number, w[0].voice_id) != home_stream
        )
        part_xfer_cnt = sum(
            1
            for w in occ_windows
            if {t.event_id for t in w} != seed_eids and w[0].part_id != home_stream[0]
        )

        full_covered_eids = {t.event_id for w in occ_windows for t in w}
        sub_k = min(4, len(seed_toks))
        sub_head_diat = s_diat[: sub_k - 1]
        sub_split_hits: list[list[StreamNoteToken]] = []
        if len(set(sub_head_diat)) >= 2 and not _is_pure_unidirectional_scale(sub_head_diat):
            for (_m_id, _pid, _s_num, _vid), st_toks in sorted(curated_streams.items()):
                for i in range(len(st_toks) - sub_k + 1):
                    w_sub = st_toks[i : i + sub_k]
                    if {t.event_id for t in w_sub} & full_covered_eids or _has_large_internal_gap(
                        w_sub
                    ):
                        continue
                    if _diatonic_intervals(w_sub) == sub_head_diat:
                        w_durs = [t.duration_qn for t in w_sub]
                        if not (len(set(w_durs)) == 1 and w_durs[0] <= Fraction(1, 3)):
                            sub_split_hits.append(w_sub)
                            full_covered_eids.update(t.event_id for t in w_sub)

        # STAT-01 / R-04b: Null evaluation uses the EXACT SAME all_search_streams and tolerant_seed_similarity matcher,
        # explicitly recording curated in_sample conditioning!
        null_eval = evaluate_pattern_against_null_models(
            target_diatonic_intervals=s_diat,
            target_durations=s_durs,
            streams=all_search_streams,
            match_mode="tolerant_seed_similarity",
            statistical_test_scope="pre_specified_seed_test",
            discovery_mode="reconciliation" if mode == "reconciliation" else "curated",
            evaluation_split="in_sample",
            reference_conditioning="conditioned_on_curated_reference",
            max_stat_adjustment_scope="none",
            candidate_pool_size=len(curated_seeds),
            is_motor_pattern=False,
            trials=null_trials,
            rng_seed=rng_seed,
        )

        full_spans = [_tokens_to_span(score, w) for w in occ_windows]
        frag_spans = [_tokens_to_span(score, sw) for sw in sub_split_hits]
        rep_span = _tokens_to_span(score, seed_toks)

        # MOT-05: Never auto-promote derivation_status to verified_derivation or importance to primary_thematic_nucleus!
        reconciled_summaries.append(
            DiscoveredMotifSummary(
                family_id=sd.motif_family_id,
                provenance_source="automated_deterministic",
                discovery_mode=(
                    "seedless_and_curated_reconciled"
                    if converged
                    else "curated_seed_retrieved"
                ),
                pattern_class="thematic_melodic_kernel",
                representative_pitches=[t.sounding_pitch_str for t in seed_toks],
                chromatic_intervals=list(s_chrom),
                diatonic_intervals=list(s_diat),
                durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in seed_toks],
                occurrence_count=len(full_spans),
                fragment_occurrence_count=len(frag_spans),
                exact_transposition_count=exact_trans_cnt,
                exact_pitch_and_rhythm_transposition_count=exact_pr_cnt,
                context_adaptive_mutation_count=adaptive_mut_cnt,
                subcell_split_or_combination_count=len(frag_spans),
                inner_voice_or_hand_transfer_count=staff_voice_xfer,
                cross_part_transfer_count=part_xfer_cnt,
                iid_permutation_null_expected=null_eval.iid_expected,
                context_preserving_markov_null_expected=null_eval.context_markov_expected,
                context_preserving_null_p_value=null_eval.unadjusted_p_value,
                familywise_adjusted_null_p_value=null_eval.familywise_max_stat_p_value,
                statistical_distinctiveness_score=_melodic_distinctiveness(seed_toks),
                derivation_status="plausible_derivation_hypothesis",
                compositional_importance="candidate_recurring_melodic_material",
                functional_summary=(
                    f"{sd.family_name}: {len(full_spans)} candidate full occurrences "
                    f"({exact_pr_cnt} exact pitch+rhythm, {exact_trans_cnt} exact chromatic-interval, "
                    f"{adaptive_mut_cnt} context-adaptive tonal/modal, {staff_voice_xfer} staff/voice transfers, "
                    f"{len(frag_spans)} head-fragment echoes; derivation remains hypothesis pending review)."
                ),
                earliest_occurrence_span=full_spans[0],
                representative_span=rep_span,
                full_occurrences=full_spans,
                fragment_occurrences=frag_spans,
                anchor_spans=full_spans[:10],
                null_evaluation=null_eval,
            )
        )

    if mode == "reconciliation":
        for sl_m in seedless_motifs:
            if sl_m.family_id not in matched_seedless_ids:
                reconciled_summaries.append(sl_m)

    final_motifs, co_occs, role_swaps = _detect_co_occurrences_and_role_exchanges(
        reconciled_summaries
    )
    return {
        "discovered_motifs": final_motifs,
        "subcell_detachments": subcell_detachments,
        "simultaneous_combinations": co_occs,
        "co_occurrences": co_occs,
        "role_exchanges": role_swaps,
        "search_ledger": search_ledger,
    }
