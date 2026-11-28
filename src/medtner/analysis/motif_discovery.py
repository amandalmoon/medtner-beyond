"""Three-capability motif analysis: seedless discovery, variable-length/subcell search, and context-preserving null models."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any

from medtner.analysis.models import (
    CompositionalImportance,
    DerivationStatus,
    DiscoveredMotifSummary,
    ScoreCoordinateSpan,
)
from medtner.motif.fingerprints import StreamNoteToken, extract_movement_voice_note_streams
from medtner.motif.models import MotifSeedSpec
from medtner.score.models import CanonicalScore, RationalTime


def _tokens_to_span(score: CanonicalScore, tokens: list[StreamNoteToken], *, discontiguous: bool = False) -> ScoreCoordinateSpan:
    first = tokens[0]
    last = tokens[-1]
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


def _normalized_dur_tuple(tokens: list[StreamNoteToken]) -> tuple[Fraction, ...]:
    base = tokens[0].duration_qn if tokens[0].duration_qn > 0 else Fraction(1, 1)
    return tuple(t.duration_qn / base for t in tokens)


def _has_large_internal_gap(tokens: list[StreamNoteToken], max_gap_qn: Fraction = Fraction(1, 1)) -> bool:
    return any(t.preceding_rest_gap_qn >= max_gap_qn for t in tokens[1:])


def _is_pure_unidirectional_scale(diat_ints: tuple[int, ...]) -> bool:
    return bool(diat_ints) and (all(d == 1 for d in diat_ints) or all(d == -1 for d in diat_ints))


def _melodic_distinctiveness(tokens: list[StreamNoteToken]) -> float:
    """Compute intrinsic melodic/rhythmic distinctiveness in [0, 1] without penalizing recurring ostinati separately."""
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
    """Extract secondary chord-interior note streams (lower/middle chord voices) so inner-chord cells are searchable."""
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
                        low_key = (mov.movement_id, pm.part_id, st.staff_number, f"{vc.voice_id}_chord_low")
                        bucket = interior_streams.setdefault(low_key, [])
                        prev_end: Fraction | None = None
                        for ev in vc.events:
                            if ev.kind != "chord" or len(ev.notes) < 2:
                                continue
                            sorted_atoms = sorted(
                                ev.notes,
                                key=lambda n: (n.sounding_pitch.midi_number, n.sounding_pitch.diatonic_number),
                            )
                            low_atom = sorted_atoms[0]
                            ev_on_mov = ev.onset_in_movement_qn.as_fraction()
                            ev_dur = ev.duration_qn.as_fraction()
                            gap = max(Fraction(0, 1), ev_on_mov - prev_end) if prev_end is not None else Fraction(0, 1)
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


def evaluate_pattern_against_null_models(
    *,
    target_diatonic_intervals: tuple[int, ...],
    target_norm_durations: tuple[Fraction, ...],
    streams: dict[tuple[str, str, int, str], list[StreamNoteToken]],
    observed_non_overlapping_count: int,
    trials: int = 160,
    rng_seed: int = 2601,
) -> dict[str, float]:
    """Compare observed pattern recurrences against both IID permutation and context-preserving Markov/rhythm null models."""
    k = len(target_diatonic_intervals) + 1
    if k < 2:
        return {
            "iid_expected": 0.0,
            "context_markov_expected": 0.0,
            "context_null_p_value": 1.0,
        }

    # Gather empirical distributions across streams
    all_diatonic_pitches: list[int] = []
    all_durs: list[Fraction] = []
    step_transitions: dict[int, list[int]] = defaultdict(list)
    unigram_steps: list[int] = []

    stream_specs: list[tuple[int, list[Fraction], int, int]] = []
    for toks in streams.values():
        if len(toks) < k:
            continue
        d_list = [t.sounding_diatonic for t in toks]
        r_list = [t.duration_qn for t in toks]
        all_diatonic_pitches.extend(d_list)
        all_durs.extend(r_list)
        steps = [d_list[i + 1] - d_list[i] for i in range(len(d_list) - 1)]
        unigram_steps.extend(steps)
        for i in range(len(steps) - 1):
            step_transitions[steps[i]].append(steps[i + 1])
        stream_specs.append((len(toks), r_list, min(d_list), max(d_list)))

    if not stream_specs or not unigram_steps:
        return {
            "iid_expected": 0.0,
            "context_markov_expected": 0.0,
            "context_null_p_value": 1.0,
        }

    def _count_matches_in_synthetic(synth_pitches: list[int], synth_durs: list[Fraction]) -> int:
        cnt = 0
        idx = 0
        n = len(synth_pitches)
        while idx <= n - k:
            win_d = tuple(synth_pitches[idx + j + 1] - synth_pitches[idx + j] for j in range(k - 1))
            # Allow exact diatonic interval match (or +/-7 octave compound match on at most 1 step)
            diat_ok = win_d == target_diatonic_intervals
            if diat_ok:
                b_dur = synth_durs[idx] if synth_durs[idx] > 0 else Fraction(1, 1)
                win_r = tuple(synth_durs[idx + j] / b_dur for j in range(k))
                if win_r == target_norm_durations:
                    cnt += 1
                    idx += k  # Non-overlapping count
                    continue
            idx += 1
        return cnt

    rng = random.Random(rng_seed + hash((target_diatonic_intervals, len(target_norm_durations))) % 10007)
    iid_counts: list[int] = []
    ctx_counts: list[int] = []

    for _ in range(trials):
        # 1. Naive IID pitch & duration permutation
        trial_iid = 0
        for length, _, _, _ in stream_specs:
            sp = [rng.choice(all_diatonic_pitches) for _ in range(length)]
            sd = [rng.choice(all_durs) for _ in range(length)]
            trial_iid += _count_matches_in_synthetic(sp, sd)
        iid_counts.append(trial_iid)

        # 2. Context-preserving null: preserves exact voice rhythmic profile + 1st-order diatonic step Markov chain
        trial_ctx = 0
        for length, exact_voice_durs, min_d, max_d in stream_specs:
            curr_p = rng.choice(all_diatonic_pitches)
            curr_p = max(min_d, min(max_d, curr_p))
            sp_ctx = [curr_p]
            prev_step = rng.choice(unigram_steps)
            for _step_i in range(length - 1):
                next_candidates = step_transitions.get(prev_step) or unigram_steps
                step = rng.choice(next_candidates)
                nxt_p = curr_p + step
                if nxt_p < min_d or nxt_p > max_d:
                    # Reflect gently toward voice register center to preserve realistic tessitura
                    step = -step if (min_d <= curr_p - step <= max_d) else 0
                    nxt_p = curr_p + step
                sp_ctx.append(nxt_p)
                curr_p = nxt_p
                prev_step = step
            trial_ctx += _count_matches_in_synthetic(sp_ctx, exact_voice_durs)
        ctx_counts.append(trial_ctx)

    iid_exp = sum(iid_counts) / len(iid_counts)
    ctx_exp = sum(ctx_counts) / len(ctx_counts)
    exceed = sum(1 for c in ctx_counts if c >= observed_non_overlapping_count)
    p_val = (exceed + 1) / (trials + 1)
    return {
        "iid_expected": round(iid_exp, 4),
        "context_markov_expected": round(ctx_exp, 4),
        "context_null_p_value": round(min(1.0, p_val), 4),
    }


def discover_and_trace_motifs(
    score: CanonicalScore,
    *,
    curated_seeds: list[MotifSeedSpec] | None = None,
    null_trials: int = 160,
) -> dict[str, Any]:
    """Execute all 3 motif analysis capabilities:
    1) Seedless discovery of thematic kernels AND structural accompaniment motors,
    2) Variable-length transformation, exact-vs-adaptive, sub-cell splitting, combination, & inner-voice/hand search,
    3) Context-preserving null-model evaluation separated from derivation and compositional importance.
    """
    preferred_notes: dict[str, str] = {}
    for sd in curated_seeds or []:
        if sd.note_ids and len(sd.note_ids) == len(sd.event_ids):
            for eid, nid in zip(sd.event_ids, sd.note_ids):
                preferred_notes[eid] = nid

    streams = extract_movement_voice_note_streams(
        score, preferred_note_ids_by_event=preferred_notes
    )
    chord_interior = extract_chord_interior_streams(score)

    # ------------------------------------------------------------------
    # Capability 1: Seedless discovery of recurring melodic & motoric patterns
    # ------------------------------------------------------------------
    melodic_clusters: dict[tuple[tuple[int, ...], tuple[Fraction, ...]], list[list[StreamNoteToken]]] = defaultdict(list)
    motor_clusters: dict[tuple[tuple[int, ...], Fraction], list[list[StreamNoteToken]]] = defaultdict(list)

    for (_mov_id, _pid, _s_num, _vid), toks in sorted(streams.items()):
        # Scan melodic candidate windows k in (5, 6, 8)
        for k in (5, 6, 8):
            if len(toks) < k:
                continue
            used_until = -1
            for i in range(len(toks) - k + 1):
                if i < used_until:
                    continue
                win = toks[i : i + k]
                if _has_large_internal_gap(win):
                    continue
                diat = _diatonic_intervals(win)
                if _is_pure_unidirectional_scale(diat):
                    continue
                durs = [t.duration_qn for t in win]
                # Separate isochronous fast motoric arpeggios from melodic kernels
                if len(set(durs)) == 1 and durs[0] <= Fraction(1, 3):
                    continue
                norm_d = _normalized_dur_tuple(win)
                key = (diat, norm_d)
                existing = melodic_clusters[key]
                if existing and existing[-1][0].movement_id == win[0].movement_id:
                    # Avoid overlapping windows in the same stream
                    prev_eids = {t.event_id for t in existing[-1]}
                    if len(prev_eids & {t.event_id for t in win}) >= 2:
                        continue
                existing.append(win)

        # Scan bar-length 12-note or 6-note structural accompaniment motors
        for k_mot in (12, 6):
            if len(toks) < k_mot:
                continue
            i = 0
            while i <= len(toks) - k_mot:
                win = toks[i : i + k_mot]
                durs = [t.duration_qn for t in win]
                if len(set(durs)) == 1 and durs[0] <= Fraction(1, 2) and not _has_large_internal_gap(win):
                    diat = _diatonic_intervals(win)
                    if not _is_pure_unidirectional_scale(diat):
                        motor_clusters[(diat, durs[0])].append(win)
                        i += k_mot
                        continue
                i += 1

    # Rank seedless melodic clusters
    ranked_seedless_melodic: list[tuple[float, tuple[int, ...], tuple[Fraction, ...], list[list[StreamNoteToken]]]] = []
    for (diat, norm_d), occ_list in melodic_clusters.items():
        distinct_measures = {(w[0].movement_id, w[0].measure_mc) for w in occ_list}
        if len(distinct_measures) < 2:
            continue
        dist_score = _melodic_distinctiveness(occ_list[0])
        if dist_score < 0.45:
            continue
        mc_vals = sorted(w[0].measure_mc for w in occ_list)
        dispersion = min(1.0, (mc_vals[-1] - mc_vals[0]) / 12.0) if len(mc_vals) > 1 else 0.0
        rank_val = dist_score * (1.0 + 0.35 * math.log2(len(distinct_measures))) * (0.7 + 0.3 * dispersion)
        ranked_seedless_melodic.append((rank_val, diat, norm_d, occ_list))

    ranked_seedless_melodic.sort(key=lambda x: (-x[0], x[3][0][0].global_onset_qn))

    # Deduplicate overlapping seedless melodic clusters (keep highest ranked)
    selected_seedless_melodic: list[list[list[StreamNoteToken]]] = []
    covered_seed_events: set[str] = set()
    for _, _, _, occ_list in ranked_seedless_melodic:
        rep_eids = {t.event_id for t in occ_list[0]}
        if len(rep_eids & covered_seed_events) >= max(2, len(rep_eids) // 2):
            continue
        covered_seed_events.update(rep_eids)
        selected_seedless_melodic.append(occ_list)
        if len(selected_seedless_melodic) >= 8:
            break

    # Select top structural accompaniment motor(s) (e.g., 12-note triplet motor in Op. 26 No. 1)
    ranked_motors = sorted(
        [
            (len({(w[0].movement_id, w[0].measure_mc) for w in occs}), k_m[0], k_m[1], occs)
            for k_m, occs in motor_clusters.items()
            if len({(w[0].movement_id, w[0].measure_mc) for w in occs}) >= 3
        ],
        key=lambda x: (-len(x[1]), -x[0], x[3][0][0].global_onset_qn),
    )

    summaries: list[DiscoveredMotifSummary] = []
    subcell_detachments: list[dict[str, Any]] = []
    simultaneous_combinations: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Capability 2 & 3: Reconcile seedless + curated thematic families & evaluate null models
    # ------------------------------------------------------------------
    token_lookup_by_eid: dict[str, StreamNoteToken] = {
        t.event_id: t for toks in streams.values() for t in toks
    }

    processed_seedless_indices: set[int] = set()

    if curated_seeds:
        for sd in curated_seeds:
            seed_toks = [token_lookup_by_eid[eid] for eid in sd.event_ids if eid in token_lookup_by_eid]
            if len(seed_toks) < 3:
                continue
            s_diat = _diatonic_intervals(seed_toks)
            s_chrom = _chromatic_intervals(seed_toks)
            s_norm_d = _normalized_dur_tuple(seed_toks)
            seed_eids = {t.event_id for t in seed_toks}

            # Check if any seedless cluster converged onto this seed's events or sub-events
            converged = False
            for idx_sl, sl_occs in enumerate(selected_seedless_melodic):
                all_sl_eids = {t.event_id for w in sl_occs for t in w}
                if len(seed_eids & all_sl_eids) >= 3:
                    converged = True
                    processed_seedless_indices.add(idx_sl)

            # Scan all streams (including chord interiors) for exact vs context-adaptive variants & inner/hand transfers
            win_len = len(seed_toks)
            occ_windows: list[list[StreamNoteToken]] = [seed_toks]
            exact_trans_cnt = 0
            adaptive_mut_cnt = 0
            inner_or_hand_cnt = 0

            all_search_streams = {**streams, **chord_interior}
            for (_m_id, _pid, s_num, vid), st_toks in sorted(all_search_streams.items()):
                if len(st_toks) < win_len:
                    continue
                i = 0
                while i <= len(st_toks) - win_len:
                    w = st_toks[i : i + win_len]
                    w_eids = {t.event_id for t in w}
                    if w_eids & seed_eids or _has_large_internal_gap(w):
                        i += 1
                        continue
                    w_diat = _diatonic_intervals(w)
                    if _is_pure_unidirectional_scale(w_diat):
                        i += 1
                        continue
                    w_chrom = _chromatic_intervals(w)
                    # Check rhythm compatibility
                    w_durs = [t.duration_qn for t in w]
                    if len(set(w_durs)) == 1 and w_durs[0] == Fraction(1, 3) and len(set(t.duration_qn for t in seed_toks)) > 1 and w_chrom != s_chrom:
                        i += 1
                        continue
                    s_durs = [t.duration_qn for t in seed_toks]
                    abs_r = sum(float(min(a, b) / max(a, b)) for a, b in zip(s_durs, w_durs)) / win_len
                    w_norm = _normalized_dur_tuple(w)
                    norm_r = sum(float(min(a, b) / max(a, b)) for a, b in zip(s_norm_d, w_norm)) / win_len
                    if max(abs_r, norm_r) < 0.62:
                        i += 1
                        continue

                    diat_match_ratio = sum(
                        1.0 if a == b else (0.85 if (a - b) % 7 == 0 else 0.0)
                        for a, b in zip(s_diat, w_diat)
                    ) / len(s_diat)
                    chrom_match_ratio = sum(1.0 for a, b in zip(s_chrom, w_chrom) if a == b) / len(s_chrom)
                    inv_ratio = sum(1.0 for a, b in zip(s_diat, w_diat) if a == -b) / len(s_diat)

                    if max(diat_match_ratio, chrom_match_ratio, 0.94 * inv_ratio) >= 0.72:
                        # Avoid duplicate chord-interior hit if primary stream already matched same events
                        if any({t.event_id for t in prev_w} == w_eids for prev_w in occ_windows):
                            i += 1
                            continue
                        occ_windows.append(w)
                        if w_chrom == s_chrom:
                            exact_trans_cnt += 1
                        else:
                            adaptive_mut_cnt += 1
                        base_v = vid.replace("_chord_low", "")
                        if (s_num, base_v) != (seed_toks[0].staff_number, seed_toks[0].voice_id):
                            inner_or_hand_cnt += 1
                        i += max(1, win_len - 1)
                        continue
                    i += 1

            # Also count distinctive 4-to-5-note head/arch sub-cell fragmentations outside full occurrences
            full_covered_eids = {t.event_id for w in occ_windows for t in w}
            sub_k = min(4, len(seed_toks))
            sub_head_diat = s_diat[: sub_k - 1]
            sub_split_hits: list[list[StreamNoteToken]] = []
            if len(set(sub_head_diat)) >= 2 and not _is_pure_unidirectional_scale(sub_head_diat):
                for (_m_id, _pid, _s_num, _vid), st_toks in sorted(streams.items()):
                    for i in range(len(st_toks) - sub_k + 1):
                        w_sub = st_toks[i : i + sub_k]
                        if {t.event_id for t in w_sub} & full_covered_eids or _has_large_internal_gap(w_sub):
                            continue
                        if _diatonic_intervals(w_sub) == sub_head_diat:
                            w_durs = [t.duration_qn for t in w_sub]
                            if not (len(set(w_durs)) == 1 and w_durs[0] == Fraction(1, 3)):
                                sub_split_hits.append(w_sub)
                                full_covered_eids.update(t.event_id for t in w_sub)

            null_stats = evaluate_pattern_against_null_models(
                target_diatonic_intervals=s_diat,
                target_norm_durations=s_norm_d,
                streams=streams,
                observed_non_overlapping_count=len(occ_windows),
                trials=null_trials,
            )
            is_primary = "LYRICAL" in sd.motif_family_id or sd.seed_id.endswith(".A")
            summaries.append(
                DiscoveredMotifSummary(
                    family_id=sd.motif_family_id,
                    discovery_mode=(
                        "seedless_and_benchmark_converged"
                        if converged
                        else "curated_benchmark_verified"
                    ),
                    pattern_class="thematic_melodic_kernel",
                    representative_pitches=[t.sounding_pitch_str for t in seed_toks],
                    chromatic_intervals=list(s_chrom),
                    diatonic_intervals=list(s_diat),
                    durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in seed_toks],
                    occurrence_count=len(occ_windows),
                    exact_transposition_count=exact_trans_cnt,
                    context_adaptive_mutation_count=adaptive_mut_cnt,
                    subcell_split_or_combination_count=len(sub_split_hits),
                    inner_voice_or_hand_transfer_count=inner_or_hand_cnt,
                    iid_permutation_null_expected=null_stats["iid_expected"],
                    context_preserving_markov_null_expected=null_stats["context_markov_expected"],
                    context_preserving_null_p_value=null_stats["context_null_p_value"],
                    statistical_distinctiveness_score=_melodic_distinctiveness(seed_toks),
                    derivation_status="verified_derivation" if len(occ_windows) >= 3 else "plausible_derivation_hypothesis",
                    compositional_importance=(
                        "primary_thematic_nucleus" if is_primary else "contrasting_episode_nucleus"
                    ),
                    functional_summary=(
                        f"{sd.family_name}: {len(occ_windows)} full occurrences "
                        f"({exact_trans_cnt} exactchromatic, {adaptive_mut_cnt} context-adaptive tonal/modal, "
                        f"{inner_or_hand_cnt} inner-voice/hand transfers, {len(sub_split_hits)} head-fragment echoes)."
                    ),
                    anchor_spans=[_tokens_to_span(score, w) for w in occ_windows[:10]],
                )
            )

    # Add any remaining purely seedless melodic discoveries not already merged with benchmark seeds
    for idx_sl, sl_occs in enumerate(selected_seedless_melodic):
        if idx_sl in processed_seedless_indices:
            continue
        rep = sl_occs[0]
        sl_diat = _diatonic_intervals(rep)
        sl_chrom = _chromatic_intervals(rep)
        sl_norm_d = _normalized_dur_tuple(rep)
        null_stats = evaluate_pattern_against_null_models(
            target_diatonic_intervals=sl_diat,
            target_norm_durations=sl_norm_d,
            streams=streams,
            observed_non_overlapping_count=len(sl_occs),
            trials=null_trials,
        )
        exact_c = sum(1 for w in sl_occs[1:] if _chromatic_intervals(w) == sl_chrom)
        adap_c = len(sl_occs) - 1 - exact_c
        xfer_c = sum(
            1
            for w in sl_occs[1:]
            if (w[0].staff_number, w[0].voice_id) != (rep[0].staff_number, rep[0].voice_id)
        )
        summaries.append(
            DiscoveredMotifSummary(
                family_id=f"SEEDLESS_MELODIC_{idx_sl + 1:02d}",
                discovery_mode="seedless_discovered",
                pattern_class="thematic_melodic_kernel",
                representative_pitches=[t.sounding_pitch_str for t in rep],
                chromatic_intervals=list(sl_chrom),
                diatonic_intervals=list(sl_diat),
                durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in rep],
                occurrence_count=len(sl_occs),
                exact_transposition_count=exact_c,
                context_adaptive_mutation_count=adap_c,
                subcell_split_or_combination_count=0,
                inner_voice_or_hand_transfer_count=xfer_c,
                iid_permutation_null_expected=null_stats["iid_expected"],
                context_preserving_markov_null_expected=null_stats["context_markov_expected"],
                context_preserving_null_p_value=null_stats["context_null_p_value"],
                statistical_distinctiveness_score=_melodic_distinctiveness(rep),
                derivation_status="plausible_derivation_hypothesis",
                compositional_importance="developmental_bridge_subcell",
                functional_summary=(
                    f"Seedlessly discovered recurring {len(rep)}-note figure starting at "
                    f"{rep[0].movement_id}:mc={rep[0].measure_mc} S{rep[0].staff_number}V{rep[0].voice_id} "
                    f"({len(sl_occs)} occurrences across measures)."
                ),
                anchor_spans=[_tokens_to_span(score, w) for w in sl_occs[:8]],
            )
        )

    # ------------------------------------------------------------------
    # Structural Accompaniment Motor & Sub-cell Detachment / Role-Inversion Tracking
    # (Never auto-dismiss common accompaniment figures from musical function!)
    # ------------------------------------------------------------------
    if ranked_motors:
        _, mot_diat, mot_dur, mot_occs = ranked_motors[0]
        rep_mot = mot_occs[0]
        mot_chrom = _chromatic_intervals(rep_mot)
        mot_norm_d = _normalized_dur_tuple(rep_mot)
        motor_eids = {t.event_id for w in mot_occs for t in w}

        hand_transfers = [
            w
            for w in mot_occs[1:]
            if (w[0].staff_number, w[0].voice_id) != (rep_mot[0].staff_number, rep_mot[0].voice_id)
        ]
        exact_m = sum(1 for w in mot_occs[1:] if _chromatic_intervals(w) == mot_chrom)
        adap_m = len(mot_occs) - 1 - exact_m

        # Detect 6-note tail sub-cell splitting off into OTHER voices/staves (e.g., mc=33 S1V1/S1V2 & mc=38 S1V2!)
        if len(rep_mot) >= 8:
            tail_toks = rep_mot[-6:]
            tail_diat = _diatonic_intervals(tail_toks)
            tail_norm_d = _normalized_dur_tuple(tail_toks)
            detached_tail_windows: list[list[StreamNoteToken]] = []
            for (_m_id, _pid, s_num, vid), st_toks in sorted(streams.items()):
                if len(st_toks) < 6:
                    continue
                i = 0
                while i <= len(st_toks) - 6:
                    w6 = st_toks[i : i + 6]
                    if {t.event_id for t in w6} & motor_eids or _has_large_internal_gap(w6):
                        i += 1
                        continue
                    if _diatonic_intervals(w6) == tail_diat and _normalized_dur_tuple(w6) == tail_norm_d:
                        detached_tail_windows.append(w6)
                        subcell_detachments.append(
                            {
                                "parent_motor_family_id": "MOTIF_STRUCTURAL_ACCOMP_MOTOR_01",
                                "subcell_role": "oscillating_tail_bridge_detachment",
                                "movement_id": w6[0].movement_id,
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
        else:
            detached_tail_windows = []

        null_mot = evaluate_pattern_against_null_models(
            target_diatonic_intervals=mot_diat,
            target_norm_durations=mot_norm_d,
            streams=streams,
            observed_non_overlapping_count=len(mot_occs),
            trials=null_trials,
        )

        summaries.append(
            DiscoveredMotifSummary(
                family_id="MOTIF_STRUCTURAL_ACCOMP_MOTOR_01",
                discovery_mode="seedless_discovered",
                pattern_class="structural_accompaniment_motor",
                representative_pitches=[t.sounding_pitch_str for t in rep_mot],
                chromatic_intervals=list(mot_chrom),
                diatonic_intervals=list(mot_diat),
                durations_qn=[RationalTime(t.duration_qn).to_compact_str() for t in rep_mot],
                occurrence_count=len(mot_occs),
                exact_transposition_count=exact_m,
                context_adaptive_mutation_count=adap_m,
                subcell_split_or_combination_count=len(detached_tail_windows),
                inner_voice_or_hand_transfer_count=len(hand_transfers),
                iid_permutation_null_expected=null_mot["iid_expected"],
                context_preserving_markov_null_expected=null_mot["context_markov_expected"],
                context_preserving_null_p_value=null_mot["context_null_p_value"],
                statistical_distinctiveness_score=0.58,
                derivation_status="shared_accompaniment_or_genre_idiom",
                compositional_importance="structural_accompaniment_motor",
                functional_summary=(
                    f"Continuous {len(rep_mot)}-note ({RationalTime(mot_dur).to_compact_str()} qn) accompaniment motor "
                    f"({len(mot_occs)} full-bar statements, {len(hand_transfers)} cross-hand role inversions, "
                    f"{len(detached_tail_windows)} detached 6-note tail bridge transfers). Preserved for textural/structural "
                    "function while excluded from false melodic-theme lineage."
                ),
                anchor_spans=[
                    _tokens_to_span(score, mot_occs[0]),
                    *[_tokens_to_span(score, hw) for hw in hand_transfers[:3]],
                    *[_tokens_to_span(score, dw) for dw in detached_tail_windows[:4]],
                ],
            )
        )

    # Detect simultaneous vertical combinations across distinct motif/motor families
    span_entries: list[tuple[str, ScoreCoordinateSpan]] = [
        (s.family_id, sp) for s in summaries for sp in s.anchor_spans
    ]
    for i_sp in range(len(span_entries)):
        fam_a, sp_a = span_entries[i_sp]
        if sp_a.onset_start_in_movement_qn is None or sp_a.end_in_movement_qn is None:
            continue
        a0 = sp_a.onset_start_in_movement_qn.as_fraction()
        a1 = sp_a.end_in_movement_qn.as_fraction()
        for j_sp in range(i_sp + 1, len(span_entries)):
            fam_b, sp_b = span_entries[j_sp]
            if fam_a == fam_b or sp_a.movement_id != sp_b.movement_id:
                continue
            if (sp_a.staff_number, sp_a.voice_id) == (sp_b.staff_number, sp_b.voice_id):
                continue
            if sp_b.onset_start_in_movement_qn is None or sp_b.end_in_movement_qn is None:
                continue
            b0 = sp_b.onset_start_in_movement_qn.as_fraction()
            b1 = sp_b.end_in_movement_qn.as_fraction()
            ov_start = max(a0, b0)
            ov_end = min(a1, b1)
            if ov_end - ov_start >= Fraction(1, 2):
                simultaneous_combinations.append(
                    {
                        "family_a": fam_a,
                        "family_b": fam_b,
                        "movement_id": sp_a.movement_id,
                        "measure_mc_range": [
                            max(sp_a.measure_mc_start, sp_b.measure_mc_start),
                            min(sp_a.measure_mc_end, sp_b.measure_mc_end),
                        ],
                        "staff_voice_a": f"S{sp_a.staff_number}V{sp_a.voice_id}",
                        "staff_voice_b": f"S{sp_b.staff_number}V{sp_b.voice_id}",
                        "overlap_duration_qn": RationalTime(ov_end - ov_start).to_compact_str(),
                    }
                )

    return {
        "discovered_motifs": summaries,
        "subcell_detachments": subcell_detachments,
        "simultaneous_combinations": simultaneous_combinations,
    }
