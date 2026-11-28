"""Voice-stream melodic extraction and exact interval/rhythm/context fingerprinting over CanonicalScore."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from medtner.motif.models import MotifContext, MotifStructuralExpressiveLinks
from medtner.score.models import CanonicalScore, Movement, NoteAtom, RationalTime, ScoreEvent


@dataclass(frozen=True)
class StreamNoteToken:
    """Single pitched note token extracted from a polyphonic (movement, part, staff, voice) stream."""

    part_id: str
    staff_number: int
    voice_id: str
    measure_mc: int
    measure_printed: str
    time_signature_str: str
    event_id: str
    note_id: str
    onset_in_measure_qn: Fraction
    onset_in_movement_qn: Fraction
    duration_qn: Fraction
    preceding_rest_gap_qn: Fraction
    written_pitch_str: str
    sounding_pitch_str: str
    staff_notated_pitch_str: str
    sounding_midi: int
    sounding_diatonic: int
    ottava_shift: int
    beam_state: str
    stem_direction: str
    articulations: tuple[str, ...]
    active_slur_ids: tuple[str, ...]
    external_dcml_harmonies: tuple[str, ...]
    local_dynamic: str | None = None
    hairpin_kinds: tuple[str, ...] = ()
    staff_texts: tuple[str, ...] = ()
    fermata: str = "none"
    movement_id: str = "mov_1"
    movement_number: int = 1
    global_onset_qn: Fraction = Fraction(0, 1)


def _select_melodic_note_atom(ev: ScoreEvent, preferred_note_id: str | None = None) -> NoteAtom:
    if preferred_note_id is not None:
        for na in ev.notes:
            if na.note_id == preferred_note_id:
                return na
    # Upper melodic projection rule: select highest sounding pitch in a chord
    return max(ev.notes, key=lambda n: (n.sounding_pitch.midi_number, n.sounding_pitch.diatonic_number))


def _build_movement_external_harmony_timeline(
    mov: Movement,
) -> list[tuple[Fraction, str]]:
    """Build monotonic movement-time lookup of verbatim external corpus harmony annotations."""
    entries: list[tuple[Fraction, str]] = []
    cum_qn = Fraction(0, 1)
    for m in mov.measures:
        for pm in m.part_measures:
            for st in pm.staves:
                for ta in st.timed_annotations:
                    if ta.kind == "external_harmony":
                        entries.append((cum_qn + ta.onset_in_measure_qn.as_fraction(), ta.value))
                for vc in st.voices:
                    for ev in vc.events:
                        if ev.external_harmony_labels:
                            ev_mov = ev.onset_in_movement_qn.as_fraction()
                            for eh in ev.external_harmony_labels:
                                entries.append((ev_mov, eh.raw_label))
        cum_qn += m.actual_duration_qn.as_fraction()
    entries.sort(key=lambda x: x[0])
    return entries


def _build_movement_slur_intervals(
    mov: Movement,
) -> list[tuple[str, int, str, Fraction, Fraction, str]]:
    """Index paired SlurSpans by movement onset intervals [start_mov_qn, end_mov_qn]."""
    mc_start_qn: dict[int, Fraction] = {}
    cum = Fraction(0, 1)
    for m in mov.measures:
        mc_start_qn[m.measure_mc] = cum
        cum += m.actual_duration_qn.as_fraction()

    intervals: list[tuple[str, int, str, Fraction, Fraction, str]] = []
    for sp in mov.slur_spans:
        st_mov = mc_start_qn[sp.start_measure_mc] + sp.start_onset_qn.as_fraction()
        en_mov = mc_start_qn[sp.end_measure_mc] + sp.end_onset_qn.as_fraction()
        intervals.append((sp.part_id, sp.start_staff, sp.start_voice, st_mov, en_mov, sp.slur_id))
    return intervals


def _harmonies_covering_interval(
    timeline: list[tuple[Fraction, str]],
    start_mov_qn: Fraction,
    end_mov_qn: Fraction,
) -> tuple[str, ...]:
    if not timeline:
        return ()
    active_at_start: str | None = None
    collected: list[str] = []
    for t_qn, lbl in timeline:
        if t_qn <= start_mov_qn:
            active_at_start = lbl
        elif start_mov_qn < t_qn < end_mov_qn:
            if active_at_start is not None and not collected:
                collected.append(active_at_start)
            if not collected or collected[-1] != lbl:
                collected.append(lbl)
        elif t_qn >= end_mov_qn:
            break
    if not collected and active_at_start is not None:
        collected.append(active_at_start)
    return tuple(collected)


def extract_movement_voice_note_streams(
    score: CanonicalScore,
    *,
    preferred_note_ids_by_event: dict[str, str] | None = None,
) -> dict[tuple[str, str, int, str], list[StreamNoteToken]]:
    """Extract ordered pitched note streams across ALL movements keyed by (movement_id, part_id, staff, voice)."""
    preferred_map = preferred_note_ids_by_event or {}
    streams: dict[tuple[str, str, int, str], list[StreamNoteToken]] = {}
    global_mov_base_qn = Fraction(0, 1)

    for mov in score.movements:
        harm_timeline = _build_movement_external_harmony_timeline(mov)
        slur_intervals = _build_movement_slur_intervals(mov)
        last_sounding_end_by_sv: dict[tuple[str, str, int, str], Fraction] = {}
        mov_total_qn = Fraction(0, 1)

        for m in mov.measures:
            ts_str = f"{m.time_signature.beats}/{m.time_signature.beat_type}"
            mov_total_qn += m.actual_duration_qn.as_fraction()
            for pm in m.part_measures:
                for st in pm.staves:
                    for vc in st.voices:
                        sv_key = (mov.movement_id, pm.part_id, st.staff_number, vc.voice_id)
                        bucket = streams.setdefault(sv_key, [])
                        for ev in vc.events:
                            if ev.kind in ("rest", "grace"):
                                continue
                            ev_on_m = ev.onset_in_measure_qn.as_fraction()
                            ev_on_mov = ev.onset_in_movement_qn.as_fraction()
                            ev_dur = ev.duration_qn.as_fraction()
                            prev_end = last_sounding_end_by_sv.get(sv_key, ev_on_mov)
                            gap_qn = max(Fraction(0, 1), ev_on_mov - prev_end)
                            last_sounding_end_by_sv[sv_key] = ev_on_mov + ev_dur

                            atom = _select_melodic_note_atom(ev, preferred_map.get(ev.event_id))
                            snp = atom.staff_notated_pitch or atom.written_pitch
                            note_id = atom.note_id or f"nt.{ev.event_id}.i0"

                            active_slurs = tuple(
                                sorted(
                                    {
                                        sid
                                        for (p_s, st_s, v_s, s0, s1, sid) in slur_intervals
                                        if p_s == pm.part_id
                                        and st_s == st.staff_number
                                        and v_s == vc.voice_id
                                        and s0 <= ev_on_mov <= s1
                                    }
                                )
                            )
                            harms = _harmonies_covering_interval(
                                harm_timeline, ev_on_mov, ev_on_mov + ev_dur
                            )

                            bucket.append(
                                StreamNoteToken(
                                    part_id=pm.part_id,
                                    staff_number=st.staff_number,
                                    voice_id=vc.voice_id,
                                    measure_mc=m.measure_mc,
                                    measure_printed=m.measure_printed,
                                    time_signature_str=ts_str,
                                    event_id=ev.event_id,
                                    note_id=note_id,
                                    onset_in_measure_qn=ev_on_m,
                                    onset_in_movement_qn=ev_on_mov,
                                    duration_qn=ev_dur,
                                    preceding_rest_gap_qn=gap_qn,
                                    written_pitch_str=atom.written_pitch.scientific_pitch,
                                    sounding_pitch_str=atom.sounding_pitch.scientific_pitch,
                                    staff_notated_pitch_str=snp.scientific_pitch,
                                    sounding_midi=atom.sounding_pitch.midi_number,
                                    sounding_diatonic=atom.sounding_pitch.diatonic_number,
                                    ottava_shift=atom.ottava_shift_octaves,
                                    beam_state=ev.beam_state,
                                    stem_direction=ev.stem_direction,
                                    articulations=tuple(ev.articulations),
                                    active_slur_ids=active_slurs,
                                    external_dcml_harmonies=harms,
                                    local_dynamic=ev.dynamic_context,
                                    hairpin_kinds=tuple(
                                        hp.kind for hp in ev.hairpins if hp.kind != "stop"
                                    ),
                                    staff_texts=tuple(ev.staff_text),
                                    fermata=ev.fermata,
                                    movement_id=mov.movement_id,
                                    movement_number=mov.movement_number,
                                    global_onset_qn=global_mov_base_qn + ev_on_mov,
                                )
                            )
        global_mov_base_qn += mov_total_qn

    return {k: v for k, v in streams.items() if v}


def extract_voice_note_streams(
    score: CanonicalScore,
    *,
    preferred_note_ids_by_event: dict[str, str] | None = None,
) -> dict[tuple[str, int, str], list[StreamNoteToken]]:
    """Single-movement convenience wrapper; refuses silent movement[0] truncation on multi-movement scores."""
    if len(score.movements) > 1:
        raise ValueError(
            f"CanonicalScore {score.work_id!r} has {len(score.movements)} movements; "
            "use extract_movement_voice_note_streams to avoid collapsing movements."
        )
    mov_streams = extract_movement_voice_note_streams(
        score, preferred_note_ids_by_event=preferred_note_ids_by_event
    )
    return {(pid, s_num, vid): toks for (_, pid, s_num, vid), toks in mov_streams.items()}


def compute_motif_context(tokens: list[StreamNoteToken]) -> MotifContext:
    """Compute exact pitch, interval, contour, rhythm, meter, harmony, slur, beam, and register context."""
    if not tokens:
        raise ValueError("Cannot compute MotifContext on empty token sequence.")

    midis = [t.sounding_midi for t in tokens]
    diats = [t.sounding_diatonic for t in tokens]
    chrom_ints = [midis[i + 1] - midis[i] for i in range(len(tokens) - 1)]
    diat_ints = [diats[i + 1] - diats[i] for i in range(len(tokens) - 1)]
    contour = [1 if c > 0 else (-1 if c < 0 else 0) for c in chrom_ints]

    base_dur = tokens[0].duration_qn if tokens[0].duration_qn > 0 else Fraction(1, 1)
    durs_str = [RationalTime(t.duration_qn).to_compact_str() for t in tokens]
    norm_ratios = [RationalTime(t.duration_qn / base_dur).to_compact_str() for t in tokens]
    iois_str = [
        RationalTime(tokens[i + 1].onset_in_movement_qn - tokens[i].onset_in_movement_qn).to_compact_str()
        for i in range(len(tokens) - 1)
    ]

    ext_harms: list[str] = []
    for t in tokens:
        for h in t.external_dcml_harmonies:
            if not ext_harms or ext_harms[-1] != h:
                ext_harms.append(h)

    slur_set: list[str] = []
    slurred_count = 0
    for t in tokens:
        if t.active_slur_ids:
            slurred_count += 1
            for sid in t.active_slur_ids:
                if sid not in slur_set:
                    slur_set.append(sid)

    artics_flat: list[str] = []
    for t in tokens:
        for a in t.articulations:
            if a not in artics_flat:
                artics_flat.append(a)

    first = tokens[0]
    last = tokens[-1]
    min_m = min(midis)
    max_m = max(midis)

    return MotifContext(
        movement_id=first.movement_id,
        written_pitches=[t.written_pitch_str for t in tokens],
        sounding_pitches=[t.sounding_pitch_str for t in tokens],
        staff_notated_pitches=[t.staff_notated_pitch_str for t in tokens],
        midi_pitches=midis,
        ottava_shifts=[t.ottava_shift for t in tokens],
        chromatic_intervals=chrom_ints,
        diatonic_intervals=diat_ints,
        contour_parsons=contour,
        durations_qn=durs_str,
        normalized_duration_ratios=norm_ratios,
        ioi_qn=iois_str,
        time_signature=first.time_signature_str,
        metric_onset_in_measure_qn=RationalTime(first.onset_in_measure_qn).to_compact_str(),
        spans_barline=(last.measure_mc > first.measure_mc),
        part_id=first.part_id,
        staff_number=first.staff_number,
        voice_id=first.voice_id,
        register_min_midi=min_m,
        register_max_midi=max_m,
        register_span_semitones=max_m - min_m,
        external_dcml_harmony_context=ext_harms,
        active_slur_ids=slur_set,
        phrase_slur_coverage_ratio=round(slurred_count / len(tokens), 4),
        articulations=artics_flat,
        beam_states=[t.beam_state for t in tokens],
        stem_directions=[t.stem_direction for t in tokens],
    )


def compute_structural_expressive_links(
    tokens: list[StreamNoteToken],
    *,
    following_rest_gap_qn: Fraction = Fraction(0, 1),
) -> MotifStructuralExpressiveLinks:
    """Populate observable phrase/breath/expression fields while leaving uncomputed analytical slots unspecified."""
    first = tokens[0]
    ts_parts = first.time_signature_str.split("/")
    nom_qn = Fraction(int(ts_parts[0]) * 4, int(ts_parts[1]))
    # Anacrusis pickup detection: starts in final quarter of bar and crosses barline
    is_pickup = (
        tokens[-1].measure_mc > first.measure_mc
        and first.onset_in_measure_qn >= nom_qn - Fraction(1, 1)
    )
    local_dyn = next((t.local_dynamic for t in tokens if t.local_dynamic is not None), None)
    hp_traj = [hk for t in tokens for hk in t.hairpin_kinds]
    expr_marks = list(dict.fromkeys(stx for t in tokens for stx in t.staff_texts))
    ferm_present = any(t.fermata != "none" for t in tokens)
    slur_role = (
        "slur_enclosed"
        if all(bool(t.active_slur_ids) for t in tokens)
        else "partial_slur"
        if any(bool(t.active_slur_ids) for t in tokens)
        else "unslurred"
    )
    has_pos_ottava = any(t.ottava_shift > 0 for t in tokens)
    is_quiet_dyn = (local_dyn or "").strip().lower() in ("pp", "ppp", "pppp", "pianissimo")
    if has_pos_ottava and is_quiet_dyn:
        culm_stage = "quiet_ottava_non_climax"
    elif has_pos_ottava:
        culm_stage = "climax_8va_zone"
    else:
        culm_stage = "unspecified"
    return MotifStructuralExpressiveLinks(
        phrase_position="anacrusis_head" if is_pickup else "unspecified",
        local_dynamic=local_dyn,
        hairpin_trajectory=hp_traj,
        expression_markings=expr_marks,
        breath_context={
            "preceding_rest_qn": RationalTime(first.preceding_rest_gap_qn).to_compact_str(),
            "following_rest_qn": RationalTime(following_rest_gap_qn).to_compact_str(),
            "fermata_present": ferm_present,
            "slur_boundary_role": slur_role,
        },
        affective_trajectory_ref={
            "tension_direction": "unspecified",
            "dramatic_state_id": None,
        },
        long_range_development_ref={
            "thematic_arc_id": None,
            "ottava_register_observation": "ottava_8va_active" if has_pos_ottava else "loco",
            "culmination_stage": culm_stage,
            "culmination_stage_epistemic_note": "heuristic_register_dynamic_candidate_not_established_climax",
            "cyclic_movement_target": None,
        },
    )
