"""Semantic musical equivalence comparator with endpoint-graph spans and formal 13-dimension specs."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from medtner.exceptions import RoundTripMismatchError
from medtner.score.models import (
    CanonicalScore,
    HairpinSpan,
    Movement,
    PedalSpan,
    RationalTime,
    ScoreEvent,
    SlurSpan,
)


class VoiceMismatchEntry(BaseModel):
    """Single voice/staff assignment discrepancy between original and reconstructed score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    part_id: str
    measure_mc: int
    measure_printed: str
    onset_qn: str
    pitches: list[str]
    expected_staff: int
    expected_voice: str
    actual_staff: int | None
    actual_voice: str | None
    detail: str


class SemanticMismatch(BaseModel):
    """Detailed semantic discrepancy record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: str
    part_id: str | None = None
    measure_mc: int | None = None
    measure_printed: str | None = None
    staff_number: int | None = None
    voice_id: str | None = None
    onset_qn: str | None = None
    expected: Any = None
    actual: Any = None


class DimensionSpecification(BaseModel):
    """Formal audit specification for one semantic round-trip dimension."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension_id: str
    definition: str
    denominator_count: int
    denominator_unit: str
    comparison_key: str
    tolerance: str = "0 (exact symbolic equality)"
    excluded_items: list[str] = Field(default_factory=list)
    mismatch_count: int = 0


class RoundTripReport(BaseModel):
    """Structured report of semantic round-trip verification across 13 formally specified dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_name: str = "medtner.roundtrip_report"
    schema_version: str = "1.1.0"
    passed: bool
    work_id: str
    edition_id: str
    score_version_id: str
    source_file_sha256: str | None
    summary_counts: dict[str, int]
    dimension_specifications: list[DimensionSpecification] = Field(default_factory=list)
    voice_mismatch_report: dict[str, Any]
    mismatches: list[SemanticMismatch] = Field(default_factory=list)
    diagnostics_summary: dict[str, Any] = Field(default_factory=dict)

    def assert_passed(self) -> None:
        if not self.passed:
            preview = "; ".join(
                f"[{m.category} mc={m.measure_mc} onset={m.onset_qn}] exp={m.expected!r} got={m.actual!r}"
                for m in self.mismatches[:8]
            )
            raise RoundTripMismatchError(
                f"Semantic round-trip failed for {self.work_id} ({self.edition_id}): "
                f"counts={self.summary_counts}; sample={preview}"
            )


def _sorted_note_signature(ev: ScoreEvent) -> list[tuple]:
    """Canonical ordering of noteheads verifying 4-way pitch, ties, accidentals, and cross-staff."""
    return sorted(
        (
            n.written_pitch.midi_number,
            n.sounding_pitch.midi_number,
            n.written_pitch.scientific_pitch,
            n.sounding_pitch.scientific_pitch,
            (n.staff_notated_pitch or n.written_pitch).scientific_pitch,
            n.ottava_shift_octaves,
            n.tie,
            (
                (n.accidental_display.alter_name, n.accidental_display.role, n.accidental_display.bracket_style)
                if n.accidental_display is not None
                else None
            ),
            n.staff_override,
            n.string_number,
            n.bowing,
        )
        for n in ev.notes
    )


def _has_complete_locator(ev: ScoreEvent, require_sha256: bool) -> bool:
    if not ev.witness_locators:
        return False
    loc = ev.witness_locators[0]
    if not loc.edition_id or not loc.score_version_id:
        return False
    if loc.part_id is None or loc.staff_number is None or loc.voice_id is None:
        return False
    if loc.source_measure_mc < 1 or not loc.source_measure_printed:
        return False
    if loc.source_onset_in_measure_qn is None:
        return False
    if require_sha256 and not loc.source_file_sha256:
        return False
    return True


def _effective_slur_spans(mov: Movement) -> list[SlurSpan]:
    """Return explicit Movement.slur_spans or derive paired slur arcs from event markers."""
    if mov.slur_spans:
        return list(mov.slur_spans)
    open_slurs: dict[tuple[str, int], tuple[str, int, str, int, Fraction, str]] = {}
    spans: list[SlurSpan] = []
    seq = 0
    for m in mov.measures:
        for pm in m.part_measures:
            for st in pm.staves:
                for vc in st.voices:
                    for ev in vc.events:
                        on_q = ev.onset_in_measure_qn.as_fraction()
                        for sl in ev.slurs:
                            key = (pm.part_id, sl.number)
                            if sl.boundary == "start":
                                open_slurs[key] = (
                                    sl.slur_id,
                                    st.staff_number,
                                    vc.voice_id,
                                    m.measure_mc,
                                    on_q,
                                    ev.event_id,
                                )
                            elif sl.boundary == "stop" and key in open_slurs:
                                sid, st_s, st_v, st_mc, st_on, st_ev = open_slurs.pop(key)
                                seq += 1
                                spans.append(
                                    SlurSpan(
                                        slur_id=f"{sid}.{seq}",
                                        part_id=pm.part_id,
                                        start_staff=st_s,
                                        start_voice=st_v,
                                        start_measure_mc=st_mc,
                                        start_onset_qn=RationalTime(st_on),
                                        start_event_id=st_ev,
                                        end_staff=st.staff_number,
                                        end_voice=vc.voice_id,
                                        end_measure_mc=m.measure_mc,
                                        end_onset_qn=RationalTime(on_q),
                                        end_event_id=ev.event_id,
                                    )
                                )
    return spans


def _effective_hairpin_spans(mov: Movement) -> list[HairpinSpan]:
    """Return explicit Movement.hairpin_spans or derive paired hairpin scopes from event markers."""
    if mov.hairpin_spans:
        return list(mov.hairpin_spans)
    open_hp: dict[tuple[str, int, str, int], tuple[str, str | None, str, int, Fraction, str]] = {}
    spans: list[HairpinSpan] = []
    seq = 0
    for m in mov.measures:
        for pm in m.part_measures:
            for st in pm.staves:
                for vc in st.voices:
                    for ev in vc.events:
                        on_q = ev.onset_in_measure_qn.as_fraction()
                        for hp in ev.hairpins:
                            eff_v = (
                                (hp.voice_id or vc.voice_id)
                                if hp.voice_scope == "voice_specific"
                                else None
                            )
                            v_key = eff_v or "*"
                            key = (pm.part_id, st.staff_number, v_key, hp.number)
                            if hp.kind in ("crescendo", "diminuendo"):
                                open_hp[key] = (
                                    hp.kind,
                                    eff_v,
                                    hp.voice_scope,
                                    m.measure_mc,
                                    on_q,
                                    ev.event_id,
                                )
                            elif hp.kind == "stop":
                                popped = open_hp.pop(key, None)
                                if popped is None:
                                    for ck in list(open_hp.keys()):
                                        if (
                                            ck[0] == pm.part_id
                                            and ck[1] == st.staff_number
                                            and ck[3] == hp.number
                                        ):
                                            popped = open_hp.pop(ck)
                                            break
                                if popped is not None:
                                    k_orig, orig_v, orig_scp, st_mc, st_on, st_ev = popped
                                    seq += 1
                                    spans.append(
                                        HairpinSpan(
                                            span_id=f"hp.derived.{seq}",
                                            part_id=pm.part_id,
                                            staff_number=st.staff_number,
                                            voice_id=orig_v,
                                            voice_scope=orig_scp,  # type: ignore[arg-type]
                                            kind=k_orig,  # type: ignore[arg-type]
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=m.measure_mc,
                                            end_onset_qn=RationalTime(on_q),
                                            end_event_id=ev.event_id,
                                        )
                                    )
    return spans


def _effective_pedal_spans(mov: Movement) -> list[PedalSpan]:
    """Return explicit Movement.pedal_spans or derive paired pedal spans from event markers/states."""
    if mov.pedal_spans:
        return list(mov.pedal_spans)
    open_ped: dict[tuple[str, int], tuple[int, Fraction, str]] = {}
    spans: list[PedalSpan] = []
    seq = 0
    for m in mov.measures:
        for pm in m.part_measures:
            for st in pm.staves:
                key = (pm.part_id, st.staff_number)
                for vc in st.voices:
                    for ev in vc.events:
                        on_q = ev.onset_in_measure_qn.as_fraction()
                        end_q = on_q + ev.duration_qn.as_fraction()
                        if ev.pedal_markers:
                            for pm_m in ev.pedal_markers:
                                if pm_m.kind == "start":
                                    open_ped[key] = (m.measure_mc, on_q, ev.event_id)
                                elif pm_m.kind == "change":
                                    if key in open_ped:
                                        st_mc, st_on, st_ev = open_ped.pop(key)
                                        seq += 1
                                        spans.append(
                                            PedalSpan(
                                                span_id=f"ped.derived.{seq}",
                                                part_id=pm.part_id,
                                                staff_number=st.staff_number,
                                                start_measure_mc=st_mc,
                                                start_onset_qn=RationalTime(st_on),
                                                start_event_id=st_ev,
                                                end_measure_mc=m.measure_mc,
                                                end_onset_qn=RationalTime(on_q),
                                                end_event_id=ev.event_id,
                                            )
                                        )
                                    open_ped[key] = (m.measure_mc, on_q, ev.event_id)
                                elif pm_m.kind == "stop" and key in open_ped:
                                    st_mc, st_on, st_ev = open_ped.pop(key)
                                    stop_q = on_q if pm_m.placement == "before" else end_q
                                    seq += 1
                                    spans.append(
                                        PedalSpan(
                                            span_id=f"ped.derived.{seq}",
                                            part_id=pm.part_id,
                                            staff_number=st.staff_number,
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=m.measure_mc,
                                            end_onset_qn=RationalTime(stop_q),
                                            end_event_id=ev.event_id,
                                        )
                                    )
                        elif ev.pedal_state != "none":
                            if ev.pedal_state in ("down", "half"):
                                open_ped[key] = (m.measure_mc, on_q, ev.event_id)
                            elif ev.pedal_state == "change":
                                if key in open_ped:
                                    st_mc, st_on, st_ev = open_ped.pop(key)
                                    seq += 1
                                    spans.append(
                                        PedalSpan(
                                            span_id=f"ped.derived.{seq}",
                                            part_id=pm.part_id,
                                            staff_number=st.staff_number,
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=m.measure_mc,
                                            end_onset_qn=RationalTime(on_q),
                                            end_event_id=ev.event_id,
                                        )
                                    )
                                open_ped[key] = (m.measure_mc, on_q, ev.event_id)
                            elif ev.pedal_state == "up" and key in open_ped:
                                st_mc, st_on, st_ev = open_ped.pop(key)
                                seq += 1
                                spans.append(
                                    PedalSpan(
                                        span_id=f"ped.derived.{seq}",
                                        part_id=pm.part_id,
                                        staff_number=st.staff_number,
                                        start_measure_mc=st_mc,
                                        start_onset_qn=RationalTime(st_on),
                                        start_event_id=st_ev,
                                        end_measure_mc=m.measure_mc,
                                        end_onset_qn=RationalTime(end_q),
                                        end_event_id=ev.event_id,
                                    )
                                )
    return spans


def compare_canonical_scores(
    original: CanonicalScore,
    reconstructed: CanonicalScore,
    *,
    require_source_sha256: bool = True,
) -> RoundTripReport:
    """Verify deep semantic equivalence between original and reconstructed CanonicalScore."""
    mismatches: list[SemanticMismatch] = []
    voice_mismatches: list[VoiceMismatchEntry] = []

    counters: dict[str, int] = {
        "measures_compared": 0,
        "parts_compared": len(original.parts),
        "original_pitched_events": 0,
        "reconstructed_pitched_events": 0,
        "original_noteheads": 0,
        "reconstructed_noteheads": 0,
        "original_rest_events": 0,
        "reconstructed_rest_events": 0,
        "slur_spans_compared": 0,
        "hairpin_spans_compared": 0,
        "ottava_spans_compared": 0,
        "pedal_spans_compared": 0,
        "measure_structure_mismatches": 0,
        "part_transposition_mismatches": 0,
        "unexplained_pitch_changes": 0,
        "enharmonic_spelling_mismatches": 0,
        "ottava_or_notated_pitch_mismatches": 0,
        "unexplained_duration_changes": 0,
        "voice_mismatches": 0,
        "tie_mismatches": 0,
        "slur_mismatches": 0,
        "tuplet_mismatches": 0,
        "articulation_accent_beam_stem_mismatches": 0,
        "articulation_accent_mismatches": 0,
        "ornament_grace_mismatches": 0,
        "dynamic_pedal_mismatches": 0,
        "missing_source_locators": 0,
        "rest_event_differences": 0,
    }

    def add_mismatch(
        category: str,
        counter_key: str,
        *,
        part_id: str | None = None,
        mc: int | None = None,
        mn: str | None = None,
        staff: int | None = None,
        voice: str | None = None,
        onset: str | None = None,
        expected: Any = None,
        actual: Any = None,
    ) -> None:
        counters[counter_key] += 1
        if counter_key == "articulation_accent_beam_stem_mismatches":
            counters["articulation_accent_mismatches"] += 1
        if len(mismatches) < 250:
            mismatches.append(
                SemanticMismatch(
                    category=category,
                    part_id=part_id,
                    measure_mc=mc,
                    measure_printed=mn,
                    staff_number=staff,
                    voice_id=voice,
                    onset_qn=onset,
                    expected=expected,
                    actual=actual,
                )
            )

    # 1. Compare Part & Transposition definitions
    orig_parts = {p.part_id: p for p in original.parts}
    rec_parts = {p.part_id: p for p in reconstructed.parts}
    if list(orig_parts.keys()) != list(rec_parts.keys()):
        add_mismatch(
            "part_ids",
            "part_transposition_mismatches",
            expected=list(orig_parts.keys()),
            actual=list(rec_parts.keys()),
        )

    for pid, op in orig_parts.items():
        rp = rec_parts.get(pid)
        if rp is None:
            continue
        if op.staves_count != rp.staves_count or op.transposition != rp.transposition:
            add_mismatch(
                "part_transposition",
                "part_transposition_mismatches",
                part_id=pid,
                expected={
                    "staves": op.staves_count,
                    "transposition": op.transposition.model_dump(),
                },
                actual={
                    "staves": rp.staves_count,
                    "transposition": rp.transposition.model_dump(),
                },
            )

    total_voice_checked = 0
    if len(original.movements) != len(reconstructed.movements):
        add_mismatch(
            "movement_count",
            "measure_structure_mismatches",
            expected=len(original.movements),
            actual=len(reconstructed.movements),
        )

    paired_mov_count = min(len(original.movements), len(reconstructed.movements))
    for mov_idx in range(paired_mov_count):
        orig_mov = original.movements[mov_idx]
        rec_mov = reconstructed.movements[mov_idx]
        mov_prefix = "" if len(original.movements) == 1 else f"{orig_mov.movement_id}:"

        if (
            orig_mov.movement_id != rec_mov.movement_id
            or orig_mov.movement_number != rec_mov.movement_number
            or orig_mov.attacca_next != rec_mov.attacca_next
        ):
            add_mismatch(
                f"{mov_prefix}movement_header",
                "measure_structure_mismatches",
                expected={
                    "movement_id": orig_mov.movement_id,
                    "movement_number": orig_mov.movement_number,
                    "attacca_next": orig_mov.attacca_next,
                },
                actual={
                    "movement_id": rec_mov.movement_id,
                    "movement_number": rec_mov.movement_number,
                    "attacca_next": rec_mov.attacca_next,
                },
            )

        if len(orig_mov.measures) != len(rec_mov.measures):
            add_mismatch(
                f"{mov_prefix}measure_count",
                "measure_structure_mismatches",
                expected=len(orig_mov.measures),
                actual=len(rec_mov.measures),
            )

        # 2. Span-level Endpoint & Scope Comparisons per movement
        counters["ottava_spans_compared"] += len(orig_mov.ottava_spans)
        orig_otv_keys = Counter(
            (
                s.part_id,
                s.staff_number,
                s.subtype,
                s.octave_shift,
                s.start_measure_mc,
                s.start_onset_qn.as_fraction(),
                s.end_measure_mc,
                s.end_onset_qn.as_fraction(),
            )
            for s in orig_mov.ottava_spans
        )
        rec_otv_keys = Counter(
            (
                s.part_id,
                s.staff_number,
                s.subtype,
                s.octave_shift,
                s.start_measure_mc,
                s.start_onset_qn.as_fraction(),
                s.end_measure_mc,
                s.end_onset_qn.as_fraction(),
            )
            for s in rec_mov.ottava_spans
        )
        for k_otv, diff_c in (orig_otv_keys - rec_otv_keys).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}ottava_span_missing",
                    "ottava_or_notated_pitch_mismatches",
                    part_id=k_otv[0],
                    staff=k_otv[1],
                    mc=k_otv[4],
                    onset=str(k_otv[5]),
                    expected=str(k_otv),
                    actual=None,
                )
        for k_otv, diff_c in (rec_otv_keys - orig_otv_keys).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}ottava_span_extra",
                    "ottava_or_notated_pitch_mismatches",
                    part_id=k_otv[0],
                    staff=k_otv[1],
                    mc=k_otv[4],
                    onset=str(k_otv[5]),
                    expected=None,
                    actual=str(k_otv),
                )

        # Slur comparison by endpoint connectivity (NOT raw XML slur number!)
        orig_slur_list = _effective_slur_spans(orig_mov)
        rec_slur_list = _effective_slur_spans(rec_mov)
        counters["slur_spans_compared"] += len(orig_slur_list)
        orig_slur_arcs = Counter(
            (
                s.part_id,
                s.start_staff,
                s.start_voice,
                s.start_measure_mc,
                s.start_onset_qn.as_fraction(),
                s.end_staff,
                s.end_voice,
                s.end_measure_mc,
                s.end_onset_qn.as_fraction(),
            )
            for s in orig_slur_list
        )
        rec_slur_arcs = Counter(
            (
                s.part_id,
                s.start_staff,
                s.start_voice,
                s.start_measure_mc,
                s.start_onset_qn.as_fraction(),
                s.end_staff,
                s.end_voice,
                s.end_measure_mc,
                s.end_onset_qn.as_fraction(),
            )
            for s in rec_slur_list
        )
        for arc, diff_c in (orig_slur_arcs - rec_slur_arcs).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}slur_endpoint_connectivity_missing",
                    "slur_mismatches",
                    part_id=arc[0],
                    staff=arc[1],
                    voice=arc[2],
                    mc=arc[3],
                    onset=str(arc[4]),
                    expected=f"start=(s{arc[1]}v{arc[2]} mc={arc[3]} @{arc[4]}) -> end=(s{arc[5]}v{arc[6]} mc={arc[7]} @{arc[8]})",
                    actual=None,
                )
        for arc, diff_c in (rec_slur_arcs - orig_slur_arcs).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}slur_endpoint_connectivity_extra",
                    "slur_mismatches",
                    part_id=arc[0],
                    staff=arc[1],
                    voice=arc[2],
                    mc=arc[3],
                    onset=str(arc[4]),
                    expected=None,
                    actual=f"start=(s{arc[1]}v{arc[2]} mc={arc[3]} @{arc[4]}) -> end=(s{arc[5]}v{arc[6]} mc={arc[7]} @{arc[8]})",
                )

        # Hairpin comparison by (part_id, staff_number, voice_id_if_voice_specific, voice_scope, kind, start_mc, start_onset, end_mc, end_onset)
        orig_hp_list = _effective_hairpin_spans(orig_mov)
        rec_hp_list = _effective_hairpin_spans(rec_mov)
        counters["hairpin_spans_compared"] += len(orig_hp_list)
        orig_hp_scopes = Counter(
            (
                h.part_id,
                h.staff_number,
                h.voice_id if h.voice_scope == "voice_specific" else None,
                h.voice_scope,
                h.kind,
                h.start_measure_mc,
                h.start_onset_qn.as_fraction(),
                h.end_measure_mc,
                h.end_onset_qn.as_fraction(),
            )
            for h in orig_hp_list
        )
        rec_hp_scopes = Counter(
            (
                h.part_id,
                h.staff_number,
                h.voice_id if h.voice_scope == "voice_specific" else None,
                h.voice_scope,
                h.kind,
                h.start_measure_mc,
                h.start_onset_qn.as_fraction(),
                h.end_measure_mc,
                h.end_onset_qn.as_fraction(),
            )
            for h in rec_hp_list
        )
        for hp_s, diff_c in (orig_hp_scopes - rec_hp_scopes).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}hairpin_effective_scope_missing",
                    "dynamic_pedal_mismatches",
                    part_id=hp_s[0],
                    staff=hp_s[1],
                    voice=hp_s[2],
                    mc=hp_s[5],
                    onset=str(hp_s[6]),
                    expected=f"{hp_s[4]}({hp_s[3]}:{hp_s[2]}) mc={hp_s[5]}@{hp_s[6]}..mc={hp_s[7]}@{hp_s[8]}",
                    actual=None,
                )
        for hp_s, diff_c in (rec_hp_scopes - orig_hp_scopes).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}hairpin_effective_scope_extra",
                    "dynamic_pedal_mismatches",
                    part_id=hp_s[0],
                    staff=hp_s[1],
                    voice=hp_s[2],
                    mc=hp_s[5],
                    onset=str(hp_s[6]),
                    expected=None,
                    actual=f"{hp_s[4]}({hp_s[3]}:{hp_s[2]}) mc={hp_s[5]}@{hp_s[6]}..mc={hp_s[7]}@{hp_s[8]}",
                )

        # Pedal span comparison by (part_id, staff_number, start_mc, start_onset, end_mc, end_onset)
        orig_ped_list = _effective_pedal_spans(orig_mov)
        rec_ped_list = _effective_pedal_spans(rec_mov)
        counters["pedal_spans_compared"] += len(orig_ped_list)
        orig_ped_scopes = Counter(
            (
                p.part_id,
                p.staff_number,
                p.start_measure_mc,
                p.start_onset_qn.as_fraction(),
                p.end_measure_mc,
                p.end_onset_qn.as_fraction(),
            )
            for p in orig_ped_list
        )
        rec_ped_scopes = Counter(
            (
                p.part_id,
                p.staff_number,
                p.start_measure_mc,
                p.start_onset_qn.as_fraction(),
                p.end_measure_mc,
                p.end_onset_qn.as_fraction(),
            )
            for p in rec_ped_list
        )
        for pd_s, diff_c in (orig_ped_scopes - rec_ped_scopes).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}pedal_span_missing",
                    "dynamic_pedal_mismatches",
                    part_id=pd_s[0],
                    staff=pd_s[1],
                    mc=pd_s[2],
                    onset=str(pd_s[3]),
                    expected=f"pedal mc={pd_s[2]}@{pd_s[3]}..mc={pd_s[4]}@{pd_s[5]}",
                    actual=None,
                )
        for pd_s, diff_c in (rec_ped_scopes - orig_ped_scopes).items():
            for _ in range(diff_c):
                add_mismatch(
                    f"{mov_prefix}pedal_span_extra",
                    "dynamic_pedal_mismatches",
                    part_id=pd_s[0],
                    staff=pd_s[1],
                    mc=pd_s[2],
                    onset=str(pd_s[3]),
                    expected=None,
                    actual=f"pedal mc={pd_s[2]}@{pd_s[3]}..mc={pd_s[4]}@{pd_s[5]}",
                )

        paired_count = min(len(orig_mov.measures), len(rec_mov.measures))
        counters["measures_compared"] += paired_count

        for m_idx in range(paired_count):
            om = orig_mov.measures[m_idx]
            rm = rec_mov.measures[m_idx]
            mc = om.measure_mc
            mn = om.measure_printed

            if (
                om.measure_mc != rm.measure_mc
                or om.measure_printed != rm.measure_printed
                or om.is_anacrusis != rm.is_anacrusis
                or om.actual_duration_qn.as_fraction() != rm.actual_duration_qn.as_fraction()
                or om.time_signature != rm.time_signature
            ):
                add_mismatch(
                    f"{mov_prefix}measure_header",
                    "measure_structure_mismatches",
                    mc=mc,
                    mn=mn,
                    expected={
                        "mc": om.measure_mc,
                        "mn": om.measure_printed,
                        "anacrusis": om.is_anacrusis,
                        "dur_qn": om.actual_duration_qn.to_compact_str(),
                        "ts": f"{om.time_signature.beats}/{om.time_signature.beat_type}",
                    },
                    actual={
                        "mc": rm.measure_mc,
                        "mn": rm.measure_printed,
                        "anacrusis": rm.is_anacrusis,
                        "dur_qn": rm.actual_duration_qn.to_compact_str(),
                        "ts": f"{rm.time_signature.beats}/{rm.time_signature.beat_type}",
                    },
                )

            if om.key_fifths is not None and om.key_fifths != rm.key_fifths:
                add_mismatch(
                    f"{mov_prefix}key_signature",
                    "measure_structure_mismatches",
                    mc=mc,
                    mn=mn,
                    expected=om.key_fifths,
                    actual=rm.key_fifths,
                )

            orig_pm_map = {pm.part_id: pm for pm in om.part_measures}
            rec_pm_map = {pm.part_id: pm for pm in rm.part_measures}

            for pid in orig_parts:
                opm = orig_pm_map.get(pid)
                rpm = rec_pm_map.get(pid)
                if opm is None or rpm is None:
                    continue

                orig_stream_pitched: dict[tuple[int, str], list[ScoreEvent]] = defaultdict(list)
                rec_stream_pitched: dict[tuple[int, str], list[ScoreEvent]] = defaultdict(list)
                orig_measure_all_pitched: list[tuple[int, str, ScoreEvent]] = []
                rec_measure_all_pitched: list[tuple[int, str, ScoreEvent]] = []

                orig_rests: list[tuple[int, str, Fraction, Fraction]] = []
                rec_rests: list[tuple[int, str, Fraction, Fraction]] = []

                orig_staff_dynamics: dict[int, list[tuple[Fraction, str]]] = defaultdict(list)
                rec_staff_dynamics: dict[int, list[tuple[Fraction, str]]] = defaultdict(list)

                for st in opm.staves:
                    for ta in st.timed_annotations:
                        if ta.kind == "dynamic":
                            orig_staff_dynamics[st.staff_number].append(
                                (ta.onset_in_measure_qn.as_fraction(), ta.value)
                            )
                    for vc in st.voices:
                        for ev in vc.events:
                            if not _has_complete_locator(
                                ev,
                                require_sha256=(
                                    require_source_sha256 and original.source_file_sha256 is not None
                                ),
                            ):
                                add_mismatch(
                                    f"{mov_prefix}missing_source_locator",
                                    "missing_source_locators",
                                    part_id=pid,
                                    mc=mc,
                                    mn=mn,
                                    staff=st.staff_number,
                                    voice=vc.voice_id,
                                    onset=ev.onset_in_measure_qn.to_compact_str(),
                                    expected="complete EditionWitnessLocator",
                                    actual=ev.witness_locators,
                                )
                            if ev.dynamic_context is not None:
                                orig_staff_dynamics[st.staff_number].append(
                                    (ev.onset_in_measure_qn.as_fraction(), ev.dynamic_context)
                                )
                            if ev.kind == "rest":
                                counters["original_rest_events"] += 1
                                orig_rests.append(
                                    (
                                        st.staff_number,
                                        vc.voice_id,
                                        ev.onset_in_measure_qn.as_fraction(),
                                        ev.duration_qn.as_fraction(),
                                    )
                                )
                            else:
                                counters["original_pitched_events"] += 1
                                counters["original_noteheads"] += len(ev.notes)
                                orig_stream_pitched[(st.staff_number, vc.voice_id)].append(ev)
                                orig_measure_all_pitched.append((st.staff_number, vc.voice_id, ev))

                for st in rpm.staves:
                    for ta in st.timed_annotations:
                        if ta.kind == "dynamic":
                            rec_staff_dynamics[st.staff_number].append(
                                (ta.onset_in_measure_qn.as_fraction(), ta.value)
                            )
                    for vc in st.voices:
                        for ev in vc.events:
                            if ev.dynamic_context is not None:
                                rec_staff_dynamics[st.staff_number].append(
                                    (ev.onset_in_measure_qn.as_fraction(), ev.dynamic_context)
                                )
                            if ev.kind == "rest":
                                counters["reconstructed_rest_events"] += 1
                                rec_rests.append(
                                    (
                                        st.staff_number,
                                        vc.voice_id,
                                        ev.onset_in_measure_qn.as_fraction(),
                                        ev.duration_qn.as_fraction(),
                                    )
                                )
                            else:
                                counters["reconstructed_pitched_events"] += 1
                                counters["reconstructed_noteheads"] += len(ev.notes)
                                rec_stream_pitched[(st.staff_number, vc.voice_id)].append(ev)
                                rec_measure_all_pitched.append((st.staff_number, vc.voice_id, ev))

                if sorted(orig_rests) != sorted(rec_rests):
                    counters["rest_event_differences"] += 1

                for s_num_dyn in set(orig_staff_dynamics.keys()) | set(rec_staff_dynamics.keys()):
                    if sorted(orig_staff_dynamics[s_num_dyn]) != sorted(rec_staff_dynamics[s_num_dyn]):
                        add_mismatch(
                            f"{mov_prefix}staff_dynamic_markings",
                            "dynamic_pedal_mismatches",
                            part_id=pid,
                            mc=mc,
                            mn=mn,
                            staff=s_num_dyn,
                            expected=sorted(orig_staff_dynamics[s_num_dyn]),
                            actual=sorted(rec_staff_dynamics[s_num_dyn]),
                        )

                all_sv_keys = sorted(
                    set(orig_stream_pitched.keys()) | set(rec_stream_pitched.keys())
                )

                for sv_key in all_sv_keys:
                    s_num, v_id = sv_key
                    o_evs = orig_stream_pitched.get(sv_key, [])
                    r_evs = rec_stream_pitched.get(sv_key, [])
                    total_voice_checked += len(o_evs)

                    if len(o_evs) != len(r_evs):
                        rec_lookup = [
                            (rs, rv, rev)
                            for (rs, rv, rev) in rec_measure_all_pitched
                            if (rs, rv) != sv_key
                        ]
                        for oev in o_evs:
                            o_onset = oev.onset_in_measure_qn.as_fraction()
                            o_midi = sorted(n.sounding_pitch.midi_number for n in oev.notes)
                            same_sv_hit = any(
                                rev.onset_in_measure_qn.as_fraction() == o_onset
                                and sorted(n.sounding_pitch.midi_number for n in rev.notes) == o_midi
                                for rev in r_evs
                            )
                            if not same_sv_hit:
                                moved_hit = next(
                                    (
                                        (rs, rv)
                                        for (rs, rv, rev) in rec_lookup
                                        if rev.onset_in_measure_qn.as_fraction() == o_onset
                                        and sorted(n.sounding_pitch.midi_number for n in rev.notes)
                                        == o_midi
                                    ),
                                    None,
                                )
                                if moved_hit is not None:
                                    voice_mismatches.append(
                                        VoiceMismatchEntry(
                                            part_id=pid,
                                            measure_mc=mc,
                                            measure_printed=mn,
                                            onset_qn=oev.onset_in_measure_qn.to_compact_str(),
                                            pitches=[
                                                n.written_pitch.scientific_pitch for n in oev.notes
                                            ],
                                            expected_staff=s_num,
                                            expected_voice=v_id,
                                            actual_staff=moved_hit[0],
                                            actual_voice=moved_hit[1],
                                            detail="Event reassigned to different staff/voice.",
                                        )
                                    )
                                    add_mismatch(
                                        f"{mov_prefix}voice_assignment",
                                        "voice_mismatches",
                                        part_id=pid,
                                        mc=mc,
                                        mn=mn,
                                        staff=s_num,
                                        voice=v_id,
                                        onset=oev.onset_in_measure_qn.to_compact_str(),
                                        expected=f"staff={s_num}, voice={v_id}",
                                        actual=f"staff={moved_hit[0]}, voice={moved_hit[1]}",
                                    )
                                else:
                                    add_mismatch(
                                        f"{mov_prefix}missing_or_extra_pitched_event",
                                        "unexplained_pitch_changes",
                                        part_id=pid,
                                        mc=mc,
                                        mn=mn,
                                        staff=s_num,
                                        voice=v_id,
                                        onset=oev.onset_in_measure_qn.to_compact_str(),
                                        expected=[
                                            n.written_pitch.scientific_pitch for n in oev.notes
                                        ],
                                        actual=None,
                                    )
                        if len(r_evs) > len(o_evs):
                            add_mismatch(
                                f"{mov_prefix}extra_pitched_events_in_voice",
                                "unexplained_pitch_changes",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                expected=len(o_evs),
                                actual=len(r_evs),
                            )
                        continue

                    for oev, rev in zip(o_evs, r_evs):
                        onset_str = oev.onset_in_measure_qn.to_compact_str()

                        if (
                            oev.onset_in_measure_qn.as_fraction()
                            != rev.onset_in_measure_qn.as_fraction()
                            or oev.onset_in_movement_qn.as_fraction()
                            != rev.onset_in_movement_qn.as_fraction()
                            or oev.duration_qn.as_fraction() != rev.duration_qn.as_fraction()
                        ):
                            add_mismatch(
                                f"{mov_prefix}event_timing_or_duration",
                                "unexplained_duration_changes",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected=(
                                    oev.onset_in_measure_qn.to_compact_str(),
                                    oev.duration_qn.to_compact_str(),
                                ),
                                actual=(
                                    rev.onset_in_measure_qn.to_compact_str(),
                                    rev.duration_qn.to_compact_str(),
                                ),
                            )

                        o_sig = _sorted_note_signature(oev)
                        r_sig = _sorted_note_signature(rev)
                        o_midis = [(x[0], x[1]) for x in o_sig]
                        r_midis = [(x[0], x[1]) for x in r_sig]
                        if o_midis != r_midis:
                            add_mismatch(
                                f"{mov_prefix}pitch_midi",
                                "unexplained_pitch_changes",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected=[x[2] for x in o_sig],
                                actual=[x[2] for x in r_sig],
                            )
                        else:
                            o_spell = [(x[2], x[3]) for x in o_sig]
                            r_spell = [(x[2], x[3]) for x in r_sig]
                            if o_spell != r_spell:
                                add_mismatch(
                                    f"{mov_prefix}enharmonic_spelling",
                                    "enharmonic_spelling_mismatches",
                                    part_id=pid,
                                    mc=mc,
                                    mn=mn,
                                    staff=s_num,
                                    voice=v_id,
                                    onset=onset_str,
                                    expected=o_spell,
                                    actual=r_spell,
                                )

                            # Check staff_notated_pitch & ottava_shift_octaves
                            o_otv = [(x[4], x[5]) for x in o_sig]
                            r_otv = [(x[4], x[5]) for x in r_sig]
                            if o_otv != r_otv:
                                add_mismatch(
                                    f"{mov_prefix}ottava_or_staff_notated_pitch",
                                    "ottava_or_notated_pitch_mismatches",
                                    part_id=pid,
                                    mc=mc,
                                    mn=mn,
                                    staff=s_num,
                                    voice=v_id,
                                    onset=onset_str,
                                    expected=o_otv,
                                    actual=r_otv,
                                )

                        # Ties per notehead
                        o_ties = [(x[2], x[6]) for x in o_sig]
                        r_ties = [(x[2], x[6]) for x in r_sig]
                        if o_ties != r_ties:
                            add_mismatch(
                                f"{mov_prefix}tie_state",
                                "tie_mismatches",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected=o_ties,
                                actual=r_ties,
                            )

                        # Tuplets (ratios + grouping boundary cardinality)
                        o_tup = [(t.actual_notes, t.normal_notes) for t in oev.tuplet_stack]
                        r_tup = [(t.actual_notes, t.normal_notes) for t in rev.tuplet_stack]
                        if o_tup != r_tup:
                            add_mismatch(
                                f"{mov_prefix}tuplet_stack",
                                "tuplet_mismatches",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected=o_tup,
                                actual=r_tup,
                            )

                        # Articulations, accents, fermata, arpeggio, beam_state, stem_direction, explicit accidentals, cross-staff
                        o_accs = [x[7] for x in o_sig]
                        r_accs = [x[7] for x in r_sig]
                        o_cstaff = [x[8] for x in o_sig]
                        r_cstaff = [x[8] for x in r_sig]
                        if (
                            sorted(oev.articulations) != sorted(rev.articulations)
                            or oev.fermata != rev.fermata
                            or oev.arpeggiated != rev.arpeggiated
                            or oev.beam_state != rev.beam_state
                            or oev.secondary_beams != rev.secondary_beams
                            or oev.stem_direction != rev.stem_direction
                            or o_accs != r_accs
                            or o_cstaff != r_cstaff
                        ):
                            add_mismatch(
                                f"{mov_prefix}articulation_beam_stem_or_accidental",
                                "articulation_accent_beam_stem_mismatches",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected={
                                    "artics": sorted(oev.articulations),
                                    "fermata": oev.fermata,
                                    "arp": oev.arpeggiated,
                                    "beam": oev.beam_state,
                                    "stem": oev.stem_direction,
                                    "acc": o_accs,
                                    "cross_staff": o_cstaff,
                                },
                                actual={
                                    "artics": sorted(rev.articulations),
                                    "fermata": rev.fermata,
                                    "arp": rev.arpeggiated,
                                    "beam": rev.beam_state,
                                    "stem": rev.stem_direction,
                                    "acc": r_accs,
                                    "cross_staff": r_cstaff,
                                },
                            )

                        # Ornaments & strict grace slash semantics (acciaccatura vs appoggiatura is a real semantic distinction!)
                        if (
                            oev.kind != rev.kind
                            or oev.grace_type != rev.grace_type
                            or sorted(oev.ornaments) != sorted(rev.ornaments)
                        ):
                            add_mismatch(
                                f"{mov_prefix}ornament_or_grace_slash_semantics",
                                "ornament_grace_mismatches",
                                part_id=pid,
                                mc=mc,
                                mn=mn,
                                staff=s_num,
                                voice=v_id,
                                onset=onset_str,
                                expected=(oev.kind, oev.grace_type, sorted(oev.ornaments)),
                                actual=(rev.kind, rev.grace_type, sorted(rev.ornaments)),
                            )

    blocking_keys = (
        "measure_structure_mismatches",
        "part_transposition_mismatches",
        "unexplained_pitch_changes",
        "enharmonic_spelling_mismatches",
        "ottava_or_notated_pitch_mismatches",
        "unexplained_duration_changes",
        "voice_mismatches",
        "tie_mismatches",
        "slur_mismatches",
        "tuplet_mismatches",
        "articulation_accent_beam_stem_mismatches",
        "ornament_grace_mismatches",
        "dynamic_pedal_mismatches",
        "missing_source_locators",
    )
    passed = all(counters[k] == 0 for k in blocking_keys)

    dim_specs = _build_13_dimension_specifications(counters)

    orig_diag = original.diagnostics
    rec_diag = reconstructed.diagnostics
    diag_summary = {
        "original": {
            "critical_count": len(orig_diag.critical_issues) if orig_diag else 0,
            "analytical_warning_count": len(orig_diag.analytical_warnings) if orig_diag else 0,
            "analytical_warnings": [
                w.model_dump(mode="json")
                for w in (orig_diag.analytical_warnings if orig_diag else [])
            ],
            "layout_pagination_tag_counts": orig_diag.layout_pagination_tag_counts
            if orig_diag
            else {},
            "engraving_only_tag_counts": orig_diag.engraving_only_tag_counts
            if orig_diag
            else {},
        },
        "reconstructed": {
            "critical_count": len(rec_diag.critical_issues) if rec_diag else 0,
            "analytical_warning_count": len(rec_diag.analytical_warnings) if rec_diag else 0,
            "engraving_only_tag_counts": rec_diag.engraving_only_tag_counts
            if rec_diag
            else {},
        },
    }

    return RoundTripReport(
        passed=passed,
        work_id=original.work_id,
        edition_id=original.edition_id,
        score_version_id=original.score_version_id,
        source_file_sha256=original.source_file_sha256,
        summary_counts=counters,
        dimension_specifications=dim_specs,
        voice_mismatch_report={
            "total_pitched_events_checked": total_voice_checked,
            "mismatch_count": counters["voice_mismatches"],
            "mismatches": [v.model_dump(mode="json") for v in voice_mismatches],
        },
        mismatches=mismatches,
        diagnostics_summary=diag_summary,
    )


def _build_13_dimension_specifications(counters: dict[str, int]) -> list[DimensionSpecification]:
    return [
        DimensionSpecification(
            dimension_id="01_measure_and_tonal_metric_structure",
            definition="Monotonic measure_mc, printed measure_printed, anacrusis flag, exact rational measure duration, time signature, and key signature.",
            denominator_count=counters["measures_compared"],
            denominator_unit="measures",
            comparison_key="(movement_id, measure_mc)",
            excluded_items=["Page/line LayoutBreak pagination", "Un-unfolded repeats (blocked fail-closed)"],
            mismatch_count=counters["measure_structure_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="02_part_staves_and_transposition",
            definition="Part identifiers, staff count per part, and exact chromatic/diatonic instrument TranspositionSpec.",
            denominator_count=counters["parts_compared"],
            denominator_unit="parts",
            comparison_key="part_id",
            excluded_items=["MIDI playback velocity/channel assignments"],
            mismatch_count=counters["part_transposition_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="03_pitch_midi_equivalence",
            definition="Written and sounding MIDI pitch numbers on every pitched and grace notehead.",
            denominator_count=counters["original_noteheads"],
            denominator_unit="noteheads",
            comparison_key="(part_id, measure_mc, staff_number, voice_id, onset_qn, ordinal_at_onset, sorted_notehead_rank)",
            excluded_items=["Unpitched percussion (not supported in MB-002)"],
            mismatch_count=counters["unexplained_pitch_changes"],
        ),
        DimensionSpecification(
            dimension_id="04_enharmonic_and_ottava_4way_pitch",
            definition="Exact step/alter/octave spelling for staff_notated_pitch, ottava_shift_octaves, written_pitch, sounding_pitch, and OttavaSpan endpoints.",
            denominator_count=counters["original_noteheads"] + counters["ottava_spans_compared"],
            denominator_unit="noteheads_plus_ottava_spans",
            comparison_key="(notehead_alignment_key) + (part_id, staff_number, subtype, start_mc, start_onset, end_mc, end_onset)",
            excluded_items=["Microtonal quarter-tone accidentals"],
            mismatch_count=counters["enharmonic_spelling_mismatches"]
            + counters["ottava_or_notated_pitch_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="05_rational_onset_and_duration",
            definition="Exact rational quarter-note onset_in_measure_qn, onset_in_movement_qn, and duration_qn.",
            denominator_count=counters["original_pitched_events"],
            denominator_unit="pitched_events",
            comparison_key="(part_id, measure_mc, staff_number, voice_id, event_index)",
            excluded_items=["Real-time rubato audio timing"],
            mismatch_count=counters["unexplained_duration_changes"],
        ),
        DimensionSpecification(
            dimension_id="06_polyphonic_voice_and_staff_assignment",
            definition="Assignment of every pitched/grace event to its exact (part_id, staff_number, voice_id) stream.",
            denominator_count=counters["original_pitched_events"],
            denominator_unit="pitched_events",
            comparison_key="(part_id, measure_mc, onset_qn, sounding_midi_multiset)",
            excluded_items=["Empty unused voice slots"],
            mismatch_count=counters["voice_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="07_notehead_tie_topology",
            definition="Per-notehead tie state (none, start, continue, stop), including partial chord ties.",
            denominator_count=counters["original_noteheads"],
            denominator_unit="noteheads",
            comparison_key="(event_alignment_key, written_scientific_pitch)",
            excluded_items=["Visual tie bezier curvature"],
            mismatch_count=counters["tie_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="08_slur_endpoint_connectivity",
            definition="Paired slur start-to-end connectivity across (part, start_staff, start_voice, start_mc, start_onset -> end_staff, end_voice, end_mc, end_onset), independent of XML slur slot integer.",
            denominator_count=counters["slur_spans_compared"],
            denominator_unit="slur_spans",
            comparison_key="(part_id, start_staff, start_voice, start_mc, start_onset_qn, end_staff, end_voice, end_mc, end_onset_qn)",
            excluded_items=["Raw MusicXML slur/@number slot index", "Bezier control points"],
            mismatch_count=counters["slur_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="09_tuplet_and_polyrhythm_ratios",
            definition="Ordered tuplet_stack (actual_notes, normal_notes) per event, including compound and nested tuplets.",
            denominator_count=counters["original_pitched_events"],
            denominator_unit="pitched_events",
            comparison_key="(event_alignment_key)",
            excluded_items=["Tuplet bracket font/position offsets"],
            mismatch_count=counters["tuplet_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="10_articulation_beam_stem_and_accidental_display",
            definition="Articulations/accents, fermatas, arpeggio, beam_state (begin/continue/end/no_beam), stem_direction, cross-staff overrides, and explicit/cautionary/editorial accidentals.",
            denominator_count=counters["original_pitched_events"],
            denominator_unit="pitched_events",
            comparison_key="(event_alignment_key)",
            excluded_items=["Pixel stem lengths and beam slope coordinates"],
            mismatch_count=counters["articulation_accent_beam_stem_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="11_ornaments_and_grace_slash_semantics",
            definition="Ornaments (trill, mordent, turn) and grace-note slash semantics (slashed acciaccatura vs unslashed appoggiatura vs grace16/32).",
            denominator_count=counters["original_pitched_events"],
            denominator_unit="pitched_events",
            comparison_key="(event_alignment_key)",
            excluded_items=["Realized MIDI trill note-count heuristics"],
            mismatch_count=counters["ornament_grace_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="12_dynamics_hairpin_scope_and_pedaling",
            definition="Staff dynamic markings, paired hairpin effective scopes (part, staff, kind, start -> end), and damper pedal spans.",
            denominator_count=counters["hairpin_spans_compared"] + counters["pedal_spans_compared"],
            denominator_unit="hairpin_and_pedal_spans_plus_dynamics",
            comparison_key="(part_id, staff_number, kind, start_mc, start_onset_qn, end_mc, end_onset_qn)",
            excluded_items=["Simultaneous-voice carrier ID of staff-wide wedge stop", "Pixel y-offsets"],
            mismatch_count=counters["dynamic_pedal_mismatches"],
        ),
        DimensionSpecification(
            dimension_id="13_source_provenance_and_event_note_locators",
            definition="Presence of source_file_sha256, edition_id, score_version_id, part, staff, voice, measure_mc, measure_printed, rational onset, and stable event/note IDs.",
            denominator_count=counters["original_pitched_events"] + counters["original_rest_events"],
            denominator_unit="all_events",
            comparison_key="event_id",
            excluded_items=["OMR bounding boxes on non-scanned symbolic sources"],
            mismatch_count=counters["missing_source_locators"],
        ),
    ]
