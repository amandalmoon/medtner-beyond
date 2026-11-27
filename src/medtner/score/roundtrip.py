"""Semantic musical equivalence comparator for CanonicalScore round-trip verification."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from medtner.exceptions import RoundTripMismatchError
from medtner.score.models import CanonicalScore, ScoreEvent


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


class RoundTripReport(BaseModel):
    """Structured report of semantic round-trip verification across 13 musical dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_name: str = "medtner.roundtrip_report"
    schema_version: str = "1.0.0"
    passed: bool
    work_id: str
    edition_id: str
    score_version_id: str
    source_file_sha256: str | None
    summary_counts: dict[str, int]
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
    """Canonical ordering of noteheads in a chord/note event by MIDI then enharmonic spelling."""
    return sorted(
        (
            n.written_pitch.midi_number,
            n.sounding_pitch.midi_number,
            n.written_pitch.scientific_pitch,
            n.sounding_pitch.scientific_pitch,
            n.tie,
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
        "original_pitched_events": 0,
        "reconstructed_pitched_events": 0,
        "original_noteheads": 0,
        "reconstructed_noteheads": 0,
        "original_rest_events": 0,
        "reconstructed_rest_events": 0,
        "measure_structure_mismatches": 0,
        "part_transposition_mismatches": 0,
        "unexplained_pitch_changes": 0,
        "enharmonic_spelling_mismatches": 0,
        "unexplained_duration_changes": 0,
        "voice_mismatches": 0,
        "tie_mismatches": 0,
        "slur_mismatches": 0,
        "tuplet_mismatches": 0,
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

    # 2. Compare Movements & Measures
    orig_mov = original.movements[0]
    rec_mov = reconstructed.movements[0]
    if len(orig_mov.measures) != len(rec_mov.measures):
        add_mismatch(
            "measure_count",
            "measure_structure_mismatches",
            expected=len(orig_mov.measures),
            actual=len(rec_mov.measures),
        )

    total_voice_checked = 0
    paired_count = min(len(orig_mov.measures), len(rec_mov.measures))
    counters["measures_compared"] = paired_count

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
                "measure_header",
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
                "key_signature",
                "measure_structure_mismatches",
                mc=mc,
                mn=mn,
                expected=om.key_fifths,
                actual=rm.key_fifths,
            )

        # Index per-part pitched events and rests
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

            for st in opm.staves:
                for vc in st.voices:
                    for ev in vc.events:
                        if not _has_complete_locator(
                            ev, require_sha256=(require_source_sha256 and original.source_file_sha256 is not None)
                        ):
                            add_mismatch(
                                "missing_source_locator",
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
                for vc in st.voices:
                    for ev in vc.events:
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

            all_sv_keys = sorted(set(orig_stream_pitched.keys()) | set(rec_stream_pitched.keys()))

            # Check if any voice reassignments occurred across (staff, voice) within this measure
            for sv_key in all_sv_keys:
                s_num, v_id = sv_key
                o_evs = orig_stream_pitched.get(sv_key, [])
                r_evs = rec_stream_pitched.get(sv_key, [])
                total_voice_checked += len(o_evs)

                if len(o_evs) != len(r_evs):
                    # Diagnose whether events moved to a different voice/staff or were dropped/added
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
                                    and sorted(n.sounding_pitch.midi_number for n in rev.notes) == o_midi
                                ),
                                None,
                            )
                            if moved_hit is not None:
                                counters["voice_mismatches"] += 1
                                voice_mismatches.append(
                                    VoiceMismatchEntry(
                                        part_id=pid,
                                        measure_mc=mc,
                                        measure_printed=mn,
                                        onset_qn=oev.onset_in_measure_qn.to_compact_str(),
                                        pitches=[n.written_pitch.scientific_pitch for n in oev.notes],
                                        expected_staff=s_num,
                                        expected_voice=v_id,
                                        actual_staff=moved_hit[0],
                                        actual_voice=moved_hit[1],
                                        detail="Event reassigned to different staff/voice.",
                                    )
                                )
                                add_mismatch(
                                    "voice_assignment",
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
                                # Avoid double-incrementing voice_mismatches (add_mismatch already incremented)
                                counters["voice_mismatches"] -= 1
                            else:
                                add_mismatch(
                                    "missing_or_extra_pitched_event",
                                    "unexplained_pitch_changes",
                                    part_id=pid,
                                    mc=mc,
                                    mn=mn,
                                    staff=s_num,
                                    voice=v_id,
                                    onset=oev.onset_in_measure_qn.to_compact_str(),
                                    expected=[n.written_pitch.scientific_pitch for n in oev.notes],
                                    actual=None,
                                )
                    if len(r_evs) > len(o_evs):
                        add_mismatch(
                            "extra_pitched_events_in_voice",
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

                # 1-to-1 event comparison inside matching (staff_number, voice_id)
                for oev, rev in zip(o_evs, r_evs):
                    onset_str = oev.onset_in_measure_qn.to_compact_str()

                    # Timing & duration equivalence
                    if (
                        oev.onset_in_measure_qn.as_fraction() != rev.onset_in_measure_qn.as_fraction()
                        or oev.onset_in_movement_qn.as_fraction() != rev.onset_in_movement_qn.as_fraction()
                        or oev.duration_qn.as_fraction() != rev.duration_qn.as_fraction()
                    ):
                        add_mismatch(
                            "event_timing_or_duration",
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

                    # Pitch & enharmonic equivalence
                    o_sig = _sorted_note_signature(oev)
                    r_sig = _sorted_note_signature(rev)
                    o_midis = [(x[0], x[1]) for x in o_sig]
                    r_midis = [(x[0], x[1]) for x in r_sig]
                    if o_midis != r_midis:
                        add_mismatch(
                            "pitch_midi",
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
                        # MIDI matches; check exact enharmonic spelling (written & sounding)
                        o_spell = [(x[2], x[3]) for x in o_sig]
                        r_spell = [(x[2], x[3]) for x in r_sig]
                        if o_spell != r_spell:
                            add_mismatch(
                                "enharmonic_spelling",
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

                    # Ties per notehead
                    o_ties = [(x[2], x[4]) for x in o_sig]
                    r_ties = [(x[2], x[4]) for x in r_sig]
                    if o_ties != r_ties:
                        add_mismatch(
                            "tie_state",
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

                    # Tuplets (including nested tuplets)
                    o_tup = [(t.actual_notes, t.normal_notes) for t in oev.tuplet_stack]
                    r_tup = [(t.actual_notes, t.normal_notes) for t in rev.tuplet_stack]
                    if o_tup != r_tup:
                        add_mismatch(
                            "tuplet_stack",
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

                    # Slurs (boundary + number)
                    o_slurs = sorted((s.boundary, s.number) for s in oev.slurs)
                    r_slurs = sorted((s.boundary, s.number) for s in rev.slurs)
                    if o_slurs != r_slurs:
                        add_mismatch(
                            "slur_boundaries",
                            "slur_mismatches",
                            part_id=pid,
                            mc=mc,
                            mn=mn,
                            staff=s_num,
                            voice=v_id,
                            onset=onset_str,
                            expected=o_slurs,
                            actual=r_slurs,
                        )

                    # Articulations, accents, fermata, arpeggio
                    if (
                        sorted(oev.articulations) != sorted(rev.articulations)
                        or oev.fermata != rev.fermata
                        or oev.arpeggiated != rev.arpeggiated
                    ):
                        add_mismatch(
                            "articulation_or_accent",
                            "articulation_accent_mismatches",
                            part_id=pid,
                            mc=mc,
                            mn=mn,
                            staff=s_num,
                            voice=v_id,
                            onset=onset_str,
                            expected=(sorted(oev.articulations), oev.fermata, oev.arpeggiated),
                            actual=(sorted(rev.articulations), rev.fermata, rev.arpeggiated),
                        )

                    # Ornaments & grace note types
                    if (
                        oev.kind != rev.kind
                        or oev.grace_type != rev.grace_type
                        or sorted(oev.ornaments) != sorted(rev.ornaments)
                    ):
                        add_mismatch(
                            "ornament_or_grace",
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

                    # Dynamics, hairpins, pedaling
                    o_hp = [(h.kind, h.number) for h in oev.hairpins]
                    r_hp = [(h.kind, h.number) for h in rev.hairpins]
                    if (
                        oev.dynamic_context != rev.dynamic_context
                        or o_hp != r_hp
                        or oev.pedal_state != rev.pedal_state
                    ):
                        add_mismatch(
                            "dynamic_or_pedal",
                            "dynamic_pedal_mismatches",
                            part_id=pid,
                            mc=mc,
                            mn=mn,
                            staff=s_num,
                            voice=v_id,
                            onset=onset_str,
                            expected=(oev.dynamic_context, o_hp, oev.pedal_state),
                            actual=(rev.dynamic_context, r_hp, rev.pedal_state),
                        )

    blocking_keys = (
        "measure_structure_mismatches",
        "part_transposition_mismatches",
        "unexplained_pitch_changes",
        "enharmonic_spelling_mismatches",
        "unexplained_duration_changes",
        "voice_mismatches",
        "tie_mismatches",
        "slur_mismatches",
        "tuplet_mismatches",
        "articulation_accent_mismatches",
        "ornament_grace_mismatches",
        "dynamic_pedal_mismatches",
        "missing_source_locators",
    )
    passed = all(counters[k] == 0 for k in blocking_keys)

    orig_diag = original.diagnostics
    rec_diag = reconstructed.diagnostics
    diag_summary = {
        "original": {
            "critical_count": len(orig_diag.critical_issues) if orig_diag else 0,
            "analytical_warning_count": len(orig_diag.analytical_warnings) if orig_diag else 0,
            "analytical_warnings": [
                w.model_dump(mode="json") for w in (orig_diag.analytical_warnings if orig_diag else [])
            ],
            "engraving_only_tag_counts": orig_diag.engraving_only_tag_counts if orig_diag else {},
        },
        "reconstructed": {
            "critical_count": len(rec_diag.critical_issues) if rec_diag else 0,
            "analytical_warning_count": len(rec_diag.analytical_warnings) if rec_diag else 0,
            "engraving_only_tag_counts": rec_diag.engraving_only_tag_counts if rec_diag else {},
        },
    }

    return RoundTripReport(
        passed=passed,
        work_id=original.work_id,
        edition_id=original.edition_id,
        score_version_id=original.score_version_id,
        source_file_sha256=original.source_file_sha256,
        summary_counts=counters,
        voice_mismatch_report={
            "total_pitched_events_checked": total_voice_checked,
            "mismatch_count": counters["voice_mismatches"],
            "mismatches": [v.model_dump(mode="json") for v in voice_mismatches],
        },
        mismatches=mismatches,
        diagnostics_summary=diag_summary,
    )
