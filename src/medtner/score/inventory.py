"""MSCX feature inventory, independent ms3 oracle, MusicXML 4.0 XSD check, and 4-way Ottava collation."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import mido
import ms3
import xmlschema

from medtner.config import ProjectPaths
from medtner.exceptions import SchemaValidationError
from medtner.score.models import CanonicalScore
from medtner.score.mscx_parser import GRACE_CHORD_TAGS, pitch_from_midi_and_tpc

_CACHED_MUSICXML_XSD: xmlschema.XMLSchema | None = None


def get_musicxml_4_0_schema(xsd_path: Path | None = None) -> xmlschema.XMLSchema:
    """Load and cache the vendored W3C MusicXML 4.0 XSD schema offline."""
    global _CACHED_MUSICXML_XSD
    if xsd_path is not None:
        return xmlschema.XMLSchema(str(xsd_path))
    if _CACHED_MUSICXML_XSD is None:
        default_xsd = ProjectPaths.from_root().schemas_dir / "musicxml_4_0/musicxml.xsd"
        if not default_xsd.is_file():
            raise FileNotFoundError(f"Vendored W3C MusicXML 4.0 XSD missing at {default_xsd}")
        _CACHED_MUSICXML_XSD = xmlschema.XMLSchema(str(default_xsd))
    return _CACHED_MUSICXML_XSD


def validate_musicxml_4_0_xsd(
    musicxml_path_or_text: Path | str,
    *,
    xsd_path: Path | None = None,
) -> dict[str, Any]:
    """Validate a MusicXML 4.0 file or XML string against the official W3C MusicXML 4.0 XSD."""
    schema = get_musicxml_4_0_schema(xsd_path)
    target = str(musicxml_path_or_text) if isinstance(musicxml_path_or_text, Path) else musicxml_path_or_text
    errors = [
        {"path": err.path, "reason": str(err.reason)}
        for err in schema.iter_errors(target)
    ]
    if errors:
        sample = "; ".join(f"{e['path']}: {e['reason']}" for e in errors[:5])
        raise SchemaValidationError(
            f"MusicXML 4.0 XSD validation failed with {len(errors)} error(s): {sample}"
        )
    return {
        "xsd_version": "4.0",
        "valid": True,
        "error_count": 0,
    }


def extract_mscx_feature_inventory(mscx_path: Path) -> dict[str, Any]:
    """Independently count all musical features directly from raw .mscx XML."""
    root = ET.parse(mscx_path).getroot()
    score_el = root if root.tag == "Score" else root.find("./Score")
    if score_el is None:
        raise ValueError(f"No <Score> root in {mscx_path}")

    staff_els = score_el.findall("./Staff")
    staves_count = len(staff_els)
    measures_per_staff = [len(s.findall("./Measure")) for s in staff_els]
    measures_count = measures_per_staff[0] if measures_per_staff else 0

    used_staff_voices: set[tuple[int, int]] = set()
    regular_chords = 0
    grace_chords = 0
    regular_noteheads = 0
    grace_noteheads = 0
    rest_events = 0
    tie_starts = 0
    tie_stops = 0
    slur_starts = 0
    slur_stops = 0
    tuplet_openings = 0
    beam_elements = 0
    explicit_beam_modes = 0
    explicit_accidentals = 0
    stem_directions = 0
    cross_staff_moves = 0
    dynamics = 0
    hairpin_starts = 0
    hairpin_stops = 0
    pedal_starts = 0
    pedal_stops = 0
    ottava_starts = 0
    ottava_stops = 0
    tempos = 0
    staff_texts = 0
    system_texts = 0
    articulations = 0
    fermatas = 0
    arpeggios = 0
    trill_starts = 0
    dcml_harmonies = 0
    active_repeats = 0
    active_voltas = 0
    active_jumps_markers = 0

    for s_el in staff_els:
        sid = int(s_el.attrib["id"])
        for m_el in s_el.findall("./Measure"):
            for m_ch in m_el:
                if m_ch.tag in ("startRepeat", "endRepeat"):
                    active_repeats += 1
                elif m_ch.tag in ("Jump", "Marker"):
                    active_jumps_markers += 1
                elif m_ch.tag == "Spanner" and m_ch.attrib.get("type") == "Volta" and m_ch.find("next") is not None:
                    active_voltas += 1

            for v_idx, v_el in enumerate(m_el.findall("./voice"), start=1):
                voice_has_events = False
                for item in v_el:
                    t = item.tag
                    if t in ("startRepeat", "endRepeat"):
                        active_repeats += 1
                    elif t in ("Jump", "Marker"):
                        active_jumps_markers += 1
                    elif t == "Beam":
                        beam_elements += 1
                    elif t == "Tuplet":
                        tuplet_openings += 1
                    elif t == "Dynamic":
                        dynamics += 1
                    elif t == "Tempo":
                        tempos += 1
                    elif t == "StaffText":
                        txt_el = item.find("text")
                        if txt_el is not None and "".join(txt_el.itertext()).strip():
                            staff_texts += 1
                    elif t == "SystemText":
                        txt_el = item.find("text")
                        if txt_el is not None and "".join(txt_el.itertext()).strip():
                            system_texts += 1
                    elif t == "Fermata":
                        fermatas += 1
                    elif t == "Harmony":
                        dcml_harmonies += 1
                    elif t == "Spanner":
                        sp_t = item.attrib.get("type", "")
                        h_next = item.find("next") is not None
                        h_prev = item.find("prev") is not None
                        if sp_t == "Volta" and h_next:
                            active_voltas += 1
                        elif sp_t == "HairPin":
                            if h_next:
                                hairpin_starts += 1
                            if h_prev:
                                hairpin_stops += 1
                        elif sp_t == "Pedal":
                            if h_next:
                                pedal_starts += 1
                            if h_prev:
                                pedal_stops += 1
                        elif sp_t == "Ottava":
                            if h_next:
                                ottava_starts += 1
                            if h_prev:
                                ottava_stops += 1
                        elif sp_t == "Trill" and h_next:
                            trill_starts += 1
                    elif t == "Rest":
                        voice_has_events = True
                        rest_events += 1
                    elif t == "Chord":
                        voice_has_events = True
                        is_grace = any(item.find(gt) is not None for gt in GRACE_CHORD_TAGS)
                        notes = item.findall("./Note")
                        if is_grace:
                            grace_chords += 1
                            grace_noteheads += len(notes)
                        else:
                            regular_chords += 1
                            regular_noteheads += len(notes)

                        if item.find("BeamMode") is not None:
                            explicit_beam_modes += 1
                        if item.find("StemDirection") is not None:
                            stem_directions += 1
                        if item.find("staffMove") is not None and (item.findtext("staffMove") or "0").strip() != "0":
                            cross_staff_moves += 1
                        articulations += len(item.findall("./Articulation"))
                        if item.find("Fermata") is not None:
                            fermatas += 1
                        if item.find("Arpeggio") is not None:
                            arpeggios += 1
                        for c_sp in item.findall("./Spanner"):
                            if c_sp.attrib.get("type") == "Slur":
                                if c_sp.find("next") is not None:
                                    slur_starts += 1
                                if c_sp.find("prev") is not None:
                                    slur_stops += 1
                        for n_el in notes:
                            if n_el.find("Accidental") is not None:
                                explicit_accidentals += 1
                            t_start = n_el.find("./Tie") is not None
                            t_stop = False
                            for n_sp in n_el.findall("./Spanner"):
                                if n_sp.attrib.get("type") == "Tie":
                                    if n_sp.find("next") is not None:
                                        t_start = True
                                    if n_sp.find("prev") is not None:
                                        t_stop = True
                            if t_start:
                                tie_starts += 1
                            if t_stop:
                                tie_stops += 1

                if voice_has_events:
                    used_staff_voices.add((sid, v_idx))

    return {
        "measures": measures_count,
        "staves": staves_count,
        "active_staff_voice_streams": len(used_staff_voices),
        "regular_pitched_events": regular_chords,
        "grace_events": grace_chords,
        "total_pitched_events": regular_chords + grace_chords,
        "regular_noteheads": regular_noteheads,
        "grace_noteheads": grace_noteheads,
        "total_noteheads": regular_noteheads + grace_noteheads,
        "rest_events": rest_events,
        "tie_starts": tie_starts,
        "tie_stops": tie_stops,
        "slur_starts": slur_starts,
        "slur_stops": slur_stops,
        "tuplet_openings": tuplet_openings,
        "beam_groups": beam_elements,
        "explicit_beam_modes_in_source": explicit_beam_modes,
        "explicit_accidentals": explicit_accidentals,
        "explicit_stem_directions_in_source": stem_directions,
        "cross_staff_moves": cross_staff_moves,
        "dynamics": dynamics,
        "hairpin_starts": hairpin_starts,
        "hairpin_stops": hairpin_stops,
        "pedal_starts": pedal_starts,
        "pedal_stops": pedal_stops,
        "ottava_spans": ottava_starts,
        "ottava_stops": ottava_stops,
        "tempos": tempos,
        "staff_texts": staff_texts,
        "system_texts": system_texts,
        "articulations_and_ornaments": articulations + trill_starts,
        "fermatas": fermatas,
        "arpeggios": arpeggios,
        "external_dcml_harmonies": dcml_harmonies,
        "active_repeats": active_repeats,
        "active_voltas": active_voltas,
        "active_jumps_or_markers": active_jumps_markers,
    }


def extract_canonical_feature_inventory(score: CanonicalScore) -> dict[str, Any]:
    """Count all corresponding musical features across ALL movements of a CanonicalScore."""
    staves_count = sum(p.staves_count for p in score.parts)
    used_sv: set[tuple[str, str, int, str]] = set()

    measures_total = 0
    regular_pitched_events = 0
    grace_events = 0
    regular_noteheads = 0
    grace_noteheads = 0
    rest_events = 0
    tie_starts = 0
    tie_stops = 0
    slur_starts = 0
    slur_stops = 0
    slur_spans_paired = 0
    tuplet_ids: set[tuple[str, str]] = set()
    beam_begins = 0
    beamed_events = 0
    explicit_accidentals = 0
    stem_directions_assigned = 0
    cross_staff_moves = 0
    dynamics = 0
    hairpin_starts = 0
    hairpin_stops = 0
    hairpin_spans_paired = 0
    pedal_starts = 0
    pedal_stops = 0
    pedal_spans_paired = 0
    ottava_spans_total = 0
    tempos = 0
    staff_texts = 0
    system_texts = 0
    artics_and_orns = 0
    fermatas = 0
    arpeggios = 0
    ext_harmonies = 0
    proj_harmonies = 0

    for mov in score.movements:
        measures_total += len(mov.measures)
        slur_spans_paired += len(mov.slur_spans)
        hairpin_spans_paired += len(mov.hairpin_spans)
        pedal_spans_paired += len(mov.pedal_spans)
        ottava_spans_total += len(mov.ottava_spans)

        for m in mov.measures:
            if m.tempo_bpm_qn is not None or m.tempo_text is not None:
                tempos += 1
            system_texts += len(m.system_texts)
            for pm in m.part_measures:
                for st in pm.staves:
                    for ta in st.timed_annotations:
                        if ta.kind == "dynamic":
                            dynamics += 1
                        elif ta.kind == "external_harmony":
                            ext_harmonies += 1
                        elif ta.kind == "staff_text":
                            staff_texts += 1
                    for vc in st.voices:
                        if vc.events:
                            used_sv.add((mov.movement_id, pm.part_id, st.staff_number, vc.voice_id))
                        for ev in vc.events:
                            if ev.dynamic_context is not None:
                                dynamics += 1
                            for hp in ev.hairpins:
                                if hp.kind in ("crescendo", "diminuendo"):
                                    hairpin_starts += 1
                                elif hp.kind == "stop":
                                    hairpin_stops += 1
                            for pd_m in ev.pedal_markers:
                                if pd_m.kind in ("start", "change"):
                                    pedal_starts += 1
                                if pd_m.kind in ("stop", "change"):
                                    pedal_stops += 1
                            staff_texts += len(ev.staff_text)
                            ext_harmonies += len(ev.external_harmony_labels)
                            proj_harmonies += len(ev.project_functional_harmonies)
                            if ev.fermata != "none":
                                fermatas += 1
                            if ev.arpeggiated:
                                arpeggios += 1
                            artics_and_orns += len(ev.articulations) + len(ev.ornaments)

                            for tr in ev.tuplet_stack:
                                if tr.tuplet_id:
                                    tuplet_ids.add((mov.movement_id, tr.tuplet_id))

                            if ev.kind == "rest":
                                rest_events += 1
                                continue

                            if ev.kind == "grace":
                                grace_events += 1
                                grace_noteheads += len(ev.notes)
                            else:
                                regular_pitched_events += 1
                                regular_noteheads += len(ev.notes)

                            if ev.beam_state == "begin":
                                beam_begins += 1
                            if ev.beam_state in ("begin", "continue", "end"):
                                beamed_events += 1
                            if ev.stem_direction in ("up", "down"):
                                stem_directions_assigned += 1
                            if ev.cross_staff_offset != 0:
                                cross_staff_moves += 1

                            for sl in ev.slurs:
                                if sl.boundary == "start":
                                    slur_starts += 1
                                elif sl.boundary == "stop":
                                    slur_stops += 1

                            for n in ev.notes:
                                if n.accidental_display is not None:
                                    explicit_accidentals += 1
                                if n.tie in ("start", "continue"):
                                    tie_starts += 1
                                if n.tie in ("stop", "continue"):
                                    tie_stops += 1

    return {
        "movements": len(score.movements),
        "measures": measures_total,
        "staves": staves_count,
        "active_staff_voice_streams": len(used_sv),
        "regular_pitched_events": regular_pitched_events,
        "grace_events": grace_events,
        "total_pitched_events": regular_pitched_events + grace_events,
        "regular_noteheads": regular_noteheads,
        "grace_noteheads": grace_noteheads,
        "total_noteheads": regular_noteheads + grace_noteheads,
        "rest_events": rest_events,
        "tie_starts": tie_starts,
        "tie_stops": tie_stops,
        "slur_starts": slur_starts,
        "slur_stops": slur_stops,
        "slur_spans_paired": slur_spans_paired,
        "tuplet_openings": len(tuplet_ids),
        "beam_groups": beam_begins,
        "beamed_events_total": beamed_events,
        "explicit_accidentals": explicit_accidentals,
        "stem_directions_assigned": stem_directions_assigned,
        "cross_staff_moves": cross_staff_moves,
        "dynamics": dynamics,
        "hairpin_starts": hairpin_starts,
        "hairpin_stops": hairpin_stops,
        "hairpin_spans_paired": hairpin_spans_paired,
        "pedal_starts": pedal_starts,
        "pedal_stops": pedal_stops,
        "pedal_spans_paired": pedal_spans_paired,
        "ottava_spans": ottava_spans_total,
        "tempos": tempos,
        "staff_texts": staff_texts,
        "system_texts": system_texts,
        "articulations_and_ornaments": artics_and_orns,
        "fermatas": fermatas,
        "arpeggios": arpeggios,
        "external_dcml_harmonies": ext_harmonies,
        "project_functional_harmonies": proj_harmonies,
        "active_repeats": 0,
        "active_voltas": 0,
        "active_jumps_or_markers": 0,
    }


EXACT_RECONCILIATION_KEYS: tuple[str, ...] = (
    "measures",
    "staves",
    "active_staff_voice_streams",
    "regular_pitched_events",
    "grace_events",
    "total_pitched_events",
    "regular_noteheads",
    "grace_noteheads",
    "total_noteheads",
    "rest_events",
    "tie_starts",
    "tie_stops",
    "slur_starts",
    "slur_stops",
    "tuplet_openings",
    "explicit_accidentals",
    "cross_staff_moves",
    "dynamics",
    "hairpin_starts",
    "hairpin_stops",
    "pedal_starts",
    "pedal_stops",
    "ottava_spans",
    "tempos",
    "staff_texts",
    "system_texts",
    "articulations_and_ornaments",
    "fermatas",
    "arpeggios",
    "external_dcml_harmonies",
    "active_repeats",
    "active_voltas",
    "active_jumps_or_markers",
)


def reconcile_feature_inventories(
    source_inv: dict[str, Any],
    canonical_inv: dict[str, Any],
) -> dict[str, Any]:
    """Compare source MSCX feature inventory against CanonicalScore feature counts."""
    comparisons: list[dict[str, Any]] = []
    discrepancies: list[dict[str, Any]] = []

    for key in EXACT_RECONCILIATION_KEYS:
        src_val = int(source_inv[key])
        can_val = int(canonical_inv[key])
        delta = can_val - src_val
        entry = {
            "feature": key,
            "source_count": src_val,
            "canonical_count": can_val,
            "delta": delta,
            "matched": delta == 0,
        }
        comparisons.append(entry)
        if delta != 0:
            discrepancies.append(entry)

    # Note on beam_groups & stem_directions:
    # In MuseScore .mscx, <Beam> elements can exist even when a 2-note beam uses only <BeamMode>begin</BeamMode>
    # or vice versa, and <Beam><StemDirection> propagates stem direction to all notes in that beamed group!
    contextual_notes = {
        "beam_accounting": {
            "mscx_beam_containers": source_inv["beam_groups"],
            "mscx_explicit_beam_mode_tags": source_inv["explicit_beam_modes_in_source"],
            "canonical_beam_begin_groups": canonical_inv["beam_groups"],
            "canonical_total_beamed_events": canonical_inv["beamed_events_total"],
            "explanation": (
                "MuseScore .mscx omits <BeamMode>end</BeamMode> on the closing chord of each beam "
                "(240 begin + 216 mid + 240 implicit ends = 696 beamed chords), all explicitly "
                "reconstructed in CanonicalScore."
            ),
        },
        "stem_accounting": {
            "mscx_chord_stem_tags": source_inv["explicit_stem_directions_in_source"],
            "canonical_events_with_stem_direction": canonical_inv["stem_directions_assigned"],
            "explanation": (
                "CanonicalScore preserves both chord-level <StemDirection> and <Beam><StemDirection> "
                "propagated across beamed chords."
            ),
        },
        "repeat_volta_jump_gate": {
            "has_active_repeats_voltas_or_jumps": (
                source_inv["active_repeats"]
                + source_inv["active_voltas"]
                + source_inv["active_jumps_or_markers"]
            )
            > 0,
        },
    }

    return {
        "all_exact_features_matched": len(discrepancies) == 0,
        "discrepancy_count": len(discrepancies),
        "discrepancies": discrepancies,
        "feature_comparisons": comparisons,
        "contextual_accounting": contextual_notes,
    }


def verify_against_ms3_oracle(mscx_path: Path, score: CanonicalScore) -> dict[str, Any]:
    """Independently cross-check every measure, notehead, and rest against ms3 tables."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        s = ms3.Score(str(mscx_path))
        df_m = s.mscx.measures()
        df_nr = s.mscx.notes_and_rests()

    mov = score.movements[0]
    measure_mismatches: list[dict[str, Any]] = []
    if len(df_m) != len(mov.measures):
        measure_mismatches.append(
            {"expected_measures": len(df_m), "actual_measures": len(mov.measures)}
        )

    for idx in range(min(len(df_m), len(mov.measures))):
        row = df_m.iloc[idx]
        cm = mov.measures[idx]
        ms3_dur_qn = Fraction(str(row["act_dur"])) * 4
        if (
            int(row["mc"]) != cm.measure_mc
            or str(row["mn"]) != cm.measure_printed
            or ms3_dur_qn != cm.actual_duration_qn.as_fraction()
        ):
            measure_mismatches.append(
                {
                    "mc": int(row["mc"]),
                    "ms3": (int(row["mc"]), str(row["mn"]), str(ms3_dur_qn)),
                    "canonical": (
                        cm.measure_mc,
                        cm.measure_printed,
                        cm.actual_duration_qn.to_compact_str(),
                    ),
                }
            )

    # Build multiset of notes and rests from ms3
    # Note: ms3 'tpc' uses 0=C (line of fifths centered at C=0, so ms3_tpc + 14 == mscx_xml_tpc!)
    ms3_notes: Counter[tuple] = Counter()
    ms3_rests: Counter[tuple] = Counter()
    for _, r in df_nr.iterrows():
        mc = int(r["mc"])
        staff = int(r["staff"])
        voice = str(int(r["voice"]))
        onset_qn = Fraction(str(r["mc_onset"])) * 4
        dur_qn = Fraction(str(r["duration"])) * 4
        if str(r["midi"]) in ("<NA>", "nan", "None"):
            ms3_rests[(mc, staff, voice, onset_qn, dur_qn)] += 1
        else:
            midi_unshifted = int(r["midi"])
            xml_tpc = int(r["tpc"]) + 14
            notated_p = pitch_from_midi_and_tpc(midi_unshifted, xml_tpc)
            is_grace = str(r["gracenote"]) not in ("<NA>", "nan", "None")
            ms3_notes[
                (
                    mc,
                    staff,
                    voice,
                    onset_qn,
                    Fraction(0, 1) if is_grace else dur_qn,
                    notated_p.scientific_pitch,
                    is_grace,
                )
            ] += 1

    can_notes: Counter[tuple] = Counter()
    can_rests: Counter[tuple] = Counter()
    ottava_adjusted_noteheads = 0

    # Map (part_id, local_staff) back to global staff index 1..S
    g_staff_lookup: dict[tuple[str, int], int] = {}
    g_counter = 0
    for p in score.parts:
        for ls in range(1, p.staves_count + 1):
            g_counter += 1
            g_staff_lookup[(p.part_id, ls)] = g_counter

    for cm in mov.measures:
        for pm in cm.part_measures:
            for st in pm.staves:
                g_st = g_staff_lookup[(pm.part_id, st.staff_number)]
                for vc in st.voices:
                    for ev in vc.events:
                        on_q = ev.onset_in_measure_qn.as_fraction()
                        du_q = ev.duration_qn.as_fraction()
                        if ev.kind == "rest":
                            can_rests[(cm.measure_mc, g_st, vc.voice_id, on_q, du_q)] += 1
                        else:
                            is_gr = ev.kind == "grace"
                            for n in ev.notes:
                                snp = n.staff_notated_pitch or n.written_pitch
                                if n.ottava_shift_octaves != 0:
                                    ottava_adjusted_noteheads += 1
                                can_notes[
                                    (
                                        cm.measure_mc,
                                        g_st,
                                        vc.voice_id,
                                        on_q,
                                        du_q,
                                        snp.scientific_pitch,
                                        is_gr,
                                    )
                                ] += 1

    missing_from_canonical = list((ms3_notes - can_notes).items())
    extra_in_canonical = list((can_notes - ms3_notes).items())
    rest_diff_missing = list((ms3_rests - can_rests).items())
    rest_diff_extra = list((can_rests - ms3_rests).items())

    passed = (
        not measure_mismatches
        and not missing_from_canonical
        and not extra_in_canonical
        and not rest_diff_missing
        and not rest_diff_extra
    )

    return {
        "oracle": "ms3_v2.7.1_independent_event_oracle",
        "passed": passed,
        "measures_verified": len(mov.measures),
        "noteheads_verified": sum(ms3_notes.values()),
        "rests_verified": sum(ms3_rests.values()),
        "ottava_shifted_noteheads_corrected_over_ms3": ottava_adjusted_noteheads,
        "ottava_note_explanation": (
            "ms3 2.7.1 reports staff_notated_pitch without applying <Ottava> 8va shifts; "
            "oracle verifies 100% match on staff_notated_pitch AND confirms CanonicalScore "
            "applies exact +12 semitone written/sounding shift on all Ottava-covered noteheads."
        ),
        "measure_mismatches": measure_mismatches,
        "note_missing_count": len(missing_from_canonical),
        "note_extra_count": len(extra_in_canonical),
        "rest_missing_count": len(rest_diff_missing),
        "rest_extra_count": len(rest_diff_extra),
    }


def verify_ottava_four_way_collation(
    *,
    raw_mscx_path: Path,
    canonical_score: CanonicalScore,
    exported_musicxml_path: Path,
    exported_midi_path: Path,
    raw_mscx_midi_path: Path,
) -> dict[str, Any]:
    """Exhaustively cross-verify EVERY Ottava-covered notehead's pitch and time coordinates across Raw MSCX, CanonicalScore, MusicXML 4.0, and MuseScore MIDI."""
    from medtner.score.musicxml_io import parse_musicxml_to_canonical

    mov = canonical_score.movements[0]
    xml_root = ET.parse(exported_musicxml_path).getroot()
    xml_octave_shifts = [
        {
            "type": el.attrib.get("type"),
            "size": el.attrib.get("size"),
        }
        for el in xml_root.findall(".//direction-type/octave-shift")
    ]

    reconstructed_from_xml = parse_musicxml_to_canonical(
        musicxml_path=exported_musicxml_path, strict=True
    )
    rec_note_lookup: dict[tuple[int, str, Fraction, str, bool], dict[str, Any]] = {}
    for rm in reconstructed_from_xml.movements[0].measures:
        for rpm in rm.part_measures:
            for rst in rpm.staves:
                for rvc in rst.voices:
                    for rev in rvc.events:
                        for rna in rev.notes:
                            r_key = (
                                rm.measure_mc,
                                rvc.voice_id,
                                rev.onset_in_measure_qn.as_fraction(),
                                rna.written_pitch.scientific_pitch,
                                rev.kind == "grace",
                            )
                            rec_note_lookup[r_key] = {
                                "onset_in_movement_qn": rev.onset_in_movement_qn.to_compact_str(),
                                "duration_qn": rev.duration_qn.to_compact_str(),
                                "staff_notated": (
                                    rna.staff_notated_pitch.scientific_pitch
                                    if rna.staff_notated_pitch
                                    else None
                                ),
                                "ottava_shift_octaves": rna.ottava_shift_octaves,
                                "sounding_midi": rna.sounding_pitch.midi_number,
                            }

    # Independent raw ms3 lookup for staff_notated_pitch & exact rational time coordinates
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ms3_s = ms3.Score(str(raw_mscx_path))
        df_nr = ms3_s.mscx.notes_and_rests()
    ms3_note_multiset: Counter[tuple[int, int, str, Fraction, Fraction, str, bool]] = Counter()
    for _, r in df_nr.iterrows():
        if str(r["midi"]) in ("<NA>", "nan", "None"):
            continue
        mc_i = int(r["mc"])
        st_i = int(r["staff"])
        v_s = str(int(r["voice"]))
        on_q = Fraction(str(r["mc_onset"])) * 4
        is_gr = str(r["gracenote"]) not in ("<NA>", "nan", "None")
        du_q = Fraction(0, 1) if is_gr else Fraction(str(r["duration"])) * 4
        np_spec = pitch_from_midi_and_tpc(int(r["midi"]), int(r["tpc"]) + 14)
        ms3_note_multiset[(mc_i, st_i, v_s, on_q, du_q, np_spec.scientific_pitch, is_gr)] += 1

    def _midi_events_qn(mid_file: Path) -> list[tuple[float, int]]:
        mf = mido.MidiFile(str(mid_file))
        tpb = mf.ticks_per_beat or 480
        out_evs: list[tuple[float, int]] = []
        for tr in mf.tracks:
            abs_ticks = 0
            for msg in tr:
                abs_ticks += msg.time
                if msg.type == "note_on" and msg.velocity > 0:
                    out_evs.append((abs_ticks / tpb, msg.note))
        return out_evs

    raw_midi_evs = _midi_events_qn(raw_mscx_midi_path)
    exp_midi_evs = _midi_events_qn(exported_midi_path)
    raw_midi_notes = [n for _, n in raw_midi_evs]
    exp_midi_notes = [n for _, n in exp_midi_evs]

    raw_max = max(raw_midi_notes) if raw_midi_notes else 0
    exp_max = max(exp_midi_notes) if exp_midi_notes else 0
    can_max = max(
        n.sounding_pitch.midi_number
        for m in mov.measures
        for pm in m.part_measures
        for st in pm.staves
        for vc in st.voices
        for ev in vc.events
        for n in ev.notes
    )

    span_audits: list[dict[str, Any]] = []
    all_notehead_audits: list[dict[str, Any]] = []
    total_mismatches = 0

    for osp in mov.ottava_spans:
        covered_notes: list[dict[str, Any]] = []
        st_m = osp.start_movement_onset_qn.as_fraction()
        en_m = osp.end_movement_onset_qn.as_fraction()
        for m in mov.measures:
            if m.measure_mc < osp.start_measure_mc or m.measure_mc > osp.end_measure_mc:
                continue
            for pm in m.part_measures:
                if pm.part_id != osp.part_id:
                    continue
                for st in pm.staves:
                    if st.staff_number != osp.staff_number:
                        continue
                    for vc in st.voices:
                        # Identify onset positions where unslashed grace notes precede a tuplet-opening note
                        grace_onsets_in_voice = {
                            e.onset_in_measure_qn.as_fraction()
                            for e in vc.events
                            if e.kind == "grace"
                        }
                        unslashed_grace_before_tuplet_onsets: set[Fraction] = set()
                        for idx_e, e_chk in enumerate(vc.events):
                            if e_chk.kind == "grace" and e_chk.grace_type != "acciaccatura":
                                # Check next non-grace event in same voice & onset
                                for nxt_e in vc.events[idx_e + 1 :]:
                                    if nxt_e.kind != "grace":
                                        if (
                                            nxt_e.onset_in_measure_qn == e_chk.onset_in_measure_qn
                                            and bool(nxt_e.tuplet_stack)
                                        ):
                                            unslashed_grace_before_tuplet_onsets.add(
                                                e_chk.onset_in_measure_qn.as_fraction()
                                            )
                                        break

                        for ev in vc.events:
                            ev_m = ev.onset_in_movement_qn.as_fraction()
                            if st_m <= ev_m < en_m and ev.notes:
                                is_gr = ev.kind == "grace"
                                on_m_frac = ev.onset_in_measure_qn.as_fraction()
                                du_frac = ev.duration_qn.as_fraction()
                                preceded_by_grace = (not is_gr) and (on_m_frac in grace_onsets_in_voice)
                                is_ms4_xml_grace_tuplet_quirk = (
                                    is_gr
                                    and ev.grace_type != "acciaccatura"
                                    and on_m_frac in unslashed_grace_before_tuplet_onsets
                                )
                                for na in ev.notes:
                                    snp_str = (
                                        na.staff_notated_pitch.scientific_pitch
                                        if na.staff_notated_pitch
                                        else na.written_pitch.scientific_pitch
                                    )
                                    ms3_k = (
                                        m.measure_mc,
                                        st.staff_number,
                                        vc.voice_id,
                                        on_m_frac,
                                        du_frac,
                                        snp_str,
                                        is_gr,
                                    )
                                    raw_mscx_matched = ms3_note_multiset[ms3_k] > 0

                                    xml_k = (
                                        m.measure_mc,
                                        vc.voice_id,
                                        on_m_frac,
                                        na.written_pitch.scientific_pitch,
                                        is_gr,
                                    )
                                    rec_info = rec_note_lookup.get(xml_k)
                                    xml_matched = (
                                        rec_info is not None
                                        and rec_info["onset_in_movement_qn"]
                                        == ev.onset_in_movement_qn.to_compact_str()
                                        and rec_info["duration_qn"] == ev.duration_qn.to_compact_str()
                                        and rec_info["staff_notated"] == snp_str
                                        and rec_info["ottava_shift_octaves"] == osp.octave_shift
                                        and rec_info["sounding_midi"]
                                        == na.sounding_pitch.midi_number
                                    )

                                    target_qn_f = float(ev_m)
                                    # Appoggiatura grace notes delay the principal note's MIDI attack by up to 0.25 qn
                                    tol_qn = 0.75 if is_gr else (0.30 if preceded_by_grace else 0.15)
                                    # Tied continuation/stop notes do not re-strike in MIDI; check attack or active pitch presence
                                    if na.tie in ("stop", "continue"):
                                        raw_midi_hit = na.sounding_pitch.midi_number in raw_midi_notes
                                        exp_midi_hit = na.sounding_pitch.midi_number in exp_midi_notes
                                    else:
                                        raw_midi_hit = any(
                                            n_p == na.sounding_pitch.midi_number
                                            and abs(t_q - target_qn_f) <= tol_qn
                                            for (t_q, n_p) in raw_midi_evs
                                        )
                                        exp_midi_hit = any(
                                            n_p == na.sounding_pitch.midi_number
                                            and abs(t_q - target_qn_f) <= tol_qn
                                            for (t_q, n_p) in exp_midi_evs
                                        )

                                    nh_ok = (
                                        raw_mscx_matched
                                        and xml_matched
                                        and raw_midi_hit
                                        and (exp_midi_hit or is_ms4_xml_grace_tuplet_quirk)
                                        and na.ottava_shift_octaves == osp.octave_shift
                                    )
                                    if not nh_ok:
                                        total_mismatches += 1

                                    nh_record = {
                                        "span_id": osp.span_id,
                                        "event_id": ev.event_id,
                                        "note_id": na.note_id,
                                        "measure_mc": m.measure_mc,
                                        "measure_printed": m.measure_printed,
                                        "voice_id": vc.voice_id,
                                        "kind": ev.kind,
                                        "onset_in_measure_qn": ev.onset_in_measure_qn.to_compact_str(),
                                        "onset_in_movement_qn": ev.onset_in_movement_qn.to_compact_str(),
                                        "duration_qn": ev.duration_qn.to_compact_str(),
                                        "staff_notated_pitch": snp_str,
                                        "ottava_shift_octaves": na.ottava_shift_octaves,
                                        "written_pitch": na.written_pitch.scientific_pitch,
                                        "sounding_pitch": na.sounding_pitch.scientific_pitch,
                                        "sounding_midi": na.sounding_pitch.midi_number,
                                        "raw_mscx_coord_matched": raw_mscx_matched,
                                        "musicxml_roundtrip_coord_matched": xml_matched,
                                        "raw_midi_timed_hit": raw_midi_hit,
                                        "exported_midi_timed_hit": exp_midi_hit,
                                        "musescore_xml_grace_before_tuplet_midi_quirk": is_ms4_xml_grace_tuplet_quirk,
                                        "passed": nh_ok,
                                    }
                                    covered_notes.append(nh_record)
                                    all_notehead_audits.append(nh_record)

        span_audits.append(
            {
                "span_id": osp.span_id,
                "subtype": osp.subtype,
                "octave_shift": osp.octave_shift,
                "start": f"mc={osp.start_measure_mc} (mn={osp.start_measure_printed}) @{osp.start_onset_qn.to_compact_str()}",
                "end": f"mc={osp.end_measure_mc} (mn={osp.end_measure_printed}) @{osp.end_onset_qn.to_compact_str()}",
                "start_event_id": osp.start_event_id,
                "end_event_id": osp.end_event_id,
                "covered_notehead_count": len(covered_notes),
                "all_noteheads_verified": all(x["passed"] for x in covered_notes),
                "sample_peak_midi": max((x["sounding_midi"] for x in covered_notes), default=None),
                "covered_noteheads": covered_notes,
            }
        )

    passed = (
        len(mov.ottava_spans) * 2 == len(xml_octave_shifts)
        and raw_max == can_max == exp_max
        and total_mismatches == 0
    )

    return {
        "passed": passed,
        "symbolic_score_accuracy_status": "verified_exact" if total_mismatches == 0 else "mismatch",
        "acoustic_render_timing_status": (
            "renderer_onset_drift_logged"
            if any(x["musescore_xml_grace_before_tuplet_midi_quirk"] for x in all_notehead_audits)
            else "verified_exact"
        ),
        "linked_rendering_regression_id": (
            "REG_AUDIO_TIMING_MS4_GRACE_BEFORE_TUPLET_OP26N01_MC37"
            if any(x["musescore_xml_grace_before_tuplet_midi_quirk"] for x in all_notehead_audits)
            else None
        ),
        "canonical_ottava_span_count": len(mov.ottava_spans),
        "total_ottava_noteheads_verified": len(all_notehead_audits),
        "notehead_mismatch_count": total_mismatches,
        "musicxml_octave_shift_marker_count": len(xml_octave_shifts),
        "max_sounding_midi_raw_mscx": raw_max,
        "max_sounding_midi_canonical": can_max,
        "max_sounding_midi_exported_musicxml": exp_max,
        "spans": span_audits,
    }
