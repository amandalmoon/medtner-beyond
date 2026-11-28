"""Bidirectional lossless MusicXML 4.0 converter with standard string <voice> and isolated MuseScore compat."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from medtner.registry.ingest import compute_file_sha256
from medtner.score.diagnostics import ConversionDiagnostics, ConversionIssue
from medtner.score.models import (
    OTTAVA_SUBTYPE_TO_OCTAVES,
    AccidentalDisplaySpec,
    BeamState,
    CanonicalScore,
    EditionWitnessLocator,
    EnsembleRole,
    ExternalHarmonyAnnotation,
    GraceType,
    HairpinMarker,
    HairpinSpan,
    InstrumentFamily,
    Measure,
    Movement,
    NoteAtom,
    OttavaSpan,
    OttavaSubtype,
    PartDefinition,
    PartMeasure,
    PedalMarker,
    PedalSpan,
    PitchSpec,
    RationalTime,
    ScoreEvent,
    SlurMarker,
    SlurSpan,
    StaffMeasure,
    TimedStaffAnnotation,
    TimeSignatureSpec,
    TranspositionSpec,
    TupletRatio,
    VoiceStream,
    make_stable_event_id,
    make_stable_note_id,
)
from medtner.score.mscx_parser import _find_nearest_event_id_at_or_before, _link_tied_note_ids

VoiceEncodingMode = Literal["standard_string", "musescore_compat"]

BASE_QN_TO_XML_TYPE: tuple[tuple[Fraction, str], ...] = (
    (Fraction(16, 1), "long"),
    (Fraction(8, 1), "breve"),
    (Fraction(4, 1), "whole"),
    (Fraction(2, 1), "half"),
    (Fraction(1, 1), "quarter"),
    (Fraction(1, 2), "eighth"),
    (Fraction(1, 4), "16th"),
    (Fraction(1, 8), "32nd"),
    (Fraction(1, 16), "64th"),
    (Fraction(1, 32), "128th"),
    (Fraction(1, 64), "256th"),
)

CANONICAL_TO_XML_ARTIC: dict[str, str] = {
    "accent": "accent",
    "strong_accent": "strong-accent",
    "staccato": "staccato",
    "staccatissimo": "staccatissimo",
    "tenuto": "tenuto",
    "detached_legato": "detached-legato",
    "spiccato": "spiccato",
    "breath_mark": "breath-mark",
}
XML_TO_CANONICAL_ARTIC: dict[str, str] = {v: k for k, v in CANONICAL_TO_XML_ARTIC.items()}

CANONICAL_TO_XML_ORNAMENT: dict[str, str] = {
    "trill": "trill-mark",
    "mordent": "mordent",
    "inverted_mordent": "inverted-mordent",
    "turn": "turn",
    "inverted_turn": "inverted-turn",
}
XML_TO_CANONICAL_ORNAMENT: dict[str, str] = {v: k for k, v in CANONICAL_TO_XML_ORNAMENT.items()}

VALID_XML_ACCIDENTALS: frozenset[str] = frozenset(
    {
        "sharp",
        "natural",
        "flat",
        "double-sharp",
        "sharp-sharp",
        "flat-flat",
        "natural-sharp",
        "natural-flat",
        "triple-sharp",
        "triple-flat",
    }
)

STANDARD_DYNAMICS: frozenset[str] = frozenset(
    {"pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff", "sf", "sfz", "sfp", "fp", "rfz", "fz"}
)

# Strictly pure graphical tags in MusicXML (NOT stem, beam, or accidental!)
PURE_GRAPHICAL_XML_TAGS: frozenset[str] = frozenset(
    {"print", "sound", "notehead", "lyric"}
)


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else max(abs(a), abs(b), 1)


def _decompose_unmodified_qn_to_type_and_dots(unmodified_qn: Fraction) -> tuple[str | None, int]:
    for base_qn, xml_type in BASE_QN_TO_XML_TYPE:
        for dots in range(0, 4):
            mult = Fraction((1 << (dots + 1)) - 1, 1 << dots)
            if base_qn * mult == unmodified_qn:
                return xml_type, dots
    return None, 0


def _clef_to_sign_and_line(clef_name: str | None) -> tuple[str, str]:
    c = (clef_name or "treble").lower()
    if c == "bass":
        return "F", "4"
    if c == "alto":
        return "C", "3"
    if c == "tenor":
        return "C", "4"
    return "G", "2"


def _sign_and_line_to_clef(sign: str, line: str) -> str:
    s = sign.upper()
    if s == "F":
        return "bass"
    if s == "C" and line == "3":
        return "alto"
    if s == "C" and line == "4":
        return "tenor"
    return "treble"


def _ottava_subtype_to_xml_type_and_size(subtype: OttavaSubtype) -> tuple[str, str]:
    # In MusicXML 4.0: 8va alta shifts visual display DOWN 8 steps ("down", "8"); 8vb shifts display UP ("up", "8")
    if subtype == "8va":
        return "down", "8"
    if subtype == "8vb":
        return "up", "8"
    if subtype == "15ma":
        return "down", "15"
    return "up", "15"


def _xml_octave_shift_to_subtype(shift_type: str, size_str: str) -> OttavaSubtype:
    size = int(size_str or "8")
    if shift_type == "down":
        return "15ma" if size >= 15 else "8va"
    return "15mb" if size >= 15 else "8vb"


def _encode_xml_voice(
    *,
    staff_number: int,
    voice_pos: int,
    voice_stream: VoiceStream,
    mode: VoiceEncodingMode,
) -> tuple[str, bool]:
    """Encode <voice> either as standard MusicXML xs:string or isolated MuseScore integer compat."""
    if mode == "standard_string":
        if voice_stream.divisi_group:
            return f"S{staff_number}V{voice_stream.voice_id}__DIV__{voice_stream.divisi_group}", False
        return f"S{staff_number}V{voice_stream.voice_id}", False

    # Isolated MuseScore 4 C++ integer voice compatibility layer
    if voice_stream.voice_id.isdigit() and 1 <= int(voice_stream.voice_id) <= 4:
        local_v_int = int(voice_stream.voice_id)
        needs_meta = bool(voice_stream.divisi_group)
    else:
        local_v_int = voice_pos
        needs_meta = True
    return str((staff_number - 1) * 4 + local_v_int), needs_meta


def convert_musicxml_to_musescore_voice_compat(musicxml_text: str) -> str:
    """Isolated compatibility adapter converting standard string <voice> MusicXML for MuseScore 4 CLI."""
    score = parse_musicxml_to_canonical(musicxml_text=musicxml_text, strict=False)
    return export_canonical_to_musicxml(score, voice_encoding="musescore_compat")


def export_canonical_to_musicxml(
    score: CanonicalScore,
    *,
    voice_encoding: VoiceEncodingMode = "standard_string",
    movement_index: int | None = None,
) -> str:
    """Export a CanonicalScore movement to W3C-valid MusicXML 4.0 (failing closed on multi-movement truncation)."""
    if movement_index is None:
        if len(score.movements) > 1:
            raise ValueError(
                f"CanonicalScore {score.work_id!r} contains {len(score.movements)} movements; "
                "pass explicit movement_index or call export_canonical_movements_to_musicxml to "
                "prevent silent movement[0] truncation."
            )
        mov = score.movements[0]
    else:
        if movement_index < 0 or movement_index >= len(score.movements):
            raise IndexError(
                f"movement_index={movement_index} out of range for {len(score.movements)} movement(s)."
            )
        mov = score.movements[movement_index]

    root = ET.Element("score-partwise", {"version": "4.0"})

    work_el = ET.SubElement(root, "work")
    ET.SubElement(work_el, "work-number").text = score.work_id
    ET.SubElement(work_el, "work-title").text = mov.title

    ident_el = ET.SubElement(root, "identification")
    misc_el = ET.SubElement(ident_el, "miscellaneous")
    meta_fields = {
        "medtner:schema_version": score.schema_version,
        "medtner:work_id": score.work_id,
        "medtner:edition_id": score.edition_id,
        "medtner:score_version_id": score.score_version_id,
        "medtner:movement_id": mov.movement_id,
        "medtner:is_synthetic_fixture": str(score.is_synthetic_fixture).lower(),
    }
    if len(score.movements) > 1 or mov.movement_number != 1:
        meta_fields["medtner:movement_number"] = str(mov.movement_number)
    if mov.attacca_next:
        meta_fields["medtner:attacca_next"] = "true"
    if score.source_file_sha256:
        meta_fields["medtner:source_file_sha256"] = score.source_file_sha256
    if score.source_relpath:
        meta_fields["medtner:source_relpath"] = score.source_relpath

    for k, v in meta_fields.items():
        mf = ET.SubElement(misc_el, "miscellaneous-field", {"name": k})
        mf.text = v

    part_list_el = ET.SubElement(root, "part-list")
    for part_def in score.parts:
        sp_el = ET.SubElement(part_list_el, "score-part", {"id": part_def.part_id})
        ET.SubElement(sp_el, "part-name").text = part_def.display_name
        if part_def.abbreviation:
            ET.SubElement(sp_el, "part-abbreviation").text = part_def.abbreviation
        si_el = ET.SubElement(sp_el, "score-instrument", {"id": f"{part_def.part_id}-I1"})
        ET.SubElement(si_el, "instrument-name").text = part_def.instrument_code

    # Index OttavaSpan start & stop boundaries by (part_id, staff_number, measure_mc)
    ottava_starts_by_ms: dict[tuple[str, int, int], list[tuple[Fraction, OttavaSpan]]] = defaultdict(list)
    ottava_stops_by_ms: dict[tuple[str, int, int], list[tuple[Fraction, OttavaSpan]]] = defaultdict(list)
    for osp in mov.ottava_spans:
        ottava_starts_by_ms[(osp.part_id, osp.staff_number, osp.start_measure_mc)].append(
            (osp.start_onset_qn.as_fraction(), osp)
        )
        ottava_stops_by_ms[(osp.part_id, osp.staff_number, osp.end_measure_mc)].append(
            (osp.end_onset_qn.as_fraction(), osp)
        )

    for part_def in score.parts:
        part_el = ET.SubElement(root, "part", {"id": part_def.part_id})

        divisions = 1
        for m in mov.measures:
            divisions = _lcm(divisions, m.actual_duration_qn.den)
            for pm in m.part_measures:
                if pm.part_id != part_def.part_id:
                    continue
                for st in pm.staves:
                    for ta in st.timed_annotations:
                        divisions = _lcm(divisions, ta.onset_in_measure_qn.den)
                    for vc in st.voices:
                        for ev in vc.events:
                            divisions = _lcm(divisions, ev.onset_in_measure_qn.den)
                            divisions = _lcm(divisions, ev.duration_qn.den)
        for osp in mov.ottava_spans:
            if osp.part_id == part_def.part_id:
                divisions = _lcm(divisions, osp.start_onset_qn.den)
                divisions = _lcm(divisions, osp.end_onset_qn.den)

        prev_key_fifths: int | None = None
        prev_ts: tuple[int, int] | None = None
        prev_clefs: dict[int, str] = {}

        for m_idx, m in enumerate(mov.measures):
            m_attrib = {"number": m.measure_printed}
            if m.is_anacrusis:
                m_attrib["implicit"] = "yes"
            m_el = ET.SubElement(part_el, "measure", m_attrib)

            pm = next((x for x in m.part_measures if x.part_id == part_def.part_id), None)
            staves_list = pm.staves if pm is not None else []

            need_key = m_idx == 0 or (m.key_fifths is not None and m.key_fifths != prev_key_fifths)
            cur_ts = (m.time_signature.beats, m.time_signature.beat_type)
            need_ts = m_idx == 0 or (cur_ts != prev_ts)
            changed_clefs: list[tuple[int, str]] = []
            for st in staves_list:
                c_val = st.clef or "treble"
                if m_idx == 0 or prev_clefs.get(st.staff_number) != c_val:
                    changed_clefs.append((st.staff_number, c_val))
                    prev_clefs[st.staff_number] = c_val

            if m_idx == 0 or need_key or need_ts or changed_clefs:
                attr_el = ET.SubElement(m_el, "attributes")
                if m_idx == 0:
                    ET.SubElement(attr_el, "divisions").text = str(divisions)
                if need_key and m.key_fifths is not None:
                    key_el = ET.SubElement(attr_el, "key")
                    ET.SubElement(key_el, "fifths").text = str(m.key_fifths)
                    if m.key_mode:
                        ET.SubElement(key_el, "mode").text = m.key_mode
                    prev_key_fifths = m.key_fifths
                if need_ts:
                    time_el = ET.SubElement(attr_el, "time")
                    ET.SubElement(time_el, "beats").text = str(m.time_signature.beats)
                    ET.SubElement(time_el, "beat-type").text = str(m.time_signature.beat_type)
                    prev_ts = cur_ts
                if m_idx == 0 and part_def.staves_count > 1:
                    ET.SubElement(attr_el, "staves").text = str(part_def.staves_count)
                for s_num, c_val in changed_clefs:
                    sign, line = _clef_to_sign_and_line(c_val)
                    c_attrib = {"number": str(s_num)} if part_def.staves_count > 1 else {}
                    c_el = ET.SubElement(attr_el, "clef", c_attrib)
                    ET.SubElement(c_el, "sign").text = sign
                    ET.SubElement(c_el, "line").text = line
                if m_idx == 0 and part_def.transposition.is_transposing:
                    tr_el = ET.SubElement(attr_el, "transpose")
                    chrom = part_def.transposition.chromatic_semitones
                    diat = part_def.transposition.diatonic_steps
                    oct_chg = int(chrom / 12) if abs(chrom) >= 12 else 0
                    rem_chrom = chrom - oct_chg * 12
                    rem_diat = diat - oct_chg * 7
                    ET.SubElement(tr_el, "diatonic").text = str(rem_diat)
                    ET.SubElement(tr_el, "chromatic").text = str(rem_chrom)
                    if oct_chg != 0:
                        ET.SubElement(tr_el, "octave-change").text = str(oct_chg)

            if m.tempo_text or m.tempo_bpm_qn:
                dir_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                dt_el = ET.SubElement(dir_el, "direction-type")
                ET.SubElement(dt_el, "words").text = m.tempo_text or ""
                if m.tempo_bpm_qn:
                    ET.SubElement(dir_el, "sound", {"tempo": f"{m.tempo_bpm_qn:.2f}"})

            for sys_txt in m.system_texts:
                dir_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                dt_el = ET.SubElement(dir_el, "direction-type")
                ET.SubElement(
                    dt_el,
                    "other-direction",
                    {"print-object": "yes"},
                ).text = f"medtner-system-text:{sys_txt}"

            cursor_div = 0
            for st in staves_list:
                # Track ottava starts/stops to emit on primary voice of this staff
                pending_otv_starts = list(
                    sorted(
                        ottava_starts_by_ms.get((part_def.part_id, st.staff_number, m.measure_mc), []),
                        key=lambda x: x[0],
                    )
                )
                pending_otv_stops = list(
                    sorted(
                        ottava_stops_by_ms.get((part_def.part_id, st.staff_number, m.measure_mc), []),
                        key=lambda x: x[0],
                    )
                )

                for v_pos, v_stream in enumerate(st.voices, start=1):
                    xml_voice_str, needs_voice_meta = _encode_xml_voice(
                        staff_number=st.staff_number,
                        voice_pos=v_pos,
                        voice_stream=v_stream,
                        mode=voice_encoding,
                    )

                    if cursor_div > 0:
                        bk_el = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_el, "duration").text = str(cursor_div)
                        cursor_div = 0

                    if needs_voice_meta:
                        d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                        dt_el = ET.SubElement(d_el, "direction-type")
                        div_part = v_stream.divisi_group or ""
                        ET.SubElement(
                            dt_el,
                            "other-direction",
                            {"print-object": "no"},
                        ).text = f"medtner-voice-meta:{v_stream.voice_id}|{div_part}"
                        ET.SubElement(d_el, "voice").text = xml_voice_str
                        if part_def.staves_count > 1:
                            ET.SubElement(d_el, "staff").text = str(st.staff_number)

                    evs = v_stream.events
                    for ev_i, ev in enumerate(evs):
                        ev_onset_frac = ev.onset_in_measure_qn.as_fraction()
                        target_onset_div = int(ev_onset_frac * divisions)

                        if target_onset_div > cursor_div:
                            fw_el = ET.SubElement(m_el, "forward")
                            ET.SubElement(fw_el, "duration").text = str(target_onset_div - cursor_div)
                            ET.SubElement(fw_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(fw_el, "staff").text = str(st.staff_number)
                            cursor_div = target_onset_div
                        elif target_onset_div < cursor_div:
                            bk_el = ET.SubElement(m_el, "backup")
                            ET.SubElement(bk_el, "duration").text = str(cursor_div - target_onset_div)
                            cursor_div = target_onset_div

                        # Emit Ottava stops/starts occurring at or before this onset on voice 1 of this staff
                        if v_pos == 1:
                            while pending_otv_stops and pending_otv_stops[0][0] <= ev_onset_frac:
                                _, osp = pending_otv_stops.pop(0)
                                _, o_size = _ottava_subtype_to_xml_type_and_size(osp.subtype)
                                d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                                dt_el = ET.SubElement(d_el, "direction-type")
                                ET.SubElement(
                                    dt_el,
                                    "octave-shift",
                                    {"type": "stop", "size": o_size, "number": "1"},
                                )
                                ET.SubElement(d_el, "voice").text = xml_voice_str
                                if part_def.staves_count > 1:
                                    ET.SubElement(d_el, "staff").text = str(st.staff_number)

                            while pending_otv_starts and pending_otv_starts[0][0] <= ev_onset_frac:
                                _, osp = pending_otv_starts.pop(0)
                                o_type, o_size = _ottava_subtype_to_xml_type_and_size(osp.subtype)
                                d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                                dt_el = ET.SubElement(d_el, "direction-type")
                                ET.SubElement(
                                    dt_el,
                                    "octave-shift",
                                    {"type": o_type, "size": o_size, "number": "1"},
                                )
                                ET.SubElement(d_el, "voice").text = xml_voice_str
                                if part_def.staves_count > 1:
                                    ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        if ev.dynamic_context:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            dyn_el = ET.SubElement(dt_el, "dynamics")
                            if ev.dynamic_context.lower() in STANDARD_DYNAMICS:
                                ET.SubElement(dyn_el, ev.dynamic_context.lower())
                            else:
                                ET.SubElement(dyn_el, "other-dynamics").text = ev.dynamic_context
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        for hp in ev.hairpins:
                            if hp.voice_scope == "voice_specific":
                                s_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                                sdt_el = ET.SubElement(s_el, "direction-type")
                                eff_vid = hp.voice_id or v_stream.voice_id
                                ET.SubElement(
                                    sdt_el,
                                    "other-direction",
                                    {"print-object": "no"},
                                ).text = f"medtner-hairpin-scope:voice_specific|{eff_vid}|{hp.number}"
                                ET.SubElement(s_el, "voice").text = xml_voice_str
                                if part_def.staves_count > 1:
                                    ET.SubElement(s_el, "staff").text = str(st.staff_number)

                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "wedge",
                                {"type": hp.kind, "number": str(hp.number)},
                            )
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        # Emit before-note pedal markers (starts, changes, or pre-onset stops)
                        if ev.pedal_markers:
                            for pm_mark in ev.pedal_markers:
                                if pm_mark.kind in ("start", "change") or (
                                    pm_mark.kind == "stop" and pm_mark.placement == "before"
                                ):
                                    d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                                    dt_el = ET.SubElement(d_el, "direction-type")
                                    ET.SubElement(
                                        dt_el, "pedal", {"type": pm_mark.kind, "line": "yes"}
                                    )
                                    ET.SubElement(d_el, "voice").text = xml_voice_str
                                    if part_def.staves_count > 1:
                                        ET.SubElement(d_el, "staff").text = str(st.staff_number)
                        elif ev.pedal_state in ("down", "change", "half"):
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            p_type = "start" if ev.pedal_state in ("down", "half") else "change"
                            ET.SubElement(dt_el, "pedal", {"type": p_type, "line": "yes"})
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        for stxt in ev.staff_text:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(dt_el, "words", {"xml:lang": "it"}).text = stxt
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        for ext_h in ev.external_harmony_labels:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "other-direction",
                                {"print-object": "no"},
                            ).text = f"medtner-ext-harmony:{ext_h.corpus_source}|{ext_h.raw_label}"
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        if ev.playing_technique:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "other-direction",
                                {"print-object": "yes"},
                            ).text = f"medtner-tech:{ev.playing_technique}"
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        if ev.cross_staff_offset != 0:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "other-direction",
                                {"print-object": "no"},
                            ).text = f"medtner-cross-staff:{ev.cross_staff_offset}"
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        prev_ts_stack: list[TupletRatio] = []
                        for prev_k in range(ev_i - 1, -1, -1):
                            if evs[prev_k].kind != "grace":
                                prev_ts_stack = evs[prev_k].tuplet_stack
                                break
                        next_ts_stack: list[TupletRatio] = []
                        for next_k in range(ev_i + 1, len(evs)):
                            if evs[next_k].kind != "grace":
                                next_ts_stack = evs[next_k].tuplet_stack
                                break

                        tuplet_starts: list[tuple[int, TupletRatio]] = []
                        tuplet_stops: list[int] = []
                        if ev.kind != "grace":
                            for lvl, tr in enumerate(ev.tuplet_stack):
                                if lvl >= len(prev_ts_stack) or prev_ts_stack[lvl] != tr:
                                    tuplet_starts.append((lvl + 1, tr))
                            for lvl, tr in enumerate(ev.tuplet_stack):
                                if lvl >= len(next_ts_stack) or next_ts_stack[lvl] != tr:
                                    tuplet_stops.append(lvl + 1)

                        dur_frac = ev.duration_qn.as_fraction()
                        dur_div = int(dur_frac * divisions)

                        tuplet_mult = Fraction(1, 1)
                        total_actual = 1
                        total_normal = 1
                        for tr in ev.tuplet_stack:
                            tuplet_mult *= Fraction(tr.normal_notes, tr.actual_notes)
                            total_actual *= tr.actual_notes
                            total_normal *= tr.normal_notes

                        if ev.kind == "rest":
                            n_el = ET.SubElement(m_el, "note")
                            unmod_qn = dur_frac / tuplet_mult
                            xml_type, dots = _decompose_unmodified_qn_to_type_and_dots(unmod_qn)
                            if xml_type is None and dur_frac == m.actual_duration_qn.as_fraction():
                                ET.SubElement(n_el, "rest", {"measure": "yes"})
                            else:
                                ET.SubElement(n_el, "rest")
                            ET.SubElement(n_el, "duration").text = str(dur_div)
                            ET.SubElement(n_el, "voice").text = xml_voice_str
                            if xml_type is not None:
                                ET.SubElement(n_el, "type").text = xml_type
                                for _ in range(dots):
                                    ET.SubElement(n_el, "dot")
                            if ev.tuplet_stack:
                                tm_el = ET.SubElement(n_el, "time-modification")
                                ET.SubElement(tm_el, "actual-notes").text = str(total_actual)
                                ET.SubElement(tm_el, "normal-notes").text = str(total_normal)
                            if part_def.staves_count > 1:
                                ET.SubElement(n_el, "staff").text = str(st.staff_number)
                            if tuplet_starts or tuplet_stops or ev.fermata != "none":
                                not_el = ET.SubElement(n_el, "notations")
                                _append_tuplet_notations(not_el, tuplet_starts, tuplet_stops)
                                if ev.fermata != "none":
                                    ET.SubElement(not_el, "fermata", {"type": ev.fermata})
                            cursor_div += dur_div
                        else:
                            is_grace = ev.kind == "grace"
                            if is_grace:
                                xml_type = ev.grace_note_type or (
                                    "16th"
                                    if ev.grace_type == "grace16"
                                    else "32nd"
                                    if ev.grace_type == "grace32"
                                    else "eighth"
                                )
                                dots = 0
                            else:
                                unmod_qn = dur_frac / tuplet_mult
                                xml_type, dots = _decompose_unmodified_qn_to_type_and_dots(unmod_qn)

                            for atom_idx, atom in enumerate(ev.notes):
                                n_el = ET.SubElement(m_el, "note")
                                if is_grace:
                                    g_attrib: dict[str, str] = {}
                                    if ev.grace_type == "acciaccatura":
                                        g_attrib["slash"] = "yes"
                                    elif ev.grace_type == "appoggiatura":
                                        g_attrib["slash"] = "no"
                                    ET.SubElement(n_el, "grace", g_attrib)
                                if atom_idx > 0:
                                    ET.SubElement(n_el, "chord")

                                p_el = ET.SubElement(n_el, "pitch")
                                ET.SubElement(p_el, "step").text = atom.written_pitch.step
                                if atom.written_pitch.alter != 0:
                                    ET.SubElement(p_el, "alter").text = str(atom.written_pitch.alter)
                                ET.SubElement(p_el, "octave").text = str(atom.written_pitch.octave)

                                if not is_grace:
                                    ET.SubElement(n_el, "duration").text = str(dur_div)

                                if atom.tie in ("stop", "continue"):
                                    ET.SubElement(n_el, "tie", {"type": "stop"})
                                if atom.tie in ("start", "continue"):
                                    ET.SubElement(n_el, "tie", {"type": "start"})

                                ET.SubElement(n_el, "voice").text = xml_voice_str
                                if xml_type is not None:
                                    ET.SubElement(n_el, "type").text = xml_type
                                    for _ in range(dots):
                                        ET.SubElement(n_el, "dot")

                                # W3C MusicXML 4.0 XSD child order: <accidental> before <time-modification>, <stem>, <staff>, <beam>, <notations>
                                if atom.accidental_display is not None:
                                    ad = atom.accidental_display
                                    if ad.alter_name not in VALID_XML_ACCIDENTALS:
                                        raise ValueError(
                                            f"Unsupported MusicXML accidental alter_name {ad.alter_name!r} "
                                            f"on event {ev.event_id!r}."
                                        )
                                    acc_val = ad.alter_name
                                    acc_attr: dict[str, str] = {}
                                    if ad.role == "cautionary":
                                        acc_attr["cautionary"] = "yes"
                                    elif ad.role == "editorial":
                                        acc_attr["editorial"] = "yes"
                                    if ad.bracket_style == "parentheses":
                                        acc_attr["parentheses"] = "yes"
                                    elif ad.bracket_style == "brackets":
                                        acc_attr["bracket"] = "yes"
                                    ET.SubElement(n_el, "accidental", acc_attr).text = acc_val

                                if not is_grace and ev.tuplet_stack:
                                    tm_el = ET.SubElement(n_el, "time-modification")
                                    ET.SubElement(tm_el, "actual-notes").text = str(total_actual)
                                    ET.SubElement(tm_el, "normal-notes").text = str(total_normal)

                                if atom_idx == 0 and ev.stem_direction in ("up", "down", "double"):
                                    ET.SubElement(n_el, "stem").text = ev.stem_direction

                                effective_staff = atom.staff_override or st.staff_number
                                if part_def.staves_count > 1:
                                    ET.SubElement(n_el, "staff").text = str(effective_staff)

                                if atom_idx == 0:
                                    if ev.beam_state in ("begin", "continue", "end"):
                                        ET.SubElement(n_el, "beam", {"number": "1"}).text = ev.beam_state
                                    for b_lvl in sorted(ev.secondary_beams.keys()):
                                        ET.SubElement(
                                            n_el, "beam", {"number": str(b_lvl)}
                                        ).text = ev.secondary_beams[b_lvl]

                                need_notations = (
                                    atom.tie != "none"
                                    or atom.fingering is not None
                                    or atom.string_number is not None
                                    or atom.bowing != "none"
                                    or (
                                        atom_idx == 0
                                        and (
                                            tuplet_starts
                                            or tuplet_stops
                                            or ev.slurs
                                            or ev.articulations
                                            or ev.ornaments
                                            or ev.fermata != "none"
                                            or ev.arpeggiated
                                        )
                                    )
                                )
                                if need_notations:
                                    not_el = ET.SubElement(n_el, "notations")
                                    if atom.tie in ("stop", "continue"):
                                        ET.SubElement(not_el, "tied", {"type": "stop"})
                                    if atom.tie in ("start", "continue"):
                                        ET.SubElement(not_el, "tied", {"type": "start"})

                                    if atom_idx == 0:
                                        _append_tuplet_notations(not_el, tuplet_starts, tuplet_stops)
                                        for sl in ev.slurs:
                                            ET.SubElement(
                                                not_el,
                                                "slur",
                                                {
                                                    "type": sl.boundary,
                                                    "number": str(sl.number),
                                                },
                                            )
                                        if ev.articulations:
                                            art_box = ET.SubElement(not_el, "articulations")
                                            for art in ev.articulations:
                                                xml_art = CANONICAL_TO_XML_ARTIC.get(art)
                                                if xml_art:
                                                    ET.SubElement(art_box, xml_art)
                                                else:
                                                    ET.SubElement(
                                                        art_box, "other-articulation"
                                                    ).text = art
                                        if ev.ornaments:
                                            orn_box = ET.SubElement(not_el, "ornaments")
                                            for orn in ev.ornaments:
                                                xml_orn = CANONICAL_TO_XML_ORNAMENT.get(orn)
                                                if xml_orn:
                                                    ET.SubElement(orn_box, xml_orn)
                                                else:
                                                    ET.SubElement(
                                                        orn_box, "other-ornament"
                                                    ).text = orn
                                        if ev.fermata != "none":
                                            ET.SubElement(not_el, "fermata", {"type": ev.fermata})
                                        if ev.arpeggiated:
                                            ET.SubElement(not_el, "arpeggiate")

                                    if atom.fingering or atom.string_number or atom.bowing != "none":
                                        tech_box = ET.SubElement(not_el, "technical")
                                        if atom.fingering:
                                            ET.SubElement(tech_box, "fingering").text = atom.fingering
                                        if atom.string_number:
                                            ET.SubElement(tech_box, "string").text = str(
                                                atom.string_number
                                            )
                                        if atom.bowing == "up":
                                            ET.SubElement(tech_box, "up-bow")
                                        elif atom.bowing == "down":
                                            ET.SubElement(tech_box, "down-bow")

                            cursor_div += dur_div

                        # Emit post-note pedal stop markers after event advance
                        after_ped_stops = (
                            sum(
                                1
                                for pm_m in ev.pedal_markers
                                if pm_m.kind == "stop" and pm_m.placement == "after"
                            )
                            if ev.pedal_markers
                            else (1 if ev.pedal_state == "up" else 0)
                        )
                        for _ in range(after_ped_stops):
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(dt_el, "pedal", {"type": "stop", "line": "yes"})
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                        if ev.beam_state == "no_beam":
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el, "other-direction", {"print-object": "no"}
                            ).text = "medtner-beam:no_beam"
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                    # Emit any trailing Ottava stops occurring at measure end on voice 1
                    if v_pos == 1 and pending_otv_stops:
                        cur_qn_now = Fraction(cursor_div, divisions)
                        while pending_otv_stops and pending_otv_stops[0][0] <= cur_qn_now:
                            _, osp = pending_otv_stops.pop(0)
                            _, o_size = _ottava_subtype_to_xml_type_and_size(osp.subtype)
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "octave-shift",
                                {"type": "stop", "size": o_size, "number": "1"},
                            )
                            ET.SubElement(d_el, "voice").text = xml_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

                # Emit detached TimedStaffAnnotations on this staff at their exact rational onsets
                if st.timed_annotations:
                    base_v_stream = st.voices[0] if st.voices else VoiceStream(voice_id="1")
                    ta_voice_str, _ = _encode_xml_voice(
                        staff_number=st.staff_number,
                        voice_pos=1,
                        voice_stream=base_v_stream,
                        mode=voice_encoding,
                    )
                    for ta in st.timed_annotations:
                        ta_div = int(ta.onset_in_measure_qn.as_fraction() * divisions)
                        if ta_div > cursor_div:
                            fw_el = ET.SubElement(m_el, "forward")
                            ET.SubElement(fw_el, "duration").text = str(ta_div - cursor_div)
                            ET.SubElement(fw_el, "voice").text = ta_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(fw_el, "staff").text = str(st.staff_number)
                            cursor_div = ta_div
                        elif ta_div < cursor_div:
                            bk_el = ET.SubElement(m_el, "backup")
                            ET.SubElement(bk_el, "duration").text = str(cursor_div - ta_div)
                            cursor_div = ta_div

                        if ta.kind == "dynamic":
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            dyn_el = ET.SubElement(dt_el, "dynamics")
                            if ta.value.lower() in STANDARD_DYNAMICS:
                                ET.SubElement(dyn_el, ta.value.lower())
                            else:
                                ET.SubElement(dyn_el, "other-dynamics").text = ta.value
                            ET.SubElement(d_el, "voice").text = ta_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)
                        elif ta.kind == "external_harmony":
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            c_src = ta.corpus_source or "external_corpus"
                            ET.SubElement(
                                dt_el,
                                "other-direction",
                                {"print-object": "no"},
                            ).text = f"medtner-ext-harmony:{c_src}|{ta.value}"
                            ET.SubElement(d_el, "voice").text = ta_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)
                        elif ta.kind == "staff_text":
                            d_el = ET.SubElement(m_el, "direction", {"placement": "above"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(dt_el, "words", {"xml:lang": "it"}).text = ta.value
                            ET.SubElement(d_el, "voice").text = ta_voice_str
                            if part_def.staves_count > 1:
                                ET.SubElement(d_el, "staff").text = str(st.staff_number)

            if m.barline_right in ("end", "light-heavy"):
                bl = ET.SubElement(m_el, "barline", {"location": "right"})
                ET.SubElement(bl, "bar-style").text = "light-heavy"
            elif m.barline_right in ("double", "light-light"):
                bl = ET.SubElement(m_el, "barline", {"location": "right"})
                ET.SubElement(bl, "bar-style").text = "light-light"

    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    )
    return header + body + "\n"


def _append_tuplet_notations(
    not_el: ET.Element,
    starts: list[tuple[int, TupletRatio]],
    stops: list[int],
) -> None:
    for num, tr in starts:
        t_el = ET.SubElement(
            not_el,
            "tuplet",
            {"type": "start", "number": str(num), "bracket": "yes"},
        )
        ta = ET.SubElement(t_el, "tuplet-actual")
        ET.SubElement(ta, "tuplet-number").text = str(tr.actual_notes)
        if tr.normal_type:
            ET.SubElement(ta, "tuplet-type").text = tr.normal_type
        tn = ET.SubElement(t_el, "tuplet-normal")
        ET.SubElement(tn, "tuplet-number").text = str(tr.normal_notes)
        if tr.normal_type:
            ET.SubElement(tn, "tuplet-type").text = tr.normal_type
    for num in reversed(stops):
        ET.SubElement(not_el, "tuplet", {"type": "stop", "number": str(num)})


def _decode_xml_voice_token(
    raw_voice: str,
    staff_num: int,
    voice_meta_map: dict[tuple[int, str], tuple[str, str | None]],
) -> tuple[str, str | None]:
    """Decode standard MusicXML xs:string <voice> (or compat integer) into (voice_id, divisi_group)."""
    v_clean = raw_voice.strip() or "1"
    if (staff_num, v_clean) in voice_meta_map:
        return voice_meta_map[(staff_num, v_clean)]
    divisi: str | None = None
    if "__DIV__" in v_clean:
        v_clean, divisi = v_clean.split("__DIV__", 1)
    prefix = f"S{staff_num}V"
    if v_clean.startswith(prefix):
        return (v_clean[len(prefix) :] or "1"), divisi
    if v_clean.isdigit():
        v_int = int(v_clean)
        offset = (staff_num - 1) * 4
        if staff_num > 1 and v_int > offset:
            return str(v_int - offset), divisi
        return str(v_int), divisi
    return v_clean, divisi


def _infer_family_and_role_xml(
    name: str, inst_code: str, total_parts: int
) -> tuple[InstrumentFamily, EnsembleRole]:
    low = f"{name} {inst_code}".lower()
    if any(k in low for k in ("piano", "klavier", "harpsichord", "organ")):
        fam: InstrumentFamily = "keyboard"
    elif "harp" in low:
        fam = "harp_plucked"
    elif any(
        k in low
        for k in ("violin", "vln", "viola", "vla", "cello", "contrabass", "double bass", "string")
    ):
        fam = "strings"
    elif any(
        k in low for k in ("flute", "piccolo", "oboe", "english horn", "clarinet", "cl_", "bassoon")
    ):
        fam = "woodwinds"
    elif any(k in low for k in ("horn", "hn_", "trumpet", "trombone", "tuba")):
        fam = "brass"
    elif any(k in low for k in ("timpani", "percussion", "drum", "cymbal")):
        fam = "percussion"
    elif any(k in low for k in ("voice", "soprano", "alto", "tenor", "bass")):
        fam = "voice"
    else:
        fam = "keyboard"

    if total_parts == 1 or "solo" in low:
        role: EnsembleRole = "soloist"
    elif any(
        k in low
        for k in ("violins i", "violins ii", "violas", "cellos", "section", "vln_i", "vln_ii")
    ):
        role = "orchestra_section"
    else:
        role = "orchestra_principal"
    return fam, role


def _prescan_musicxml_ottava_spans(
    *,
    part_id: str,
    measure_els: list[ET.Element],
    movement_id: str,
) -> list[dict[str, Any]]:
    """Pre-scan <octave-shift> directions in a MusicXML <part> to build exact OttavaSpan intervals."""
    divisions = 1
    cum_mov_qn = Fraction(0, 1)
    open_by_staff: dict[tuple[int, int], dict[str, Any]] = {}
    completed: list[dict[str, Any]] = []
    seq = 0

    for m_idx, m_el in enumerate(measure_els):
        mc = m_idx + 1
        mn_printed = m_el.attrib.get("number", str(mc))
        cursor_qn = Fraction(0, 1)
        max_reach_qn = Fraction(0, 1)

        for child in m_el:
            if child.tag == "attributes":
                dt = child.findtext("divisions")
                if dt:
                    divisions = int(dt)
            elif child.tag == "backup":
                cursor_qn -= Fraction(int(child.findtext("duration") or "0"), divisions)
            elif child.tag == "forward":
                cursor_qn += Fraction(int(child.findtext("duration") or "0"), divisions)
                if cursor_qn > max_reach_qn:
                    max_reach_qn = cursor_qn
            elif child.tag == "direction":
                s_num = int(child.findtext("staff") or "1")
                for os_el in child.findall("./direction-type/octave-shift"):
                    os_type = os_el.attrib.get("type", "down")
                    os_num = int(os_el.attrib.get("number", "1"))
                    os_size = os_el.attrib.get("size", "8")
                    mov_on = cum_mov_qn + cursor_qn
                    if os_type in ("down", "up"):
                        subtype = _xml_octave_shift_to_subtype(os_type, os_size)
                        seq += 1
                        open_by_staff[(s_num, os_num)] = {
                            "span_id": f"otv.{movement_id}.{part_id}.s{s_num}.{seq}",
                            "part_id": part_id,
                            "staff_number": s_num,
                            "subtype": subtype,
                            "octave_shift": OTTAVA_SUBTYPE_TO_OCTAVES[subtype],
                            "start_measure_mc": mc,
                            "start_measure_printed": mn_printed,
                            "start_onset_qn": RationalTime(cursor_qn),
                            "start_movement_onset_qn": RationalTime(mov_on),
                            "start_event_id": None,
                            "end_measure_mc": mc,
                            "end_measure_printed": mn_printed,
                            "end_onset_qn": RationalTime(cursor_qn),
                            "end_movement_onset_qn": RationalTime(mov_on),
                            "end_event_id": None,
                        }
                    elif os_type == "stop":
                        sp = open_by_staff.pop((s_num, os_num), None)
                        if sp is not None:
                            sp["end_measure_mc"] = mc
                            sp["end_measure_printed"] = mn_printed
                            sp["end_onset_qn"] = RationalTime(cursor_qn)
                            sp["end_movement_onset_qn"] = RationalTime(mov_on)
                            completed.append(sp)
            elif child.tag == "note":
                if child.find("grace") is None and child.find("chord") is None:
                    d_val = int(child.findtext("duration") or "0")
                    cursor_qn += Fraction(d_val, divisions)
                    if cursor_qn > max_reach_qn:
                        max_reach_qn = cursor_qn

        cum_mov_qn += max_reach_qn

    return completed


def parse_musicxml_to_canonical(
    *,
    musicxml_path: Path | None = None,
    musicxml_text: str | None = None,
    work_id: str | None = None,
    edition_id: str | None = None,
    score_version_id: str | None = None,
    source_relpath: str | None = None,
    is_synthetic_fixture: bool | None = None,
    strict: bool = True,
) -> CanonicalScore:
    """Parse a MusicXML 3.x/4.0 document into CanonicalScore v1.1.0 with spans, beams, and stable IDs."""
    if musicxml_path is not None:
        source_sha256, _ = compute_file_sha256(musicxml_path)
        raw_xml = musicxml_path.read_text(encoding="utf-8")
    elif musicxml_text is not None:
        source_sha256 = None
        raw_xml = musicxml_text
    else:
        raise ValueError("Provide either musicxml_path or musicxml_text.")

    root = ET.fromstring(raw_xml)
    if root.tag != "score-partwise":
        raise ValueError(
            f"Unsupported root MusicXML element <{root.tag}>; expected <score-partwise>."
        )

    misc_meta: dict[str, str] = {}
    for mf in root.findall("./identification/miscellaneous/miscellaneous-field"):
        k = mf.attrib.get("name", "")
        if k and mf.text is not None:
            misc_meta[k] = mf.text.strip()

    resolved_work_id = (
        work_id
        or misc_meta.get("medtner:work_id")
        or (root.findtext("./work/work-number") or "UNKNOWN_WORK").strip()
    )
    resolved_edition_id = (
        edition_id or misc_meta.get("medtner:edition_id") or "EDITION_MUSICXML"
    )
    resolved_version_id = (
        score_version_id or misc_meta.get("medtner:score_version_id") or "musicxml@1.1.0"
    )
    resolved_mov_id = misc_meta.get("medtner:movement_id") or "mov_1"
    resolved_mov_number = int(misc_meta.get("medtner:movement_number") or "1")
    resolved_attacca_next = misc_meta.get("medtner:attacca_next") == "true"
    resolved_source_sha = misc_meta.get("medtner:source_file_sha256") or source_sha256
    resolved_synthetic = (
        is_synthetic_fixture
        if is_synthetic_fixture is not None
        else (misc_meta.get("medtner:is_synthetic_fixture") == "true")
    )
    mov_title = (
        root.findtext("./work/work-title")
        or root.findtext("./movement-title")
        or "Movement 1"
    ).strip()

    issues: list[ConversionIssue] = []
    engraving_counts: Counter[str] = Counter()

    score_part_els = root.findall("./part-list/score-part")
    part_xml_map: dict[str, ET.Element] = {p.attrib["id"]: p for p in root.findall("./part")}
    total_parts = len(score_part_els)

    parts: list[PartDefinition] = []
    part_transpositions: dict[str, TranspositionSpec] = {}

    for sp_el in score_part_els:
        pid = sp_el.attrib["id"]
        pname = (sp_el.findtext("part-name") or pid).strip()
        pabbr = (sp_el.findtext("part-abbreviation") or "").strip()
        inst_code = (
            sp_el.findtext("./score-instrument/instrument-name")
            or pname.lower().replace(" ", "_")
        ).strip()

        p_body = part_xml_map.get(pid)
        staves_cnt = 1
        trans_spec = TranspositionSpec()
        if p_body is not None:
            st_txt = p_body.findtext("./measure/attributes/staves")
            if st_txt:
                staves_cnt = int(st_txt)
            tr_el = p_body.find("./measure/attributes/transpose")
            if tr_el is not None:
                diat = int(tr_el.findtext("diatonic") or "0")
                chrom = int(tr_el.findtext("chromatic") or "0")
                oct_c = int(tr_el.findtext("octave-change") or "0")
                total_chrom = chrom + oct_c * 12
                total_diat = diat + oct_c * 7
                trans_spec = TranspositionSpec(
                    is_transposing=(total_chrom != 0 or total_diat != 0),
                    chromatic_semitones=total_chrom,
                    diatonic_steps=total_diat,
                )

        fam, role = _infer_family_and_role_xml(pname, inst_code, total_parts)
        part_def = PartDefinition(
            part_id=pid,
            display_name=pname,
            abbreviation=pabbr,
            instrument_family=fam,
            instrument_code=inst_code,
            ensemble_role=role,
            staves_count=staves_cnt,
            transposition=trans_spec,
        )
        parts.append(part_def)
        part_transpositions[pid] = trans_spec

    all_part_measure_els: dict[str, list[ET.Element]] = {
        p.part_id: part_xml_map[p.part_id].findall("./measure") for p in parts
    }
    num_measures = len(all_part_measure_els[parts[0].part_id])
    for p in parts[1:]:
        p_m_len = len(all_part_measure_els[p.part_id])
        if p_m_len != num_measures:
            issues.append(
                ConversionIssue(
                    code="PART_MEASURE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    loss_classification="musicological_critical_loss",
                    stage="reconstruct",
                    element_tag="measure",
                    message=(
                        f"Part {p.part_id!r} has {p_m_len} measures vs "
                        f"{num_measures} in part {parts[0].part_id!r}."
                    ),
                    part_id=p.part_id,
                )
            )

    # Pre-scan <octave-shift> spans per part
    raw_ottavas_by_part: dict[str, list[dict[str, Any]]] = {
        p.part_id: _prescan_musicxml_ottava_spans(
            part_id=p.part_id,
            measure_els=all_part_measure_els[p.part_id],
            movement_id=resolved_mov_id,
        )
        for p in parts
    }

    part_divisions: dict[str, int] = {p.part_id: 1 for p in parts}
    part_ts: dict[str, TimeSignatureSpec] = {
        p.part_id: TimeSignatureSpec(beats=4, beat_type=4) for p in parts
    }
    part_key_fifths: dict[str, int | None] = {p.part_id: None for p in parts}
    part_key_mode: dict[str, str | None] = {p.part_id: None for p in parts}
    part_clefs: dict[tuple[str, int], str] = {}

    part_slur_counters: Counter[str] = Counter()
    open_slur_records: dict[tuple[str, int], tuple[str, int, str, int, Fraction, str]] = {}
    slur_spans_out: list[SlurSpan] = []

    hp_counter = 0
    open_hairpins: dict[
        tuple[str, int, str, int], tuple[str, str, str | None, str, int, Fraction, str | None]
    ] = {}
    hairpin_spans_out: list[HairpinSpan] = []

    ped_counter = 0
    open_pedals: dict[tuple[str, int], tuple[str, int, Fraction, str | None]] = {}
    pedal_spans_out: list[PedalSpan] = []

    staff_pitched_timeline: dict[tuple[str, int], list[tuple[Fraction, str]]] = defaultdict(list)
    active_tuplet_levels: dict[tuple[str, int, str], dict[int, TupletRatio]] = defaultdict(dict)

    measures_out: list[Measure] = []
    cumulative_mov_qn = Fraction(0, 1)

    for m_idx in range(num_measures):
        mc = m_idx + 1
        m0_el = all_part_measure_els[parts[0].part_id][m_idx]
        mn_printed = m0_el.attrib.get("number", str(mc))
        is_anacrusis = m0_el.attrib.get("implicit") == "yes" or mn_printed == "0"

        measure_tempo_text: str | None = None
        measure_tempo_bpm: float | None = None
        measure_sys_texts: list[str] = []
        measure_barline_right: str | None = None
        measure_max_dur_qn = Fraction(0, 1)
        part_measures_raw: dict[str, tuple[list[StaffMeasure], Fraction]] = {}

        for part_def in parts:
            pid = part_def.part_id
            staves_cnt = part_def.staves_count
            trans_spec = part_transpositions[pid]
            m_el = all_part_measure_els[pid][m_idx]

            for bl in m_el.findall("./barline"):
                if bl.find("repeat") is not None or bl.find("ending") is not None:
                    issues.append(
                        ConversionIssue(
                            code="UNSUPPORTED_MUSICXML_REPEAT_OR_VOLTA",
                            severity="musicological_critical",
                            loss_classification="musicological_critical_loss",
                            stage="reconstruct",
                            element_tag="repeat",
                            message=f"Measure mc={mc} contains repeat/volta markup without unfolding policy.",
                            part_id=pid,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )
                if bl.attrib.get("location", "right") == "right":
                    bs = (bl.findtext("bar-style") or "").strip()
                    if bs:
                        measure_barline_right = bs

            cursor_qn = Fraction(0, 1)
            max_reach_qn = Fraction(0, 1)
            voice_meta_map: dict[tuple[int, str], tuple[str, str | None]] = {}
            voice_divisi_map: dict[tuple[int, str], str | None] = {}
            voice_events: dict[tuple[int, str], list[ScoreEvent]] = defaultdict(list)
            onset_ord_by_sv: dict[tuple[int, str], Counter[tuple[int, int, str]]] = defaultdict(
                Counter
            )
            tuplet_seq_counter = 0

            pending_dyn: dict[int, str | None] = defaultdict(lambda: None)
            pending_hp: dict[int, list[HairpinMarker]] = defaultdict(list)
            pending_pedal_state: dict[int, str] = defaultdict(lambda: "none")
            pending_pedal_marks: dict[int, list[PedalMarker]] = defaultdict(list)
            pending_words: dict[int, list[str]] = defaultdict(list)
            pending_ext_harm: dict[int, list[ExternalHarmonyAnnotation]] = defaultdict(list)
            pending_tech: dict[int, str | None] = defaultdict(lambda: None)
            pending_cross_staff: dict[int, int] = defaultdict(int)
            pending_no_beam: dict[int, bool] = defaultdict(bool)
            pending_hp_scope_override: dict[tuple[int, int], tuple[str, str]] = {}
            voice_home_staff: dict[str, int] = {}
            last_base_sv: tuple[int, str] | None = None
            timed_ann_by_staff: dict[int, list[TimedStaffAnnotation]] = defaultdict(list)

            def flush_unconsumed_directions_xml(at_qn: Fraction) -> None:
                on_rt = RationalTime(at_qn)
                for st_k in range(1, staves_cnt + 1):
                    if pending_dyn[st_k] is not None:
                        timed_ann_by_staff[st_k].append(
                            TimedStaffAnnotation(
                                kind="dynamic",
                                onset_in_measure_qn=on_rt,
                                value=pending_dyn[st_k] or "",
                            )
                        )
                        pending_dyn[st_k] = None
                    for w_v in pending_words[st_k]:
                        timed_ann_by_staff[st_k].append(
                            TimedStaffAnnotation(
                                kind="staff_text",
                                onset_in_measure_qn=on_rt,
                                value=w_v,
                            )
                        )
                    pending_words[st_k] = []
                    for eh_v in pending_ext_harm[st_k]:
                        timed_ann_by_staff[st_k].append(
                            TimedStaffAnnotation(
                                kind="external_harmony",
                                onset_in_measure_qn=on_rt,
                                value=eh_v.raw_label,
                                corpus_source=eh_v.corpus_source,
                            )
                        )
                    pending_ext_harm[st_k] = []

            for child in m_el:
                ctag = child.tag
                if ctag in PURE_GRAPHICAL_XML_TAGS:
                    engraving_counts[ctag] += 1
                    continue

                if ctag == "attributes":
                    div_txt = child.findtext("divisions")
                    if div_txt:
                        part_divisions[pid] = int(div_txt)
                    fifths_txt = child.findtext("./key/fifths")
                    if fifths_txt is not None:
                        part_key_fifths[pid] = int(fifths_txt)
                    mode_txt = (child.findtext("./key/mode") or "").strip().lower()
                    if mode_txt in ("major", "minor"):
                        part_key_mode[pid] = mode_txt
                    beats_txt = child.findtext("./time/beats")
                    bt_txt = child.findtext("./time/beat-type")
                    if beats_txt and bt_txt:
                        part_ts[pid] = TimeSignatureSpec(
                            beats=int(beats_txt), beat_type=int(bt_txt)
                        )
                    for c_el in child.findall("./clef"):
                        s_num = int(c_el.attrib.get("number", "1"))
                        sign = c_el.findtext("sign") or "G"
                        line = c_el.findtext("line") or "2"
                        part_clefs[(pid, s_num)] = _sign_and_line_to_clef(sign, line)
                    continue

                if ctag == "backup":
                    d_val = int(child.findtext("duration") or "0")
                    if d_val != 0:
                        flush_unconsumed_directions_xml(cursor_qn)
                    cursor_qn -= Fraction(d_val, part_divisions[pid])
                    last_base_sv = None
                    continue

                if ctag == "forward":
                    d_val = int(child.findtext("duration") or "0")
                    if d_val != 0:
                        flush_unconsumed_directions_xml(cursor_qn)
                    cursor_qn += Fraction(d_val, part_divisions[pid])
                    if cursor_qn > max_reach_qn:
                        max_reach_qn = cursor_qn
                    last_base_sv = None
                    continue

                if ctag == "direction":
                    s_num = int(child.findtext("staff") or "1")
                    d_voice_raw = (child.findtext("voice") or "1").strip()
                    snd = child.find("sound")
                    if snd is not None and "tempo" in snd.attrib:
                        measure_tempo_bpm = float(snd.attrib["tempo"])

                    for dt in child.findall("./direction-type"):
                        for dt_child in dt:
                            if dt_child.tag == "dynamics":
                                for d_sub in dt_child:
                                    val_d = (
                                        (d_sub.text or "").strip() or None
                                        if d_sub.tag == "other-dynamics"
                                        else d_sub.tag
                                    )
                                    if val_d:
                                        if pending_dyn[s_num] is not None:
                                            timed_ann_by_staff[s_num].append(
                                                TimedStaffAnnotation(
                                                    kind="dynamic",
                                                    onset_in_measure_qn=RationalTime(cursor_qn),
                                                    value=pending_dyn[s_num] or "",
                                                )
                                            )
                                        pending_dyn[s_num] = val_d
                            elif dt_child.tag == "wedge":
                                w_type = dt_child.attrib.get("type", "crescendo")
                                w_num = int(dt_child.attrib.get("number", "1"))
                                scope_ovr = pending_hp_scope_override.pop((s_num, w_num), None)
                                eff_scope = scope_ovr[0] if scope_ovr else "staff"
                                eff_vid = scope_ovr[1] if scope_ovr else None
                                scope_key = eff_vid if (eff_scope == "voice_specific" and eff_vid) else "*"
                                if w_type in ("crescendo", "diminuendo"):
                                    hp_counter += 1
                                    sp_id = f"hp.{resolved_mov_id}.{pid}.s{s_num}.{hp_counter}"
                                    open_hairpins[(pid, s_num, scope_key, w_num)] = (
                                        sp_id,
                                        w_type,
                                        eff_vid,
                                        eff_scope,
                                        mc,
                                        cursor_qn,
                                        None,
                                    )
                                    pending_hp[s_num].append(
                                        HairpinMarker(
                                            kind=w_type,  # type: ignore[arg-type]
                                            number=w_num,
                                            span_id=sp_id,
                                            voice_id=eff_vid,
                                            voice_scope=eff_scope,  # type: ignore[arg-type]
                                        )
                                    )
                                elif w_type == "stop":
                                    open_hp = open_hairpins.pop((pid, s_num, scope_key, w_num), None)
                                    if open_hp is None:
                                        # Fallback to any open hairpin with matching w_num on (pid, s_num)
                                        for cand_k in list(open_hairpins.keys()):
                                            if cand_k[0] == pid and cand_k[1] == s_num and cand_k[3] == w_num:
                                                open_hp = open_hairpins.pop(cand_k)
                                                break
                                    sp_id = open_hp[0] if open_hp else None
                                    h_vid = open_hp[2] if open_hp else eff_vid
                                    h_scp = open_hp[3] if open_hp else eff_scope
                                    pending_hp[s_num].append(
                                        HairpinMarker(
                                            kind="stop",
                                            number=w_num,
                                            span_id=sp_id,
                                            voice_id=h_vid,
                                            voice_scope=h_scp,  # type: ignore[arg-type]
                                        )
                                    )
                                    if open_hp is not None:
                                        _, k_orig, orig_vid, orig_scp, st_mc, st_on, st_ev = open_hp
                                        last_ev_id = None
                                        for (es, ev_vid_k), ev_l in reversed(list(voice_events.items())):
                                            if es == s_num and ev_l and (orig_vid is None or ev_vid_k == orig_vid):
                                                last_ev_id = ev_l[-1].event_id
                                                break
                                        hairpin_spans_out.append(
                                            HairpinSpan(
                                                span_id=open_hp[0],
                                                part_id=pid,
                                                staff_number=s_num,
                                                voice_id=orig_vid,
                                                voice_scope=orig_scp,  # type: ignore[arg-type]
                                                kind=k_orig,  # type: ignore[arg-type]
                                                start_measure_mc=st_mc,
                                                start_onset_qn=RationalTime(st_on),
                                                start_event_id=st_ev,
                                                end_measure_mc=mc,
                                                end_onset_qn=RationalTime(cursor_qn),
                                                end_event_id=last_ev_id,
                                            )
                                        )
                            elif dt_child.tag == "pedal":
                                p_type = dt_child.attrib.get("type", "")
                                if p_type == "start":
                                    ped_counter += 1
                                    ped_id = f"ped.{resolved_mov_id}.{pid}.s{s_num}.{ped_counter}"
                                    open_pedals[(pid, s_num)] = (ped_id, mc, cursor_qn, None)
                                    pending_pedal_state[s_num] = "down"
                                    pending_pedal_marks[s_num].append(
                                        PedalMarker(kind="start", placement="before", span_id=ped_id)
                                    )
                                elif p_type == "change":
                                    open_p = open_pedals.pop((pid, s_num), None)
                                    if open_p is not None:
                                        last_ev_id = None
                                        for (es, _), ev_l in reversed(list(voice_events.items())):
                                            if es == s_num and ev_l:
                                                last_ev_id = ev_l[-1].event_id
                                                break
                                        pedal_spans_out.append(
                                            PedalSpan(
                                                span_id=open_p[0],
                                                part_id=pid,
                                                staff_number=s_num,
                                                start_measure_mc=open_p[1],
                                                start_onset_qn=RationalTime(open_p[2]),
                                                start_event_id=open_p[3],
                                                end_measure_mc=mc,
                                                end_onset_qn=RationalTime(cursor_qn),
                                                end_event_id=last_ev_id,
                                            )
                                        )
                                    ped_counter += 1
                                    new_ped_id = f"ped.{resolved_mov_id}.{pid}.s{s_num}.{ped_counter}"
                                    open_pedals[(pid, s_num)] = (new_ped_id, mc, cursor_qn, None)
                                    pending_pedal_state[s_num] = "change"
                                    pending_pedal_marks[s_num].append(
                                        PedalMarker(kind="change", placement="before", span_id=new_ped_id)
                                    )
                                elif p_type == "stop":
                                    open_p = open_pedals.pop((pid, s_num), None)
                                    ped_id = open_p[0] if open_p else None
                                    attached = False
                                    last_ev_id = None
                                    for (es, _), ev_list in reversed(list(voice_events.items())):
                                        if es == s_num and ev_list:
                                            last_e = ev_list[-1]
                                            last_ev_id = last_e.event_id
                                            end_qn = (
                                                last_e.onset_in_measure_qn.as_fraction()
                                                + last_e.duration_qn.as_fraction()
                                            )
                                            if end_qn == cursor_qn:
                                                new_marks = list(last_e.pedal_markers) + [
                                                    PedalMarker(kind="stop", placement="after", span_id=ped_id)
                                                ]
                                                upd_p: dict[str, Any] = {"pedal_markers": new_marks}
                                                if last_e.pedal_state == "none":
                                                    upd_p["pedal_state"] = "up"
                                                ev_list[-1] = last_e.model_copy(update=upd_p)
                                                attached = True
                                                break
                                    if open_p is not None:
                                        pedal_spans_out.append(
                                            PedalSpan(
                                                span_id=open_p[0],
                                                part_id=pid,
                                                staff_number=s_num,
                                                start_measure_mc=open_p[1],
                                                start_onset_qn=RationalTime(open_p[2]),
                                                start_event_id=open_p[3],
                                                end_measure_mc=mc,
                                                end_onset_qn=RationalTime(cursor_qn),
                                                end_event_id=last_ev_id,
                                            )
                                        )
                                    if not attached:
                                        pending_pedal_state[s_num] = "up"
                                        pending_pedal_marks[s_num].append(
                                            PedalMarker(kind="stop", placement="before", span_id=ped_id)
                                        )
                            elif dt_child.tag == "words":
                                w_txt = (dt_child.text or "").strip()
                                if w_txt:
                                    if (
                                        cursor_qn == 0
                                        and snd is not None
                                        and "tempo" in snd.attrib
                                        and measure_tempo_text is None
                                    ):
                                        measure_tempo_text = w_txt
                                    else:
                                        pending_words[s_num].append(w_txt)
                            elif dt_child.tag == "other-direction":
                                od_txt = (dt_child.text or "").strip()
                                if od_txt.startswith("medtner-voice-meta:"):
                                    payload_v = od_txt.split(":", 1)[1]
                                    orig_vid, orig_div = payload_v.split("|", 1)
                                    voice_meta_map[(s_num, d_voice_raw)] = (
                                        orig_vid,
                                        orig_div or None,
                                    )
                                elif od_txt.startswith("medtner-ext-harmony:"):
                                    payload_h = od_txt.split(":", 1)[1]
                                    c_src, r_lbl = payload_h.split("|", 1)
                                    pending_ext_harm[s_num].append(
                                        ExternalHarmonyAnnotation(
                                            corpus_source=c_src,
                                            raw_label=r_lbl,
                                            is_project_functional_interpretation=False,
                                        )
                                    )
                                elif od_txt.startswith("medtner-harmony:"):
                                    r_lbl = od_txt.split(":", 1)[1]
                                    pending_ext_harm[s_num].append(
                                        ExternalHarmonyAnnotation(
                                            corpus_source="musicxml_direction",
                                            raw_label=r_lbl,
                                            is_project_functional_interpretation=False,
                                        )
                                    )
                                elif od_txt.startswith("medtner-tech:"):
                                    pending_tech[s_num] = od_txt.split(":", 1)[1]
                                elif od_txt.startswith("medtner-hairpin-scope:"):
                                    sc_parts = od_txt.split(":", 1)[1].split("|")
                                    if len(sc_parts) == 3:
                                        pending_hp_scope_override[(s_num, int(sc_parts[2]))] = (
                                            sc_parts[0],
                                            sc_parts[1],
                                        )
                                elif od_txt.startswith("medtner-cross-staff:"):
                                    pending_cross_staff[s_num] = int(od_txt.split(":", 1)[1])
                                elif od_txt.startswith("medtner-system-text:"):
                                    measure_sys_texts.append(od_txt.split(":", 1)[1])
                                elif od_txt == "medtner-beam:no_beam":
                                    pending_no_beam[s_num] = True
                                elif od_txt:
                                    pending_words[s_num].append(od_txt)
                            elif dt_child.tag in ("octave-shift", "metronome"):
                                # <octave-shift> already pre-scanned losslessly into OttavaSpan!
                                pass
                            else:
                                issues.append(
                                    ConversionIssue(
                                        code="UNHANDLED_DIRECTION_TYPE",
                                        severity="analytical_warning",
                                        loss_classification="analytical_metadata_warning",
                                        stage="reconstruct",
                                        element_tag=dt_child.tag,
                                        message=f"Direction-type <{dt_child.tag}> recorded.",
                                        part_id=pid,
                                        staff_number=s_num,
                                        measure_mc=mc,
                                        measure_printed=mn_printed,
                                    )
                                )
                    continue

                if ctag == "harmony":
                    r_step = child.findtext("./root/root-step") or child.findtext("./numeral/numeral-root") or ""
                    k_txt = child.findtext("kind") or ""
                    pending_ext_harm[1].append(
                        ExternalHarmonyAnnotation(
                            corpus_source="musicxml_harmony_tag",
                            raw_label=f"{r_step}:{k_txt}".strip(":"),
                            is_project_functional_interpretation=False,
                        )
                    )
                    continue

                if ctag == "barline":
                    continue

                if ctag != "note":
                    issues.append(
                        ConversionIssue(
                            code="UNHANDLED_MEASURE_ELEMENT",
                            severity="analytical_warning",
                            loss_classification="analytical_metadata_warning",
                            stage="reconstruct",
                            element_tag=ctag,
                            message=f"Measure element <{ctag}> recorded.",
                            part_id=pid,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )
                    continue

                # Parse <note> (supporting cross-staff voices & split-staff chords cleanly)
                note_staff_raw = int(child.findtext("staff") or "1")
                raw_voice = (child.findtext("voice") or "1").strip()
                is_chord_continuation = child.find("chord") is not None

                if is_chord_continuation and last_base_sv is not None:
                    s_num, voice_id = last_base_sv
                    c_off = note_staff_raw - s_num
                else:
                    s_num = note_staff_raw
                    c_off = 0
                    # 1. Explicit medtner-cross-staff marker
                    for cand_s in range(1, staves_cnt + 1):
                        if (
                            pending_cross_staff.get(cand_s, 0) != 0
                            and cand_s + pending_cross_staff[cand_s] == note_staff_raw
                        ):
                            s_num = cand_s
                            c_off = pending_cross_staff[cand_s]
                            break
                    else:
                        # 2. Standard string <voice> prefix S{home}V... or established home staff in measure
                        if raw_voice.startswith("S") and "V" in raw_voice:
                            s_part = raw_voice[1 : raw_voice.index("V")]
                            if s_part.isdigit():
                                home_cand = int(s_part)
                                if 1 <= home_cand <= staves_cnt:
                                    s_num = home_cand
                                    c_off = note_staff_raw - s_num
                        elif raw_voice in voice_home_staff:
                            s_num = voice_home_staff[raw_voice]
                            c_off = note_staff_raw - s_num
                        else:
                            voice_home_staff[raw_voice] = note_staff_raw

                    voice_id, divisi_grp = _decode_xml_voice_token(raw_voice, s_num, voice_meta_map)
                    if divisi_grp is not None:
                        voice_divisi_map[(s_num, voice_id)] = divisi_grp
                    elif (s_num, voice_id) not in voice_divisi_map:
                        voice_divisi_map[(s_num, voice_id)] = None

                grace_el = child.find("grace")
                is_grace = grace_el is not None
                is_rest = child.find("rest") is not None

                dur_div = int(child.findtext("duration") or "0")
                ev_dur_qn = Fraction(0, 1) if is_grace else Fraction(dur_div, part_divisions[pid])
                note_xml_type = (child.findtext("type") or "").strip() or None

                # Compute active Ottava shift on (pid, s_num) at onset_mov_qn
                # Note: for chord continuation, onset is the base note's onset
                ev_list_cur = voice_events[(s_num, voice_id)]
                if is_chord_continuation:
                    if not ev_list_cur:
                        raise ValueError(
                            f"Encountered <chord/> without preceding base note at mc={mc}, part={pid}"
                        )
                    prev_ev = ev_list_cur[-1]
                    chord_mov_qn = prev_ev.onset_in_movement_qn.as_fraction()
                    otv_shift = _active_ottava_shift(
                        raw_ottavas_by_part[pid], s_num, chord_mov_qn
                    )
                    new_idx = len(prev_ev.notes)
                    base_w_loc = prev_ev.witness_locators[0]
                    atom = _parse_note_atom_v1_1(
                        child,
                        trans_spec=trans_spec,
                        ottava_shift=otv_shift,
                        event_id=prev_ev.event_id,
                        atom_idx=new_idx,
                        base_witness=base_w_loc,
                        home_staff=s_num,
                        note_staff_raw=note_staff_raw,
                    )
                    updated_notes = list(prev_ev.notes) + [atom]
                    new_kind = "grace" if prev_ev.kind == "grace" else "chord"
                    # Recompute stable event_id ONLY if single 'note' promoted to 'chord'
                    if prev_ev.kind == "note" and new_kind == "chord":
                        ord_c = onset_ord_by_sv[(s_num, voice_id)]
                        ok_key = (
                            prev_ev.onset_in_measure_qn.num,
                            prev_ev.onset_in_measure_qn.den,
                            "chord",
                        )
                        o_idx = ord_c[ok_key]
                        ord_c[ok_key] += 1
                        new_ev_id = make_stable_event_id(
                            movement_id=resolved_mov_id,
                            part_id=pid,
                            staff_number=s_num,
                            voice_id=voice_id,
                            measure_mc=mc,
                            onset_qn=prev_ev.onset_in_measure_qn,
                            kind="chord",
                            ordinal_at_onset=o_idx,
                        )
                        re_id_notes = [
                            na.model_copy(
                                update={
                                    "note_id": make_stable_note_id(
                                        new_ev_id, k_i, na.written_pitch
                                    )
                                }
                            )
                            for k_i, na in enumerate(updated_notes)
                        ]
                        # Update timeline & open slur/hairpin/pedal start_event_id if referencing prev_ev.event_id
                        _remap_recent_event_id(
                            old_id=prev_ev.event_id,
                            new_id=new_ev_id,
                            timeline=staff_pitched_timeline[(pid, s_num)],
                            open_slurs=open_slur_records,
                            slur_spans=slur_spans_out,
                            open_hairpins=open_hairpins,
                            open_pedals=open_pedals,
                        )
                        ev_list_cur[-1] = prev_ev.model_copy(
                            update={
                                "event_id": new_ev_id,
                                "kind": "chord",
                                "notes": re_id_notes,
                            }
                        )
                    else:
                        ev_list_cur[-1] = prev_ev.model_copy(
                            update={"kind": new_kind, "notes": updated_notes}
                        )
                    continue

                onset_m_qn = cursor_qn
                onset_rt = RationalTime(onset_m_qn)
                onset_mov_qn = cumulative_mov_qn + onset_m_qn
                otv_shift = _active_ottava_shift(raw_ottavas_by_part[pid], s_num, onset_mov_qn)

                t_map = active_tuplet_levels[(pid, s_num, voice_id)]
                tuplet_not_els = child.findall("./notations/tuplet")
                for t_el in tuplet_not_els:
                    if t_el.attrib.get("type") == "start":
                        lvl_num = int(t_el.attrib.get("number", "1"))
                        act_txt = t_el.findtext("./tuplet-actual/tuplet-number") or child.findtext(
                            "./time-modification/actual-notes"
                        )
                        norm_txt = t_el.findtext("./tuplet-normal/tuplet-number") or child.findtext(
                            "./time-modification/normal-notes"
                        )
                        n_type = (
                            t_el.findtext("./tuplet-normal/tuplet-type")
                            or child.findtext("./time-modification/normal-type")
                            or None
                        )
                        if act_txt and norm_txt:
                            tuplet_seq_counter += 1
                            t_map[lvl_num] = TupletRatio(
                                actual_notes=int(act_txt),
                                normal_notes=int(norm_txt),
                                normal_type=n_type,
                                tuplet_id=f"XML_TUP_{mc:04d}_{tuplet_seq_counter:04d}",
                            )

                if t_map:
                    current_tuplets = [t_map[k] for k in sorted(t_map.keys())]
                elif not is_grace and child.find("time-modification") is not None:
                    tm = child.find("time-modification")
                    assert tm is not None
                    current_tuplets = [
                        TupletRatio(
                            actual_notes=int(tm.findtext("actual-notes") or "3"),
                            normal_notes=int(tm.findtext("normal-notes") or "2"),
                            normal_type=tm.findtext("normal-type") or None,
                        )
                    ]
                else:
                    current_tuplets = []

                for t_el in tuplet_not_els:
                    if t_el.attrib.get("type") == "stop":
                        lvl_num = int(t_el.attrib.get("number", "1"))
                        t_map.pop(lvl_num, None)

                ev_kind = "rest" if is_rest else ("grace" if is_grace else "note")
                ord_c = onset_ord_by_sv[(s_num, voice_id)]
                ord_key = (onset_rt.num, onset_rt.den, ev_kind)
                ord_idx = ord_c[ord_key]
                ord_c[ord_key] += 1
                ev_id = make_stable_event_id(
                    movement_id=resolved_mov_id,
                    part_id=pid,
                    staff_number=s_num,
                    voice_id=voice_id,
                    measure_mc=mc,
                    onset_qn=onset_rt,
                    kind=ev_kind,
                    ordinal_at_onset=ord_idx,
                )

                ev_slurs: list[SlurMarker] = []
                for sl_el in child.findall("./notations/slur"):
                    b_type = sl_el.attrib.get("type", "start")
                    sl_num = int(sl_el.attrib.get("number", "1"))
                    key_sl = (pid, sl_num)
                    if b_type == "start":
                        part_slur_counters[pid] += 1
                        sl_id = f"sl.{resolved_mov_id}.{pid}.{part_slur_counters[pid]}"
                        open_slur_records[key_sl] = (sl_id, s_num, voice_id, mc, onset_m_qn, ev_id)
                        ev_slurs.append(SlurMarker(slur_id=sl_id, boundary="start", number=sl_num))
                    elif b_type == "stop":
                        rec_sl = open_slur_records.pop(key_sl, None)
                        if rec_sl is not None:
                            sl_id, st_s, st_v, st_mc, st_on, st_ev = rec_sl
                            slur_spans_out.append(
                                SlurSpan(
                                    slur_id=sl_id,
                                    part_id=pid,
                                    start_staff=st_s,
                                    start_voice=st_v,
                                    start_measure_mc=st_mc,
                                    start_onset_qn=RationalTime(st_on),
                                    start_event_id=st_ev,
                                    end_staff=s_num,
                                    end_voice=voice_id,
                                    end_measure_mc=mc,
                                    end_onset_qn=onset_rt,
                                    end_event_id=ev_id,
                                )
                            )
                        else:
                            sl_id = f"sl.unpaired.{pid}.{sl_num}"
                        ev_slurs.append(SlurMarker(slur_id=sl_id, boundary="stop", number=sl_num))

                # Attach start_event_id to any hairpin/pedal opened just before this note
                for hp_k_key, hp_tup in list(open_hairpins.items()):
                    if (
                        hp_k_key[0] == pid
                        and hp_k_key[1] == s_num
                        and hp_tup[6] is None
                        and (hp_k_key[2] in ("*", voice_id))
                    ):
                        open_hairpins[hp_k_key] = (*hp_tup[:6], ev_id)
                if (pid, s_num) in open_pedals and open_pedals[(pid, s_num)][3] is None:
                    op_t = open_pedals[(pid, s_num)]
                    open_pedals[(pid, s_num)] = (op_t[0], op_t[1], op_t[2], ev_id)

                ev_artics: list[str] = []
                for art_parent in child.findall("./notations/articulations"):
                    for a_el in art_parent:
                        if a_el.tag == "other-articulation":
                            if a_el.text:
                                ev_artics.append(a_el.text.strip())
                        elif a_el.tag in XML_TO_CANONICAL_ARTIC:
                            ev_artics.append(XML_TO_CANONICAL_ARTIC[a_el.tag])
                        else:
                            ev_artics.append(a_el.tag)

                ev_orns: list[str] = []
                for orn_parent in child.findall("./notations/ornaments"):
                    for o_el in orn_parent:
                        if o_el.tag in ("wavy-line", "accidental-mark"):
                            continue
                        if o_el.tag == "other-ornament":
                            if o_el.text:
                                ev_orns.append(o_el.text.strip())
                        elif o_el.tag in XML_TO_CANONICAL_ORNAMENT:
                            ev_orns.append(XML_TO_CANONICAL_ORNAMENT[o_el.tag])
                        else:
                            ev_orns.append(o_el.tag)

                ferm_el = child.find("./notations/fermata")
                ev_ferm = "none"
                if ferm_el is not None:
                    ev_ferm = "inverted" if ferm_el.attrib.get("type") == "inverted" else "upright"

                ev_arp = child.find("./notations/arpeggiate") is not None

                stem_txt = (child.findtext("stem") or "").strip().lower()
                stem_dir = stem_txt if stem_txt in ("up", "down", "double") else "none"

                beam_txt = None
                sec_beams: dict[int, str] = {}
                for bm_el in child.findall("beam"):
                    b_num_str = bm_el.attrib.get("number", "1")
                    if bm_el.text and b_num_str.isdigit():
                        b_num = int(b_num_str)
                        b_val = bm_el.text.strip().lower()
                        if b_num == 1:
                            beam_txt = b_val
                        elif b_num >= 2:
                            sec_beams[b_num] = b_val
                if pending_no_beam[s_num]:
                    beam_state: BeamState = "no_beam"
                elif beam_txt in ("begin", "continue", "end"):
                    beam_state = beam_txt  # type: ignore[assignment]
                else:
                    beam_state = "none"

                g_type: GraceType = "none"
                if is_grace:
                    assert grace_el is not None
                    slash_attr = grace_el.attrib.get("slash")
                    if slash_attr == "yes":
                        g_type = "acciaccatura"
                    elif slash_attr == "no":
                        g_type = "appoggiatura"
                    elif note_xml_type == "16th":
                        g_type = "grace16"
                    elif note_xml_type == "32nd":
                        g_type = "grace32"
                    else:
                        g_type = "grace"

                base_witness = EditionWitnessLocator(
                    edition_id=resolved_edition_id,
                    score_version_id=resolved_version_id,
                    source_file_sha256=resolved_source_sha,
                    part_id=pid,
                    staff_number=s_num,
                    voice_id=voice_id,
                    source_measure_mc=mc,
                    source_measure_printed=mn_printed,
                    source_onset_in_measure_qn=onset_rt,
                )

                notes_list = (
                    []
                    if is_rest
                    else [
                        _parse_note_atom_v1_1(
                            child,
                            trans_spec=trans_spec,
                            ottava_shift=otv_shift,
                            event_id=ev_id,
                            atom_idx=0,
                            base_witness=base_witness,
                            home_staff=s_num,
                            note_staff_raw=note_staff_raw,
                        )
                    ]
                )

                if not is_rest:
                    staff_pitched_timeline[(pid, s_num)].append((onset_mov_qn, ev_id))

                ext_h_list = list(pending_ext_harm[s_num])
                new_event = ScoreEvent(
                    event_id=ev_id,
                    kind=ev_kind,  # type: ignore[arg-type]
                    onset_in_measure_qn=onset_rt,
                    onset_in_movement_qn=RationalTime(onset_mov_qn),
                    duration_qn=RationalTime(ev_dur_qn),
                    notes=notes_list,
                    grace_type=g_type,
                    grace_note_type=note_xml_type if is_grace else None,
                    tuplet_stack=[] if is_grace else current_tuplets,
                    beam_state=beam_state,
                    secondary_beams=sec_beams,
                    stem_direction=stem_dir,  # type: ignore[arg-type]
                    cross_staff_offset=c_off,
                    articulations=ev_artics,
                    ornaments=ev_orns,
                    fermata=ev_ferm,  # type: ignore[arg-type]
                    arpeggiated=ev_arp,
                    dynamic_context=pending_dyn[s_num],
                    hairpins=list(pending_hp[s_num]),
                    slur_ids=[s.slur_id for s in ev_slurs],
                    slurs=ev_slurs,
                    pedal_state=pending_pedal_state[s_num],  # type: ignore[arg-type]
                    pedal_markers=list(pending_pedal_marks[s_num]),
                    playing_technique=pending_tech[s_num],
                    staff_text=list(pending_words[s_num]),
                    external_harmony_labels=ext_h_list,
                    harmony_labels=[h.raw_label for h in ext_h_list],
                    witness_locators=[base_witness],
                )
                voice_events[(s_num, voice_id)].append(new_event)
                last_base_sv = None if is_rest else (s_num, voice_id)

                pending_dyn[s_num] = None
                pending_hp[s_num] = []
                pending_pedal_state[s_num] = "none"
                pending_pedal_marks[s_num] = []
                pending_words[s_num] = []
                pending_ext_harm[s_num] = []
                pending_tech[s_num] = None
                pending_cross_staff[s_num] = 0
                pending_no_beam[s_num] = False

                cursor_qn += ev_dur_qn
                if cursor_qn > max_reach_qn:
                    max_reach_qn = cursor_qn

            flush_unconsumed_directions_xml(cursor_qn)

            staves_built: list[StaffMeasure] = []
            for s_num in range(1, staves_cnt + 1):
                matching_keys = [k for k in voice_events.keys() if k[0] == s_num]
                v_streams = [
                    VoiceStream(
                        voice_id=vid,
                        divisi_group=voice_divisi_map.get((s_num, vid)),
                        events=voice_events[(s_num, vid)],
                    )
                    for (_, vid) in matching_keys
                ]
                staves_built.append(
                    StaffMeasure(
                        staff_number=s_num,
                        clef=part_clefs.get((pid, s_num), "treble" if s_num == 1 else "bass"),
                        voices=v_streams,
                        timed_annotations=timed_ann_by_staff[s_num],
                    )
                )

            part_measures_raw[pid] = (staves_built, max_reach_qn)
            if max_reach_qn > measure_max_dur_qn:
                measure_max_dur_qn = max_reach_qn

        ref_pid = parts[0].part_id
        ts_cur = part_ts[ref_pid]
        act_dur_qn = measure_max_dur_qn if measure_max_dur_qn > 0 else ts_cur.nominal_duration_qn

        measures_out.append(
            Measure(
                measure_mc=mc,
                measure_printed=mn_printed,
                is_anacrusis=is_anacrusis,
                time_signature=ts_cur,
                actual_duration_qn=RationalTime(act_dur_qn),
                key_fifths=part_key_fifths[ref_pid],
                key_mode=part_key_mode[ref_pid],  # type: ignore[arg-type]
                tempo_text=measure_tempo_text,
                tempo_bpm_qn=measure_tempo_bpm,
                system_texts=measure_sys_texts,
                barline_right=measure_barline_right,
                part_measures=[
                    PartMeasure(part_id=p.part_id, staves=part_measures_raw[p.part_id][0])
                    for p in parts
                ],
            )
        )
        cumulative_mov_qn += act_dur_qn

    # Link OttavaSpan start_event_id and end_event_id
    ottava_spans_out: list[OttavaSpan] = []
    for pid, sp_list in raw_ottavas_by_part.items():
        for sp_dict in sp_list:
            s_num = int(sp_dict["staff_number"])
            tl = staff_pitched_timeline[(pid, s_num)]
            st_mov = sp_dict["start_movement_onset_qn"].as_fraction()
            en_mov = sp_dict["end_movement_onset_qn"].as_fraction()
            sp_dict["start_event_id"] = _find_nearest_event_id_at_or_before(
                tl, st_mov, at_or_after=True
            )
            sp_dict["end_event_id"] = _find_nearest_event_id_at_or_before(
                tl, en_mov, at_or_after=False
            )
            ottava_spans_out.append(OttavaSpan.model_validate(sp_dict))

    measures_out = _link_tied_note_ids(measures_out)

    repeat_issue_count = sum(
        1
        for iss in issues
        if any(
            tok in iss.code.lower() or tok in iss.element_tag.lower()
            for tok in ("repeat", "volta", "jump", "marker", "ending", "coda", "segno")
        )
    )
    diagnostics = ConversionDiagnostics(
        source_format="musicxml",
        source_file_sha256=resolved_source_sha,
        repeat_inspection_completed=True,
        inspected_movement_ids=[resolved_mov_id],
        active_repeat_volta_jump_count=repeat_issue_count,
        issues=issues,
        engraving_only_tag_counts=dict(sorted(engraving_counts.items())),
    )
    if strict:
        diagnostics.assert_no_musicological_loss()

    return CanonicalScore(
        score_version_id=resolved_version_id,
        work_id=resolved_work_id,
        edition_id=resolved_edition_id,
        source_file_sha256=resolved_source_sha,
        source_relpath=source_relpath,
        source_format="musicxml",
        is_synthetic_fixture=resolved_synthetic,
        parts=parts,
        movements=[
            Movement(
                movement_id=resolved_mov_id,
                movement_number=resolved_mov_number,
                title=mov_title,
                attacca_next=resolved_attacca_next,
                measures=measures_out,
                ottava_spans=ottava_spans_out,
                slur_spans=slur_spans_out,
                hairpin_spans=hairpin_spans_out,
                pedal_spans=pedal_spans_out,
            )
        ],
        diagnostics=diagnostics,
    )


def export_canonical_movements_to_musicxml(
    score: CanonicalScore,
    *,
    voice_encoding: VoiceEncodingMode = "standard_string",
) -> list[tuple[str, str]]:
    """Export all movements of a CanonicalScore as ordered (movement_id, musicxml_str) pairs."""
    return [
        (
            mov.movement_id,
            export_canonical_to_musicxml(
                score, voice_encoding=voice_encoding, movement_index=idx
            ),
        )
        for idx, mov in enumerate(score.movements)
    ]


def parse_musicxml_movements_to_canonical(
    musicxml_texts: list[str],
    *,
    strict: bool = True,
    allow_instrumentation_change: bool = False,
) -> CanonicalScore:
    """Parse an ordered list of per-movement MusicXML 4.0 documents into one multi-movement CanonicalScore."""
    if not musicxml_texts:
        raise ValueError("musicxml_texts must contain at least one movement document.")
    parsed_scores = [
        parse_musicxml_to_canonical(musicxml_text=txt, strict=strict) for txt in musicxml_texts
    ]
    head = parsed_scores[0]
    head_parts_sig = [
        (
            p.part_id,
            p.instrument_code,
            p.staves_count,
            p.transposition.chromatic_semitones,
            p.transposition.diatonic_steps,
        )
        for p in head.parts
    ]
    seen_mov_ids: set[str] = set()
    combined_movements: list[Movement] = []
    for idx, ps in enumerate(parsed_scores, start=1):
        if ps.work_id != head.work_id or ps.edition_id != head.edition_id or ps.score_version_id != head.score_version_id:
            raise ValueError(
                f"Movement #{idx} metadata ({ps.work_id!r}, {ps.edition_id!r}, {ps.score_version_id!r}) "
                f"mismatches Movement #1 ({head.work_id!r}, {head.edition_id!r}, {head.score_version_id!r})."
            )
        ps_parts_sig = [
            (
                p.part_id,
                p.instrument_code,
                p.staves_count,
                p.transposition.chromatic_semitones,
                p.transposition.diatonic_steps,
            )
            for p in ps.parts
        ]
        if not allow_instrumentation_change and ps_parts_sig != head_parts_sig:
            raise ValueError(
                f"Movement #{idx} part/transposition definitions {ps_parts_sig} mismatch Movement #1 {head_parts_sig}."
            )
        mov = ps.movements[0]
        if mov.movement_id in seen_mov_ids:
            raise ValueError(
                f"Duplicate movement_id {mov.movement_id!r} across multi-movement MusicXML inputs."
            )
        seen_mov_ids.add(mov.movement_id)
        if mov.movement_number != idx:
            mov = mov.model_copy(update={"movement_number": idx})
        combined_movements.append(mov)
    all_diags = [ps.diagnostics for ps in parsed_scores]
    merged_diag = head.diagnostics
    if all(d is not None for d in all_diags):
        merged_issues = [iss for d in all_diags if d is not None for iss in d.issues]
        merged_inspected = list(
            dict.fromkeys(
                mid for d in all_diags if d is not None for mid in d.inspected_movement_ids
            )
        )
        all_inspected_flag = all(d.repeat_inspection_completed for d in all_diags if d is not None)
        merged_rep_cnt = (
            sum(d.active_repeat_volta_jump_count for d in all_diags if d is not None and d.active_repeat_volta_jump_count is not None)
            if all(d is not None and d.active_repeat_volta_jump_count is not None for d in all_diags)
            else None
        )
        merged_diag = ConversionDiagnostics(
            source_format=head.diagnostics.source_format if head.diagnostics else "musicxml",
            source_file_sha256=head.source_file_sha256,
            repeat_inspection_completed=all_inspected_flag,
            inspected_movement_ids=merged_inspected,
            active_repeat_volta_jump_count=merged_rep_cnt,
            issues=merged_issues,
            engraving_only_tag_counts=head.diagnostics.engraving_only_tag_counts if head.diagnostics else {},
        )
    return head.model_copy(update={"movements": combined_movements, "diagnostics": merged_diag})


def _active_ottava_shift(
    spans: list[dict[str, Any]], staff_number: int, onset_mov_qn: Fraction
) -> int:
    shift = 0
    for sp in spans:
        if int(sp["staff_number"]) == staff_number:
            st_m = sp["start_movement_onset_qn"].as_fraction()
            en_m = sp["end_movement_onset_qn"].as_fraction()
            if st_m <= onset_mov_qn < en_m:
                shift += int(sp["octave_shift"])
    return shift


def _remap_recent_event_id(
    *,
    old_id: str,
    new_id: str,
    timeline: list[tuple[Fraction, str]],
    open_slurs: dict[tuple[str, int], tuple[str, int, str, int, Fraction, str]],
    slur_spans: list[SlurSpan],
    open_hairpins: dict[
        tuple[str, int, str, int], tuple[str, str, str | None, str, int, Fraction, str | None]
    ],
    open_pedals: dict[tuple[str, int], tuple[str, int, Fraction, str | None]],
) -> None:
    for idx in range(len(timeline) - 1, -1, -1):
        if timeline[idx][1] == old_id:
            timeline[idx] = (timeline[idx][0], new_id)
            break
    for k, v in list(open_slurs.items()):
        if v[5] == old_id:
            open_slurs[k] = (v[0], v[1], v[2], v[3], v[4], new_id)
    for idx in range(len(slur_spans) - 1, -1, -1):
        sp = slur_spans[idx]
        if sp.end_event_id == old_id or sp.start_event_id == old_id:
            slur_spans[idx] = sp.model_copy(
                update={
                    "start_event_id": new_id if sp.start_event_id == old_id else sp.start_event_id,
                    "end_event_id": new_id if sp.end_event_id == old_id else sp.end_event_id,
                }
            )
    for k, v in list(open_hairpins.items()):
        if v[6] == old_id:
            open_hairpins[k] = (*v[:6], new_id)
    for k, v in list(open_pedals.items()):
        if v[3] == old_id:
            open_pedals[k] = (v[0], v[1], v[2], new_id)


def _parse_note_atom_v1_1(
    note_el: ET.Element,
    *,
    trans_spec: TranspositionSpec,
    ottava_shift: int,
    event_id: str,
    atom_idx: int,
    base_witness: EditionWitnessLocator,
    home_staff: int,
    note_staff_raw: int,
) -> NoteAtom:
    p_el = note_el.find("pitch")
    if p_el is None:
        raise ValueError("Expected <pitch> on non-rest <note>.")
    step = (p_el.findtext("step") or "C").strip()
    alter_txt = p_el.findtext("alter")
    alter = int(round(float(alter_txt))) if alter_txt is not None else 0
    octave = int(p_el.findtext("octave") or "4")

    written_p = PitchSpec(step=step, alter=alter, octave=octave)  # type: ignore[arg-type]
    staff_notated_p = written_p.transpose(
        diatonic_steps=-7 * ottava_shift,
        chromatic_semitones=-12 * ottava_shift,
    )
    sounding_p = written_p.transpose(
        diatonic_steps=trans_spec.diatonic_steps,
        chromatic_semitones=trans_spec.chromatic_semitones,
    )

    acc_el = note_el.find("accidental")
    acc_spec: AccidentalDisplaySpec | None = None
    if acc_el is not None and (acc_el.text or "").strip():
        alter_name = acc_el.text.strip()
        if acc_el.attrib.get("cautionary") == "yes" or acc_el.attrib.get("parentheses") == "yes":
            role = "cautionary"
        elif acc_el.attrib.get("editorial") == "yes" or acc_el.attrib.get("bracket") == "yes":
            role = "editorial"
        else:
            role = "explicit"
        if acc_el.attrib.get("parentheses") == "yes":
            b_style = "parentheses"
        elif acc_el.attrib.get("bracket") == "yes":
            b_style = "brackets"
        else:
            b_style = "none"
        acc_spec = AccidentalDisplaySpec(
            alter_name=alter_name,
            role=role,  # type: ignore[arg-type]
            bracket_style=b_style,  # type: ignore[arg-type]
        )

    tie_types = {t.attrib.get("type") for t in note_el.findall("./tie")}
    if not tie_types:
        tie_types = {t.attrib.get("type") for t in note_el.findall("./notations/tied")}
    if "start" in tie_types and "stop" in tie_types:
        tie_val = "continue"
    elif "start" in tie_types:
        tie_val = "start"
    elif "stop" in tie_types:
        tie_val = "stop"
    else:
        tie_val = "none"

    fing = (note_el.findtext("./notations/technical/fingering") or "").strip() or None
    str_txt = (note_el.findtext("./notations/technical/string") or "").strip()
    str_num = int(str_txt) if str_txt.isdigit() else None

    bowing = "none"
    if note_el.find("./notations/technical/up-bow") is not None:
        bowing = "up"
    elif note_el.find("./notations/technical/down-bow") is not None:
        bowing = "down"

    staff_override = note_staff_raw if note_staff_raw != home_staff else None
    note_id = make_stable_note_id(event_id, atom_idx, written_p)
    n_loc = base_witness.model_copy(update={"note_index_in_chord": atom_idx})

    return NoteAtom(
        note_id=note_id,
        staff_notated_pitch=staff_notated_p,
        ottava_shift_octaves=ottava_shift,
        written_pitch=written_p,
        sounding_pitch=sounding_p,
        accidental_display=acc_spec,
        tie=tie_val,  # type: ignore[arg-type]
        fingering=fing,
        string_number=str_num,
        bowing=bowing,  # type: ignore[arg-type]
        staff_override=staff_override,
        note_locator=n_loc,
    )
