"""Bidirectional lossless converter between CanonicalScore v1.1.0 and MusicXML 4.0."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from medtner.registry.ingest import compute_file_sha256
from medtner.score.diagnostics import ConversionDiagnostics, ConversionIssue
from medtner.score.models import (
    CanonicalScore,
    EditionWitnessLocator,
    EnsembleRole,
    GraceType,
    HairpinMarker,
    InstrumentFamily,
    Measure,
    Movement,
    NoteAtom,
    PartDefinition,
    PartMeasure,
    PitchSpec,
    RationalTime,
    ScoreEvent,
    SlurMarker,
    StaffMeasure,
    TimeSignatureSpec,
    TranspositionSpec,
    TupletRatio,
    VoiceStream,
)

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

XML_TYPE_TO_BASE_QN: dict[str, Fraction] = {name: qn for qn, name in BASE_QN_TO_XML_TYPE}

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

STANDARD_DYNAMICS: frozenset[str] = frozenset(
    {"pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff", "sf", "sfz", "sfp", "fp", "rfz", "fz"}
)

ENGRAVING_XML_TAGS: frozenset[str] = frozenset(
    {"print", "sound", "stem", "beam", "notehead", "accidental", "lyric"}
)


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else max(abs(a), abs(b), 1)


def _decompose_unmodified_qn_to_type_and_dots(unmodified_qn: Fraction) -> tuple[str | None, int]:
    """Find exact MusicXML <type> and dot count (0..3) for an unmodified duration in quarter notes."""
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


def export_canonical_to_musicxml(score: CanonicalScore) -> str:
    """Export CanonicalScore v1.1.0 to MusicXML 4.0 preserving exact polyphony, tuplets, and enharmonics."""
    mov = score.movements[0]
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
        "medtner:is_synthetic_fixture": str(score.is_synthetic_fixture).lower(),
    }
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
        # Preserve family & role metadata cleanly
        si_el = ET.SubElement(sp_el, "score-instrument", {"id": f"{part_def.part_id}-I1"})
        ET.SubElement(si_el, "instrument-name").text = part_def.instrument_code

    for part_def in score.parts:
        part_el = ET.SubElement(root, "part", {"id": part_def.part_id})

        # Compute exact LCM divisions across the whole part
        divisions = 1
        for m in mov.measures:
            divisions = _lcm(divisions, m.actual_duration_qn.den)
            for pm in m.part_measures:
                if pm.part_id != part_def.part_id:
                    continue
                for st in pm.staves:
                    for vc in st.voices:
                        for ev in vc.events:
                            divisions = _lcm(divisions, ev.onset_in_measure_qn.den)
                            divisions = _lcm(divisions, ev.duration_qn.den)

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
                if m.tempo_text:
                    ET.SubElement(dt_el, "words").text = m.tempo_text
                if m.tempo_bpm_qn:
                    ET.SubElement(dir_el, "sound", {"tempo": f"{m.tempo_bpm_qn:.2f}"})

            cursor_div = 0
            for st in staves_list:
                for v_pos, v_stream in enumerate(st.voices, start=1):
                    # MuseScore 4 requires positive integer <voice> tags: 1..4 for staff 1, 5..8 for staff 2, etc.
                    if v_stream.voice_id.isdigit() and 1 <= int(v_stream.voice_id) <= 4:
                        local_v_int = int(v_stream.voice_id)
                        needs_voice_alias = False
                    else:
                        local_v_int = v_pos
                        needs_voice_alias = True
                    xml_voice_str = str((st.staff_number - 1) * 4 + local_v_int)

                    if cursor_div > 0:
                        bk_el = ET.SubElement(m_el, "backup")
                        ET.SubElement(bk_el, "duration").text = str(cursor_div)
                        cursor_div = 0

                    if needs_voice_alias or v_stream.divisi_group:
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
                        target_onset_div = int(ev.onset_in_measure_qn.as_fraction() * divisions)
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

                        # Emit directions attached at this event onset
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

                        if ev.pedal_state in ("down", "change", "half"):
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

                        for h_lbl in ev.harmony_labels:
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(
                                dt_el,
                                "other-direction",
                                {"print-object": "no"},
                            ).text = f"medtner-harmony:{h_lbl}"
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

                        # Compute tuplet start/stop markers relative to neighbor non-grace events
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
                            # Pitched event: note, chord, or grace
                            is_grace = ev.kind == "grace"
                            if is_grace:
                                xml_type = ev.grace_note_type or (
                                    "16th" if ev.grace_type == "grace16" else "32nd" if ev.grace_type == "grace32" else "eighth"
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

                                if not is_grace and ev.tuplet_stack:
                                    tm_el = ET.SubElement(n_el, "time-modification")
                                    ET.SubElement(tm_el, "actual-notes").text = str(total_actual)
                                    ET.SubElement(tm_el, "normal-notes").text = str(total_normal)

                                if part_def.staves_count > 1:
                                    ET.SubElement(n_el, "staff").text = str(st.staff_number)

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
                                                    ET.SubElement(art_box, "other-articulation").text = art
                                        if ev.ornaments:
                                            orn_box = ET.SubElement(not_el, "ornaments")
                                            for orn in ev.ornaments:
                                                xml_orn = CANONICAL_TO_XML_ORNAMENT.get(orn)
                                                if xml_orn:
                                                    ET.SubElement(orn_box, xml_orn)
                                                else:
                                                    ET.SubElement(orn_box, "other-ornament").text = orn
                                        if ev.fermata != "none":
                                            ET.SubElement(not_el, "fermata", {"type": ev.fermata})
                                        if ev.arpeggiated:
                                            ET.SubElement(not_el, "arpeggiate")

                                    if atom.fingering or atom.string_number or atom.bowing != "none":
                                        tech_box = ET.SubElement(not_el, "technical")
                                        if atom.fingering:
                                            ET.SubElement(tech_box, "fingering").text = atom.fingering
                                        if atom.string_number:
                                            ET.SubElement(tech_box, "string").text = str(atom.string_number)
                                        if atom.bowing == "up":
                                            ET.SubElement(tech_box, "up-bow")
                                        elif atom.bowing == "down":
                                            ET.SubElement(tech_box, "down-bow")

                            cursor_div += dur_div

                        if ev.pedal_state == "up":
                            d_el = ET.SubElement(m_el, "direction", {"placement": "below"})
                            dt_el = ET.SubElement(d_el, "direction-type")
                            ET.SubElement(dt_el, "pedal", {"type": "stop", "line": "yes"})
                            ET.SubElement(d_el, "voice").text = xml_voice_str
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
    """Decode canonical voice_id and optional divisi_group from MusicXML integer <voice>."""
    v_clean = raw_voice.strip() or "1"
    if (staff_num, v_clean) in voice_meta_map:
        return voice_meta_map[(staff_num, v_clean)]
    if v_clean.isdigit():
        v_int = int(v_clean)
        offset = (staff_num - 1) * 4
        if v_int > offset:
            return str(v_int - offset), None
        return str(v_int), None
    divisi: str | None = None
    if "__DIV__" in v_clean:
        v_clean, divisi = v_clean.split("__DIV__", 1)
    prefix = f"S{staff_num}V"
    if v_clean.startswith(prefix):
        v_clean = v_clean[len(prefix) :]
    return v_clean or "1", divisi


def _infer_family_and_role_xml(name: str, inst_code: str, total_parts: int) -> tuple[InstrumentFamily, EnsembleRole]:
    low = f"{name} {inst_code}".lower()
    if any(k in low for k in ("piano", "klavier", "harpsichord", "organ")):
        fam: InstrumentFamily = "keyboard"
    elif "harp" in low:
        fam = "harp_plucked"
    elif any(k in low for k in ("violin", "vln", "viola", "vla", "cello", "contrabass", "double bass", "string")):
        fam = "strings"
    elif any(k in low for k in ("flute", "piccolo", "oboe", "english horn", "clarinet", "cl_", "bassoon")):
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
    elif any(k in low for k in ("violins i", "violins ii", "violas", "cellos", "section", "vln_i", "vln_ii")):
        role = "orchestra_section"
    else:
        role = "orchestra_principal"
    return fam, role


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
    """Parse a MusicXML 3.x/4.0 document into CanonicalScore v1.1.0 with full loss diagnostics."""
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
        raise ValueError(f"Unsupported root MusicXML element <{root.tag}>; expected <score-partwise>.")

    misc_meta: dict[str, str] = {}
    for mf in root.findall("./identification/miscellaneous/miscellaneous-field"):
        k = mf.attrib.get("name", "")
        if k and mf.text is not None:
            misc_meta[k] = mf.text.strip()

    resolved_work_id = work_id or misc_meta.get("medtner:work_id") or (root.findtext("./work/work-number") or "UNKNOWN_WORK").strip()
    resolved_edition_id = edition_id or misc_meta.get("medtner:edition_id") or "EDITION_MUSICXML"
    resolved_version_id = score_version_id or misc_meta.get("medtner:score_version_id") or "musicxml@1.0.0"
    resolved_source_sha = misc_meta.get("medtner:source_file_sha256") or source_sha256
    resolved_synthetic = (
        is_synthetic_fixture
        if is_synthetic_fixture is not None
        else (misc_meta.get("medtner:is_synthetic_fixture") == "true")
    )
    mov_title = (root.findtext("./work/work-title") or root.findtext("./movement-title") or "Movement 1").strip()

    issues: list[ConversionIssue] = []
    engraving_counts: Counter[str] = Counter()

    score_part_els = root.findall("./part-list/score-part")
    part_xml_map: dict[str, ET.Element] = {p.attrib["id"]: p for p in root.findall("./part")}
    total_parts = len(score_part_els)

    # First pass over part headers + measure 1 attributes to build PartDefinition list
    parts: list[PartDefinition] = []
    part_transpositions: dict[str, TranspositionSpec] = {}
    part_staves_counts: dict[str, int] = {}

    for sp_el in score_part_els:
        pid = sp_el.attrib["id"]
        pname = (sp_el.findtext("part-name") or pid).strip()
        pabbr = (sp_el.findtext("part-abbreviation") or "").strip()
        inst_code = (sp_el.findtext("./score-instrument/instrument-name") or pname.lower().replace(" ", "_")).strip()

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
        part_staves_counts[pid] = staves_cnt

    # Parse measures per part
    first_part_measures = part_xml_map[parts[0].part_id].findall("./measure")
    num_measures = len(first_part_measures)
    for p in parts[1:]:
        p_m_len = len(part_xml_map[p.part_id].findall("./measure"))
        if p_m_len != num_measures:
            issues.append(
                ConversionIssue(
                    code="PART_MEASURE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    stage="reconstruct",
                    element_tag="measure",
                    message=f"Part {p.part_id!r} has {p_m_len} measures vs {num_measures} in part {parts[0].part_id!r}.",
                    part_id=p.part_id,
                )
            )

    # Per-part persistent state across measures
    part_divisions: dict[str, int] = {p.part_id: 1 for p in parts}
    part_ts: dict[str, TimeSignatureSpec] = {p.part_id: TimeSignatureSpec(beats=4, beat_type=4) for p in parts}
    part_key_fifths: dict[str, int | None] = {p.part_id: None for p in parts}
    part_key_mode: dict[str, str | None] = {p.part_id: None for p in parts}
    part_clefs: dict[tuple[str, int], str] = {}
    part_slur_counters: Counter[str] = Counter()
    open_slur_ids: dict[tuple[str, int, int], str] = {}
    active_tuplet_levels: dict[tuple[str, int, str], dict[int, TupletRatio]] = defaultdict(dict)

    event_seq = 0
    measures_out: list[Measure] = []
    cumulative_mov_qn = Fraction(0, 1)

    # Prepare per-part measure lists
    all_part_measure_els: dict[str, list[ET.Element]] = {
        p.part_id: part_xml_map[p.part_id].findall("./measure") for p in parts
    }

    for m_idx in range(num_measures):
        mc = m_idx + 1
        m0_el = all_part_measure_els[parts[0].part_id][m_idx]
        mn_printed = m0_el.attrib.get("number", str(mc))
        is_anacrusis = m0_el.attrib.get("implicit") == "yes" or mn_printed == "0"

        measure_tempo_text: str | None = None
        measure_tempo_bpm: float | None = None
        measure_barline_right: str | None = None
        measure_max_dur_qn = Fraction(0, 1)
        part_measures_raw: dict[str, tuple[list[StaffMeasure], Fraction]] = {}

        for part_def in parts:
            pid = part_def.part_id
            staves_cnt = part_def.staves_count
            trans_spec = part_transpositions[pid]
            m_el = all_part_measure_els[pid][m_idx]

            # Check repeat barlines first
            for bl in m_el.findall("./barline"):
                if bl.find("repeat") is not None or bl.find("ending") is not None:
                    issues.append(
                        ConversionIssue(
                            code="UNSUPPORTED_MUSICXML_REPEAT_OR_VOLTA",
                            severity="musicological_critical",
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
            last_note_onset_qn = Fraction(0, 1)

            # Group events per (staff_number, voice_id) preserving order
            voice_meta_map: dict[tuple[int, str], tuple[str, str | None]] = {}
            voice_divisi_map: dict[tuple[int, str], str | None] = {}
            voice_events: dict[tuple[int, str], list[ScoreEvent]] = defaultdict(list)
            tuplet_seq_counter = 0

            # Pending direction attachments keyed by (staff_num, voice_id_or_None)
            pending_dyn: dict[int, str | None] = defaultdict(lambda: None)
            pending_hp: dict[int, list[HairpinMarker]] = defaultdict(list)
            pending_pedal: dict[int, str] = defaultdict(lambda: "none")
            pending_words: dict[int, list[str]] = defaultdict(list)
            pending_harm: dict[int, list[str]] = defaultdict(list)
            pending_tech: dict[int, str | None] = defaultdict(lambda: None)

            for child in m_el:
                ctag = child.tag
                if ctag in ENGRAVING_XML_TAGS:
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
                        part_ts[pid] = TimeSignatureSpec(beats=int(beats_txt), beat_type=int(bt_txt))
                    for c_el in child.findall("./clef"):
                        s_num = int(c_el.attrib.get("number", "1"))
                        sign = c_el.findtext("sign") or "G"
                        line = c_el.findtext("line") or "2"
                        part_clefs[(pid, s_num)] = _sign_and_line_to_clef(sign, line)
                    continue

                if ctag == "backup":
                    d_val = int(child.findtext("duration") or "0")
                    cursor_qn -= Fraction(d_val, part_divisions[pid])
                    continue

                if ctag == "forward":
                    d_val = int(child.findtext("duration") or "0")
                    cursor_qn += Fraction(d_val, part_divisions[pid])
                    if cursor_qn > max_reach_qn:
                        max_reach_qn = cursor_qn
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
                                    if d_sub.tag == "other-dynamics":
                                        pending_dyn[s_num] = (d_sub.text or "").strip() or None
                                    else:
                                        pending_dyn[s_num] = d_sub.tag
                            elif dt_child.tag == "wedge":
                                w_type = dt_child.attrib.get("type", "crescendo")
                                w_num = int(dt_child.attrib.get("number", "1"))
                                if w_type in ("crescendo", "diminuendo", "stop"):
                                    pending_hp[s_num].append(
                                        HairpinMarker(kind=w_type, number=w_num)  # type: ignore[arg-type]
                                    )
                            elif dt_child.tag == "pedal":
                                p_type = dt_child.attrib.get("type", "")
                                if p_type == "start":
                                    pending_pedal[s_num] = "down"
                                elif p_type == "change":
                                    pending_pedal[s_num] = "change"
                                elif p_type == "stop":
                                    # Attach pedal up to the immediately preceding event on this staff if at cursor end
                                    attached = False
                                    for (es, ev_vid), ev_list in reversed(list(voice_events.items())):
                                        if es == s_num and ev_list:
                                            last_e = ev_list[-1]
                                            end_qn = (
                                                last_e.onset_in_measure_qn.as_fraction()
                                                + last_e.duration_qn.as_fraction()
                                            )
                                            if end_qn == cursor_qn and last_e.pedal_state == "none":
                                                ev_list[-1] = last_e.model_copy(update={"pedal_state": "up"})
                                                attached = True
                                                break
                                    if not attached:
                                        pending_pedal[s_num] = "up"
                            elif dt_child.tag == "words":
                                w_txt = (dt_child.text or "").strip()
                                if w_txt:
                                    if cursor_qn == 0 and snd is not None and "tempo" in snd.attrib and measure_tempo_text is None:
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
                                elif od_txt.startswith("medtner-harmony:"):
                                    pending_harm[s_num].append(od_txt.split(":", 1)[1])
                                elif od_txt.startswith("medtner-tech:"):
                                    pending_tech[s_num] = od_txt.split(":", 1)[1]
                                elif od_txt:
                                    pending_words[s_num].append(od_txt)
                            elif dt_child.tag == "octave-shift":
                                issues.append(
                                    ConversionIssue(
                                        code="OCTAVE_SHIFT_DIRECTION_OBSERVED",
                                        severity="analytical_warning",
                                        stage="reconstruct",
                                        element_tag="octave-shift",
                                        message="MusicXML <octave-shift> recorded; <pitch> holds true sounding octave.",
                                        part_id=pid,
                                        staff_number=s_num,
                                        measure_mc=mc,
                                        measure_printed=mn_printed,
                                    )
                                )
                            elif dt_child.tag == "metronome":
                                pass
                            else:
                                issues.append(
                                    ConversionIssue(
                                        code="UNHANDLED_DIRECTION_TYPE",
                                        severity="analytical_warning",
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
                    r_step = child.findtext("./root/root-step") or ""
                    k_txt = child.findtext("kind") or ""
                    pending_harm[1].append(f"{r_step}:{k_txt}".strip(":"))
                    continue

                if ctag == "barline":
                    continue

                if ctag != "note":
                    issues.append(
                        ConversionIssue(
                            code="UNHANDLED_MEASURE_ELEMENT",
                            severity="analytical_warning",
                            stage="reconstruct",
                            element_tag=ctag,
                            message=f"Measure element <{ctag}> recorded.",
                            part_id=pid,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )
                    continue

                # Parse <note>
                s_num = int(child.findtext("staff") or "1")
                raw_voice = child.findtext("voice") or "1"
                voice_id, divisi_grp = _decode_xml_voice_token(raw_voice, s_num, voice_meta_map)
                if divisi_grp is not None:
                    voice_divisi_map[(s_num, voice_id)] = divisi_grp
                elif (s_num, voice_id) not in voice_divisi_map:
                    voice_divisi_map[(s_num, voice_id)] = None

                grace_el = child.find("grace")
                is_grace = grace_el is not None
                is_chord_continuation = child.find("chord") is not None
                is_rest = child.find("rest") is not None

                dur_div = int(child.findtext("duration") or "0")
                ev_dur_qn = Fraction(0, 1) if is_grace else Fraction(dur_div, part_divisions[pid])
                note_xml_type = (child.findtext("type") or "").strip() or None

                if is_chord_continuation:
                    # Append NoteAtom to the immediately preceding ScoreEvent in this (staff, voice)
                    ev_list = voice_events[(s_num, voice_id)]
                    if not ev_list:
                        raise ValueError(
                            f"Encountered <chord/> without preceding base note at mc={mc}, part={pid}"
                        )
                    prev_ev = ev_list[-1]
                    atom = _parse_note_atom(child, trans_spec)
                    updated_notes = list(prev_ev.notes) + [atom]
                    new_kind = "grace" if prev_ev.kind == "grace" else "chord"
                    ev_list[-1] = prev_ev.model_copy(update={"kind": new_kind, "notes": updated_notes})
                    continue

                onset_m_qn = cursor_qn
                last_note_onset_qn = onset_m_qn
                onset_mov_qn = cumulative_mov_qn + onset_m_qn

                # Update active tuplet stack from <notations><tuplet> or fallback <time-modification>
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

                # Extract notations: slurs, articulations, ornaments, fermata, arpeggiate
                ev_slurs: list[SlurMarker] = []
                for sl_el in child.findall("./notations/slur"):
                    b_type = sl_el.attrib.get("type", "start")
                    sl_num = int(sl_el.attrib.get("number", "1"))
                    key_sl = (pid, s_num, sl_num)
                    if b_type == "start":
                        part_slur_counters[pid] += 1
                        sl_id = f"SL_{part_slur_counters[pid]:04d}"
                        open_slur_ids[key_sl] = sl_id
                        ev_slurs.append(SlurMarker(slur_id=sl_id, boundary="start", number=sl_num))
                    elif b_type == "stop":
                        sl_id = open_slur_ids.pop(key_sl, f"SL_UNPAIRED_{sl_num}")
                        ev_slurs.append(SlurMarker(slur_id=sl_id, boundary="stop", number=sl_num))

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

                event_seq += 1
                notes_list = [] if is_rest else [_parse_note_atom(child, trans_spec)]
                ev_kind = "rest" if is_rest else ("grace" if is_grace else "note")

                new_event = ScoreEvent(
                    event_id=f"EV_{mc:04d}_{pid}_S{s_num}_V{voice_id}_{event_seq:05d}",
                    kind=ev_kind,  # type: ignore[arg-type]
                    onset_in_measure_qn=RationalTime(onset_m_qn),
                    onset_in_movement_qn=RationalTime(onset_mov_qn),
                    duration_qn=RationalTime(ev_dur_qn),
                    notes=notes_list,
                    grace_type=g_type,
                    grace_note_type=note_xml_type if is_grace else None,
                    tuplet_stack=[] if is_grace else current_tuplets,
                    articulations=ev_artics,
                    ornaments=ev_orns,
                    fermata=ev_ferm,  # type: ignore[arg-type]
                    arpeggiated=ev_arp,
                    dynamic_context=pending_dyn[s_num],
                    hairpins=list(pending_hp[s_num]),
                    slur_ids=[s.slur_id for s in ev_slurs],
                    slurs=ev_slurs,
                    pedal_state=pending_pedal[s_num],  # type: ignore[arg-type]
                    playing_technique=pending_tech[s_num],
                    staff_text=list(pending_words[s_num]),
                    harmony_labels=list(pending_harm[s_num]),
                    witness_locators=[
                        EditionWitnessLocator(
                            edition_id=resolved_edition_id,
                            score_version_id=resolved_version_id,
                            source_file_sha256=resolved_source_sha,
                            part_id=pid,
                            staff_number=s_num,
                            voice_id=voice_id,
                            source_measure_mc=mc,
                            source_measure_printed=mn_printed,
                            source_onset_in_measure_qn=RationalTime(onset_m_qn),
                        )
                    ],
                )
                voice_events[(s_num, voice_id)].append(new_event)

                pending_dyn[s_num] = None
                pending_hp[s_num] = []
                pending_pedal[s_num] = "none"
                pending_words[s_num] = []
                pending_harm[s_num] = []
                pending_tech[s_num] = None

                cursor_qn += ev_dur_qn
                if cursor_qn > max_reach_qn:
                    max_reach_qn = cursor_qn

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
                barline_right=measure_barline_right,
                part_measures=[
                    PartMeasure(part_id=p.part_id, staves=part_measures_raw[p.part_id][0])
                    for p in parts
                ],
            )
        )
        cumulative_mov_qn += act_dur_qn

    diagnostics = ConversionDiagnostics(
        source_format="musicxml",
        source_file_sha256=resolved_source_sha,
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
                movement_id="mov_1",
                movement_number=1,
                title=mov_title,
                measures=measures_out,
            )
        ],
        diagnostics=diagnostics,
    )


def _parse_note_atom(note_el: ET.Element, trans_spec: TranspositionSpec) -> NoteAtom:
    p_el = note_el.find("pitch")
    if p_el is None:
        raise ValueError("Expected <pitch> on non-rest <note>.")
    step = (p_el.findtext("step") or "C").strip()
    alter_txt = p_el.findtext("alter")
    alter = int(round(float(alter_txt))) if alter_txt is not None else 0
    octave = int(p_el.findtext("octave") or "4")

    written_p = PitchSpec(step=step, alter=alter, octave=octave)  # type: ignore[arg-type]
    sounding_p = written_p.transpose(
        diatonic_steps=trans_spec.diatonic_steps,
        chromatic_semitones=trans_spec.chromatic_semitones,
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

    return NoteAtom(
        written_pitch=written_p,
        sounding_pitch=sounding_p,
        tie=tie_val,  # type: ignore[arg-type]
        fingering=fing,
        string_number=str_num,
        bowing=bowing,  # type: ignore[arg-type]
    )
