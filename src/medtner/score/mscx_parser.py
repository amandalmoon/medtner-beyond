"""MuseScore 3 (.mscx) parser combining ms3 timing/measure verification with full XML extraction."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

import ms3

from medtner.registry.ingest import compute_file_sha256
from medtner.score.diagnostics import ConversionDiagnostics, ConversionIssue
from medtner.score.models import (
    STEP_TO_SEMITONE,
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

FIFTHS_STEPS: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")

DURATION_TYPE_WHOLE_FRACTIONS: dict[str, Fraction] = {
    "long": Fraction(4, 1),
    "breve": Fraction(2, 1),
    "whole": Fraction(1, 1),
    "half": Fraction(1, 2),
    "quarter": Fraction(1, 4),
    "eighth": Fraction(1, 8),
    "16th": Fraction(1, 16),
    "32nd": Fraction(1, 32),
    "64th": Fraction(1, 64),
    "128th": Fraction(1, 128),
    "256th": Fraction(1, 256),
}

MSCX_ARTICULATION_MAP: dict[str, str] = {
    "articaccentabove": "accent",
    "articaccentbelow": "accent",
    "articmarcatoabove": "strong_accent",
    "articmarcatobelow": "strong_accent",
    "articstaccatoabove": "staccato",
    "articstaccatobelow": "staccato",
    "articstaccatissimoabove": "staccatissimo",
    "articstaccatissimobelow": "staccatissimo",
    "artictenutoabove": "tenuto",
    "artictenutobelow": "tenuto",
    "articportatoabove": "detached_legato",
    "articportatobelow": "detached_legato",
    "articspiccatoabove": "spiccato",
    "articspiccatobelow": "spiccato",
}

MSCX_ORNAMENT_SUBTYPES: dict[str, str] = {
    "ornamenttrill": "trill",
    "trill": "trill",
    "ornamentmordent": "inverted_mordent",
    "ornamentshorttrill": "mordent",
    "mordent": "mordent",
    "ornamentturn": "turn",
    "ornamentturninverted": "inverted_turn",
}

GRACE_CHORD_TAGS: dict[str, GraceType] = {
    "acciaccatura": "acciaccatura",
    "appoggiatura": "appoggiatura",
    "grace4": "grace",
    "grace8": "grace",
    "grace16": "grace16",
    "grace32": "grace32",
    "grace8after": "grace",
    "grace16after": "grace16",
    "grace32after": "grace32",
}

ENGRAVING_ONLY_TAGS: frozenset[str] = frozenset(
    {
        "Beam",
        "BeamMode",
        "LayoutBreak",
        "StemDirection",
        "Segment",
        "Symbol",
        "Accidental",
        "offset",
        "off2",
        "pos",
        "visible",
        "vspacerUp",
        "vspacerDown",
        "vspacerFixed",
        "irregular",
        "len",
        "startRepeat",
        "endRepeat",
        "MeasureNumber",
        "SystemText",
    }
)

HANDLED_VOICE_TAGS: frozenset[str] = frozenset(
    {
        "Chord",
        "Rest",
        "Tuplet",
        "endTuplet",
        "location",
        "Clef",
        "KeySig",
        "TimeSig",
        "Dynamic",
        "Tempo",
        "Fermata",
        "Spanner",
        "StaffText",
        "Harmony",
        "BarLine",
    }
)

HANDLED_CHORD_TAGS: frozenset[str] = frozenset(
    {
        "durationType",
        "dots",
        "Note",
        "Articulation",
        "Arpeggio",
        "Spanner",
        "Fermata",
        "Tuplet",
        *GRACE_CHORD_TAGS.keys(),
    }
)

HANDLED_NOTE_TAGS: frozenset[str] = frozenset(
    {
        "pitch",
        "tpc",
        "tpc2",
        "Spanner",
        "Fingering",
        "Tie",
    }
)


def pitch_from_midi_and_tpc(midi_pitch: int, tpc: int) -> PitchSpec:
    """Convert MuseScore MIDI pitch + Tonal Pitch Class (tpc) to exact enharmonic PitchSpec."""
    if tpc < -1 or tpc > 33:
        raise ValueError(f"Out-of-range MuseScore TPC: {tpc}")
    step = FIFTHS_STEPS[(tpc + 1) % 7]
    alter = ((tpc + 1) // 7) - 2
    natural_pc = STEP_TO_SEMITONE[step]
    octave_plus_one, rem = divmod(midi_pitch - alter - natural_pc, 12)
    if rem != 0:
        raise ValueError(
            f"Inconsistent MuseScore (midi={midi_pitch}, tpc={tpc}) -> step={step}, alter={alter}"
        )
    return PitchSpec(step=step, alter=alter, octave=octave_plus_one - 1)


def _infer_family_and_role(inst_id: str, part_name: str, total_parts: int) -> tuple[InstrumentFamily, EnsembleRole]:
    low = f"{inst_id} {part_name}".lower()
    if "piano" in low or "klavier" in low or "harpsichord" in low or "organ" in low:
        family: InstrumentFamily = "keyboard"
    elif "harp" in low:
        family = "harp_plucked"
    elif any(k in low for k in ("violin", "viola", "cello", "violoncello", "contrabass", "double bass", "strings")):
        family = "strings"
    elif any(k in low for k in ("flute", "piccolo", "oboe", "english horn", "clarinet", "bassoon", "woodwind")):
        family = "woodwinds"
    elif any(k in low for k in ("horn", "trumpet", "trombone", "tuba", "brass")):
        family = "brass"
    elif any(k in low for k in ("timpani", "percussion", "cymbal", "drum", "triangle")):
        family = "percussion"
    elif any(k in low for k in ("voice", "soprano", "alto", "tenor", "baritone", "bass")):
        family = "voice"
    else:
        family = "keyboard"

    role: EnsembleRole = "soloist" if total_parts == 1 or "solo" in low else "orchestra_principal"
    return family, role


def _dots_multiplier(dots: int) -> Fraction:
    if dots <= 0:
        return Fraction(1, 1)
    return Fraction((1 << (dots + 1)) - 1, 1 << dots)


def _extract_harmony_text(harmony_el: ET.Element) -> str:
    name = (harmony_el.findtext("name") or "").strip()
    root_tpc = harmony_el.findtext("root")
    if root_tpc is not None and root_tpc.lstrip("-").isdigit():
        tpc_val = int(root_tpc)
        if -1 <= tpc_val <= 33:
            step = FIFTHS_STEPS[(tpc_val + 1) % 7]
            alter = ((tpc_val + 1) // 7) - 2
            acc = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}[alter]
            return f"{step}{acc}:{name}" if name else f"{step}{acc}"
    return name or "harmony"


def parse_mscx_to_canonical(
    *,
    mscx_path: Path,
    work_id: str,
    edition_id: str,
    score_version_id: str,
    source_relpath: str | None = None,
    movement_id: str = "mov_1",
    movement_number: int = 1,
    movement_title: str | None = None,
    is_synthetic_fixture: bool = False,
    strict: bool = True,
) -> CanonicalScore:
    """Parse a MuseScore 3 .mscx file into CanonicalScore v1.1.0, cross-verified against ms3."""
    if not mscx_path.is_file():
        raise FileNotFoundError(f"MSCX file not found: {mscx_path}")

    source_sha256, _ = compute_file_sha256(mscx_path)
    issues: list[ConversionIssue] = []
    engraving_counts: Counter[str] = Counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ms3_score = ms3.Score(str(mscx_path))
        df_measures = ms3_score.mscx.measures()
        df_nr = ms3_score.mscx.notes_and_rests()

    if df_measures is None or df_measures.empty:
        raise ValueError(f"ms3 extracted zero measures from {mscx_path}")

    # Check repeat / jump columns in ms3 measures table
    for _, m_row in df_measures.iterrows():
        mc_val = int(m_row["mc"])
        mn_val = str(m_row["mn"])
        rep_val = m_row.get("repeats")
        if rep_val is not None and str(rep_val) not in ("nan", "<NA>", "None", "firstMeasure", "lastMeasure"):
            issues.append(
                ConversionIssue(
                    code="REPEAT_STRUCTURE_NOT_UNFOLDED",
                    severity="musicological_critical",
                    stage="parse",
                    element_tag="Repeat",
                    message=(
                        f"Measure mc={mc_val} (mn={mn_val}) contains repeat directive {rep_val!r}; "
                        "linear measure sequence would lose repeat/volta form without explicit unfolding."
                    ),
                    measure_mc=mc_val,
                    measure_printed=mn_val,
                )
            )

    xml_root = ET.parse(mscx_path).getroot()
    score_el = xml_root if xml_root.tag == "Score" else xml_root.find("./Score")
    if score_el is None:
        raise ValueError(f"No <Score> root element found in {mscx_path}")

    # Extract title fallback from metaTag if movement_title omitted
    resolved_title = movement_title
    if not resolved_title:
        for meta in score_el.findall("./metaTag"):
            if meta.attrib.get("name") in ("movementTitle", "workTitle") and (meta.text or "").strip():
                resolved_title = meta.text.strip()
                break
    resolved_title = resolved_title or mscx_path.stem

    part_els = score_el.findall("./Part")
    parts: list[PartDefinition] = []
    global_staff_to_part_staff: dict[int, tuple[str, int, TranspositionSpec]] = {}
    staff_default_clefs: dict[int, str] = {}

    for p_idx, p_el in enumerate(part_els, start=1):
        inst_el = p_el.find("./Instrument")
        inst_id = (
            (inst_el.findtext("instrumentId") if inst_el is not None else None)
            or (inst_el.attrib.get("id") if inst_el is not None else None)
            or f"instrument_{p_idx}"
        )
        long_name = (
            (inst_el.findtext("longName") if inst_el is not None else None)
            or p_el.findtext("trackName")
            or f"Part {p_idx}"
        ).strip()
        short_name = ((inst_el.findtext("shortName") if inst_el is not None else None) or "").strip()

        trans_chrom = int((inst_el.findtext("transposeChromatic") if inst_el is not None else None) or "0")
        trans_diat = int((inst_el.findtext("transposeDiatonic") if inst_el is not None else None) or "0")
        trans_spec = TranspositionSpec(
            is_transposing=(trans_chrom != 0 or trans_diat != 0),
            chromatic_semitones=trans_chrom,
            diatonic_steps=trans_diat,
        )

        p_staff_els = p_el.findall("./Staff")
        staves_count = max(1, len(p_staff_els))
        part_id = f"part_{p_idx}" if len(part_els) > 1 else "piano" if "piano" in inst_id.lower() else "part_1"
        family, role = _infer_family_and_role(inst_id, long_name, len(part_els))

        parts.append(
            PartDefinition(
                part_id=part_id,
                display_name=long_name,
                abbreviation=short_name,
                instrument_family=family,
                instrument_code=inst_id.replace(".", "_").replace("-", "_"),
                ensemble_role=role,
                staves_count=staves_count,
                transposition=trans_spec,
            )
        )

        for local_s_idx, s_el in enumerate(p_staff_els, start=1):
            g_staff_id = int(s_el.attrib.get("id", str(local_s_idx)))
            global_staff_to_part_staff[g_staff_id] = (part_id, local_s_idx, trans_spec)
            def_clef = (s_el.findtext("defaultClef") or ("G" if local_s_idx == 1 else "F")).strip()
            staff_default_clefs[g_staff_id] = "bass" if def_clef.startswith("F") else "treble"

    # Index XML <Staff id="..."><Measure> lists
    xml_staff_measures: dict[int, list[ET.Element]] = {}
    for s_body in score_el.findall("./Staff"):
        g_id = int(s_body.attrib["id"])
        xml_staff_measures[g_id] = s_body.findall("./Measure")

    total_measures = len(df_measures)
    for g_id, m_list in xml_staff_measures.items():
        if len(m_list) != total_measures:
            issues.append(
                ConversionIssue(
                    code="MEASURE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    stage="parse",
                    element_tag="Measure",
                    message=f"Staff {g_id} has {len(m_list)} XML measures vs ms3 {total_measures}.",
                )
            )

    # Track open slur numbers across each part (and per staff/voice) so concurrent slurs never share a MusicXML number
    open_slur_slots: dict[tuple[int, str], list[tuple[int, str]]] = {}
    part_active_slur_numbers: dict[str, set[int]] = {p.part_id: set() for p in parts}
    active_ottava: dict[int, str | None] = {g: None for g in global_staff_to_part_staff}
    slur_counter = 0
    tuplet_counter = 0
    event_seq = 0

    measures_out: list[Measure] = []
    cumulative_mov_qn = Fraction(0, 1)
    ms3_note_check_counter = 0
    parsed_pitched_note_counter = 0

    for m_idx in range(total_measures):
        m_row = df_measures.iloc[m_idx]
        mc = int(m_row["mc"])
        mn_printed = str(m_row["mn"])
        dont_count = m_row.get("dont_count")
        is_anacrusis = (str(dont_count) == "1") or (mn_printed == "0")

        ts_str = str(m_row["timesig"])
        ts_num, ts_den = (int(x) for x in ts_str.split("/"))
        ts_spec = TimeSignatureSpec(beats=ts_num, beat_type=ts_den)

        act_dur_whole = Fraction(str(m_row["act_dur"]))
        act_dur_qn = act_dur_whole * 4

        keysig_val = m_row.get("keysig")
        key_fifths = int(keysig_val) if keysig_val is not None and str(keysig_val) not in ("nan", "<NA>") else None
        key_mode: str | None = None
        tempo_text: str | None = None
        tempo_bpm_qn: float | None = None
        barline_right: str | None = None

        part_staves_bucket: dict[str, list[StaffMeasure]] = {p.part_id: [] for p in parts}

        for g_staff_id in sorted(global_staff_to_part_staff.keys()):
            part_id, local_staff_num, trans_spec = global_staff_to_part_staff[g_staff_id]
            m_el = xml_staff_measures[g_staff_id][m_idx]

            for m_child in m_el:
                if m_child.tag == "voice":
                    continue
                if m_child.tag in ENGRAVING_ONLY_TAGS:
                    engraving_counts[m_child.tag] += 1
                else:
                    issues.append(
                        ConversionIssue(
                            code="UNHANDLED_MEASURE_TAG",
                            severity="analytical_warning",
                            stage="parse",
                            element_tag=m_child.tag,
                            message=f"Measure-level tag <{m_child.tag}> encountered outside <voice>.",
                            part_id=part_id,
                            staff_number=local_staff_num,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )

            current_clef = staff_default_clefs.get(g_staff_id, "treble")
            voices_out: list[VoiceStream] = []

            for v_idx, v_el in enumerate(m_el.findall("./voice"), start=1):
                voice_id = str(v_idx)
                cursor_whole = Fraction(0, 1)
                active_tuplets: list[TupletRatio] = []
                tuplet_id_map: dict[str, TupletRatio] = {}

                pending_dynamic: str | None = None
                pending_hairpins: list[HairpinMarker] = []
                pending_ornaments: list[str] = []
                pending_fermata: str = "none"
                pending_pedal: str = "none"
                pending_staff_text: list[str] = []
                pending_harmony: list[str] = []
                events_out: list[ScoreEvent] = []

                for item in v_el:
                    tag = item.tag
                    if tag in ENGRAVING_ONLY_TAGS:
                        engraving_counts[tag] += 1
                        continue

                    if tag not in HANDLED_VOICE_TAGS:
                        issues.append(
                            ConversionIssue(
                                code="UNHANDLED_VOICE_TAG",
                                severity="analytical_warning",
                                stage="parse",
                                element_tag=tag,
                                message=f"Voice child tag <{tag}> recorded as analytical warning.",
                                part_id=part_id,
                                staff_number=local_staff_num,
                                voice_id=voice_id,
                                measure_mc=mc,
                                measure_printed=mn_printed,
                                onset_in_measure_qn=str(cursor_whole * 4),
                            )
                        )
                        continue

                    if tag == "location":
                        frac_txt = item.findtext("fractions")
                        if frac_txt:
                            cursor_whole += Fraction(frac_txt.strip())
                        continue

                    if tag == "Clef":
                        c_type = (item.findtext("concertClefType") or item.findtext("transposingClefType") or "G").strip()
                        if c_type.startswith("F"):
                            current_clef = "bass"
                        elif c_type.startswith("C3"):
                            current_clef = "alto"
                        elif c_type.startswith("C4"):
                            current_clef = "tenor"
                        else:
                            current_clef = "treble"
                        staff_default_clefs[g_staff_id] = current_clef
                        continue

                    if tag == "KeySig":
                        acc = item.findtext("accidental")
                        if acc is not None:
                            key_fifths = int(acc)
                        mode_txt = (item.findtext("mode") or "").strip().lower()
                        if mode_txt in ("major", "minor"):
                            key_mode = mode_txt
                        continue

                    if tag == "TimeSig":
                        continue  # Already authoritatively extracted via ms3 df_measures

                    if tag == "Tempo":
                        raw_t = item.findtext("tempo")
                        if raw_t:
                            # MuseScore stores tempo in quarter-notes per second (bps)
                            tempo_bpm_qn = round(float(raw_t) * 60.0, 3)
                        t_elem = item.find("text")
                        if t_elem is not None:
                            plain_t = "".join(t_elem.itertext()).strip()
                            if plain_t:
                                tempo_text = plain_t
                        continue

                    if tag == "Dynamic":
                        sub = (item.findtext("subtype") or "").strip()
                        if sub:
                            pending_dynamic = sub
                        continue

                    if tag == "Fermata":
                        sub = (item.findtext("subtype") or "").lower()
                        pending_fermata = "inverted" if "below" in sub else "upright"
                        continue

                    if tag == "StaffText":
                        txt_el = item.find("text")
                        txt_val = "".join(txt_el.itertext()).strip() if txt_el is not None else ""
                        if txt_val:
                            pending_staff_text.append(txt_val)
                        continue

                    if tag == "Harmony":
                        pending_harmony.append(_extract_harmony_text(item))
                        continue

                    if tag == "BarLine":
                        sub = (item.findtext("subtype") or "").strip()
                        if sub:
                            barline_right = sub
                        continue

                    if tag == "Spanner":
                        sp_type = item.attrib.get("type", "")
                        has_next = item.find("next") is not None
                        has_prev = item.find("prev") is not None
                        if sp_type == "HairPin":
                            if has_prev:
                                if events_out and not pending_hairpins:
                                    # Attach stop to the upcoming event at this onset if any, else previous event
                                    pending_hairpins.append(HairpinMarker(kind="stop", number=1))
                                else:
                                    pending_hairpins.append(HairpinMarker(kind="stop", number=1))
                            if has_next:
                                hp_sub = (item.findtext("./HairPin/subtype") or "0").strip()
                                hp_kind = "diminuendo" if hp_sub == "1" else "crescendo"
                                pending_hairpins.append(HairpinMarker(kind=hp_kind, number=1))
                        elif sp_type == "Pedal":
                            if has_prev and has_next:
                                pending_pedal = "change"
                            elif has_next:
                                if pending_pedal == "up":
                                    pending_pedal = "change"
                                else:
                                    pending_pedal = "down"
                            elif has_prev:
                                pending_pedal = "up"
                        elif sp_type == "Trill":
                            if has_next:
                                tr_sub = (item.findtext("./Trill/subtype") or "trill").strip().lower()
                                pending_ornaments.append(MSCX_ORNAMENT_SUBTYPES.get(tr_sub, "trill"))
                        elif sp_type == "Ottava":
                            ot_sub = (item.findtext("./Ottava/subtype") or "8va").strip()
                            if has_next:
                                active_ottava[g_staff_id] = ot_sub
                                issues.append(
                                    ConversionIssue(
                                        code="OTTAVA_SPANNER_NORMALIZED_TO_TRUE_PITCH",
                                        severity="analytical_warning",
                                        stage="parse",
                                        element_tag="Ottava",
                                        message=(
                                            f"Visual {ot_sub} spanner started; MSCX <pitch> already encodes "
                                            "sounding octave, preserved directly without double transposition."
                                        ),
                                        part_id=part_id,
                                        staff_number=local_staff_num,
                                        voice_id=voice_id,
                                        measure_mc=mc,
                                        measure_printed=mn_printed,
                                        onset_in_measure_qn=str(cursor_whole * 4),
                                    )
                                )
                            elif has_prev:
                                active_ottava[g_staff_id] = None
                        else:
                            issues.append(
                                ConversionIssue(
                                    code="UNHANDLED_SPANNER_TYPE",
                                    severity="analytical_warning",
                                    stage="parse",
                                    element_tag=f"Spanner:{sp_type}",
                                    message=f"Spanner type {sp_type!r} recorded as analytical warning.",
                                    part_id=part_id,
                                    staff_number=local_staff_num,
                                    voice_id=voice_id,
                                    measure_mc=mc,
                                    measure_printed=mn_printed,
                                )
                            )
                        continue

                    if tag == "Tuplet":
                        act_n = int(item.findtext("actualNotes") or "3")
                        norm_n = int(item.findtext("normalNotes") or "2")
                        base_n = (item.findtext("baseNote") or "").strip() or None
                        tuplet_counter += 1
                        t_ratio = TupletRatio(
                            actual_notes=act_n,
                            normal_notes=norm_n,
                            normal_type=base_n,
                            tuplet_id=f"TUP_{tuplet_counter:05d}",
                        )
                        if "id" in item.attrib:
                            tuplet_id_map[item.attrib["id"]] = t_ratio
                        else:
                            active_tuplets.append(t_ratio)
                        continue

                    if tag == "endTuplet":
                        if active_tuplets:
                            active_tuplets.pop()
                        continue

                    # Tag is Chord or Rest
                    onset_m_qn = cursor_whole * 4
                    onset_mov_qn = cumulative_mov_qn + onset_m_qn

                    dur_type = (item.findtext("durationType") or "quarter").strip()
                    dots = int(item.findtext("dots") or "0")

                    # Check chord-level Tuplet reference if legacy id-style .mscx
                    local_tuplets = list(active_tuplets)
                    t_ref = item.findtext("Tuplet")
                    if t_ref and t_ref.strip() in tuplet_id_map:
                        local_tuplets.append(tuplet_id_map[t_ref.strip()])

                    tuplet_factor = Fraction(1, 1)
                    for tr in local_tuplets:
                        tuplet_factor *= Fraction(tr.normal_notes, tr.actual_notes)

                    if tag == "Rest":
                        if dur_type == "measure":
                            raw_d = item.findtext("duration")
                            base_whole = Fraction(raw_d.strip()) if raw_d else act_dur_whole
                            ev_dur_whole = base_whole * tuplet_factor
                        else:
                            base_whole = DURATION_TYPE_WHOLE_FRACTIONS[dur_type] * _dots_multiplier(dots)
                            ev_dur_whole = base_whole * tuplet_factor

                        ev_dur_qn = ev_dur_whole * 4
                        event_seq += 1
                        events_out.append(
                            ScoreEvent(
                                event_id=f"EV_{mc:04d}_S{g_staff_id}_V{voice_id}_{event_seq:05d}",
                                kind="rest",
                                onset_in_measure_qn=RationalTime(onset_m_qn),
                                onset_in_movement_qn=RationalTime(onset_mov_qn),
                                duration_qn=RationalTime(ev_dur_qn),
                                tuplet_stack=local_tuplets,
                                fermata=pending_fermata,  # type: ignore[arg-type]
                                dynamic_context=pending_dynamic,
                                hairpins=pending_hairpins,
                                pedal_state=pending_pedal,  # type: ignore[arg-type]
                                staff_text=pending_staff_text,
                                harmony_labels=pending_harmony,
                                witness_locators=[
                                    EditionWitnessLocator(
                                        edition_id=edition_id,
                                        score_version_id=score_version_id,
                                        source_file_sha256=source_sha256,
                                        part_id=part_id,
                                        staff_number=local_staff_num,
                                        voice_id=voice_id,
                                        source_measure_mc=mc,
                                        source_measure_printed=mn_printed,
                                        source_onset_in_measure_qn=RationalTime(onset_m_qn),
                                    )
                                ],
                            )
                        )
                        pending_dynamic = None
                        pending_hairpins = []
                        pending_fermata = "none"
                        pending_pedal = "none"
                        pending_staff_text = []
                        pending_harmony = []
                        cursor_whole += ev_dur_whole
                        continue

                    # Tag == "Chord"
                    for c_child in item:
                        if c_child.tag in ENGRAVING_ONLY_TAGS or c_child.tag in HANDLED_CHORD_TAGS:
                            if c_child.tag in ENGRAVING_ONLY_TAGS:
                                engraving_counts[c_child.tag] += 1
                        else:
                            issues.append(
                                ConversionIssue(
                                    code="UNHANDLED_CHORD_TAG",
                                    severity="analytical_warning",
                                    stage="parse",
                                    element_tag=c_child.tag,
                                    message=f"Chord child tag <{c_child.tag}> recorded.",
                                    part_id=part_id,
                                    staff_number=local_staff_num,
                                    voice_id=voice_id,
                                    measure_mc=mc,
                                    measure_printed=mn_printed,
                                )
                            )

                    detected_grace: GraceType = "none"
                    for g_tag, g_kind in GRACE_CHORD_TAGS.items():
                        if item.find(g_tag) is not None:
                            detected_grace = g_kind
                            break

                    is_grace = detected_grace != "none"
                    if is_grace:
                        ev_dur_whole = Fraction(0, 1)
                        ev_dur_qn = Fraction(0, 1)
                    else:
                        base_whole = DURATION_TYPE_WHOLE_FRACTIONS[dur_type] * _dots_multiplier(dots)
                        ev_dur_whole = base_whole * tuplet_factor
                        ev_dur_qn = ev_dur_whole * 4

                    # Extract chord-level articulations, ornaments, fermata, arpeggio, slurs
                    chord_artics: list[str] = []
                    chord_ornaments: list[str] = list(pending_ornaments)
                    chord_fermata = pending_fermata
                    chord_arpeggio = item.find("Arpeggio") is not None
                    chord_slurs: list[SlurMarker] = []

                    for art_el in item.findall("./Articulation"):
                        sub = (art_el.findtext("subtype") or "").strip().lower()
                        if sub in MSCX_ARTICULATION_MAP:
                            chord_artics.append(MSCX_ARTICULATION_MAP[sub])
                        elif sub in MSCX_ORNAMENT_SUBTYPES:
                            chord_ornaments.append(MSCX_ORNAMENT_SUBTYPES[sub])
                        elif "fermata" in sub:
                            chord_fermata = "inverted" if "below" in sub else "upright"
                        elif sub:
                            chord_artics.append(sub)

                    if item.find("Fermata") is not None:
                        f_sub = (item.findtext("./Fermata/subtype") or "").lower()
                        chord_fermata = "inverted" if "below" in f_sub else "upright"

                    for sp_el in item.findall("./Spanner"):
                        if sp_el.attrib.get("type") == "Slur":
                            sv_slur_key = (g_staff_id, voice_id)
                            if sp_el.find("prev") is not None:
                                slot_stack = open_slur_slots.setdefault(sv_slur_key, [])
                                if slot_stack:
                                    s_num, s_id = slot_stack.pop()
                                    part_active_slur_numbers[part_id].discard(s_num)
                                else:
                                    # Cross-voice/cross-staff slur fallback: pop most recent open slur in this part
                                    fallback_found = None
                                    for other_k, other_stack in open_slur_slots.items():
                                        if other_stack and global_staff_to_part_staff[other_k[0]][0] == part_id:
                                            fallback_found = other_stack.pop()
                                            break
                                    if fallback_found is not None:
                                        s_num, s_id = fallback_found
                                        part_active_slur_numbers[part_id].discard(s_num)
                                    else:
                                        slur_counter += 1
                                        s_num, s_id = 1, f"SL_{slur_counter:04d}"
                                chord_slurs.append(SlurMarker(slur_id=s_id, boundary="stop", number=s_num))
                            if sp_el.find("next") is not None:
                                used_nums = part_active_slur_numbers[part_id]
                                s_num = next((n for n in range(1, 17) if n not in used_nums), 1)
                                used_nums.add(s_num)
                                slur_counter += 1
                                s_id = f"SL_{slur_counter:04d}"
                                open_slur_slots.setdefault(sv_slur_key, []).append((s_num, s_id))
                                chord_slurs.append(SlurMarker(slur_id=s_id, boundary="start", number=s_num))

                    note_atoms: list[NoteAtom] = []
                    for n_el in item.findall("./Note"):
                        for n_child in n_el:
                            if n_child.tag in ENGRAVING_ONLY_TAGS:
                                engraving_counts[n_child.tag] += 1
                            elif n_child.tag not in HANDLED_NOTE_TAGS:
                                issues.append(
                                    ConversionIssue(
                                        code="UNHANDLED_NOTE_TAG",
                                        severity="analytical_warning",
                                        stage="parse",
                                        element_tag=n_child.tag,
                                        message=f"Note child tag <{n_child.tag}> recorded.",
                                        part_id=part_id,
                                        staff_number=local_staff_num,
                                        voice_id=voice_id,
                                        measure_mc=mc,
                                        measure_printed=mn_printed,
                                    )
                                )

                        midi_val = int(n_el.findtext("pitch") or "60")
                        tpc_val = int(n_el.findtext("tpc") or "14")
                        sounding_p = pitch_from_midi_and_tpc(midi_val, tpc_val)

                        if trans_spec.is_transposing:
                            written_p = sounding_p.transpose(
                                diatonic_steps=-trans_spec.diatonic_steps,
                                chromatic_semitones=-trans_spec.chromatic_semitones,
                            )
                        else:
                            written_p = sounding_p

                        tie_start = n_el.find("./Tie") is not None
                        tie_stop = False
                        for n_sp in n_el.findall("./Spanner"):
                            if n_sp.attrib.get("type") == "Tie":
                                if n_sp.find("next") is not None:
                                    tie_start = True
                                if n_sp.find("prev") is not None:
                                    tie_stop = True

                        if tie_start and tie_stop:
                            tie_val = "continue"
                        elif tie_start:
                            tie_val = "start"
                        elif tie_stop:
                            tie_val = "stop"
                        else:
                            tie_val = "none"

                        fing_txt = (n_el.findtext("./Fingering/text") or "").strip() or None
                        note_atoms.append(
                            NoteAtom(
                                written_pitch=written_p,
                                sounding_pitch=sounding_p,
                                tie=tie_val,  # type: ignore[arg-type]
                                fingering=fing_txt,
                            )
                        )
                        parsed_pitched_note_counter += 1

                    ev_kind = "grace" if is_grace else ("chord" if len(note_atoms) > 1 else "note")
                    event_seq += 1
                    events_out.append(
                        ScoreEvent(
                            event_id=f"EV_{mc:04d}_S{g_staff_id}_V{voice_id}_{event_seq:05d}",
                            kind=ev_kind,  # type: ignore[arg-type]
                            onset_in_measure_qn=RationalTime(onset_m_qn),
                            onset_in_movement_qn=RationalTime(onset_mov_qn),
                            duration_qn=RationalTime(ev_dur_qn),
                            notes=note_atoms,
                            grace_type=detected_grace,
                            grace_note_type=dur_type if is_grace else None,
                            tuplet_stack=[] if is_grace else local_tuplets,
                            articulations=chord_artics,
                            ornaments=chord_ornaments,
                            fermata=chord_fermata,  # type: ignore[arg-type]
                            arpeggiated=chord_arpeggio,
                            dynamic_context=pending_dynamic,
                            hairpins=pending_hairpins,
                            slur_ids=[s.slur_id for s in chord_slurs],
                            slurs=chord_slurs,
                            pedal_state=pending_pedal,  # type: ignore[arg-type]
                            staff_text=pending_staff_text,
                            harmony_labels=pending_harmony,
                            witness_locators=[
                                EditionWitnessLocator(
                                    edition_id=edition_id,
                                    score_version_id=score_version_id,
                                    source_file_sha256=source_sha256,
                                    part_id=part_id,
                                    staff_number=local_staff_num,
                                    voice_id=voice_id,
                                    source_measure_mc=mc,
                                    source_measure_printed=mn_printed,
                                    source_onset_in_measure_qn=RationalTime(onset_m_qn),
                                )
                            ],
                        )
                    )
                    pending_dynamic = None
                    pending_hairpins = []
                    pending_ornaments = []
                    pending_fermata = "none"
                    pending_pedal = "none"
                    pending_staff_text = []
                    pending_harmony = []
                    cursor_whole += ev_dur_whole

                # If trailing pedal release occurred at the barline after the last event, attach cleanly
                if pending_pedal == "up" and events_out:
                    last_ev = events_out[-1]
                    if last_ev.pedal_state == "none":
                        events_out[-1] = last_ev.model_copy(update={"pedal_state": "up"})

                if events_out:
                    voices_out.append(VoiceStream(voice_id=voice_id, events=events_out))

            part_staves_bucket[part_id].append(
                StaffMeasure(
                    staff_number=local_staff_num,
                    clef=current_clef,
                    voices=voices_out,
                )
            )

        measures_out.append(
            Measure(
                measure_mc=mc,
                measure_printed=mn_printed,
                is_anacrusis=is_anacrusis,
                time_signature=ts_spec,
                actual_duration_qn=RationalTime(act_dur_qn),
                key_fifths=key_fifths,
                key_mode=key_mode,  # type: ignore[arg-type]
                tempo_text=tempo_text,
                tempo_bpm_qn=tempo_bpm_qn,
                barline_right=barline_right,
                part_measures=[
                    PartMeasure(part_id=p.part_id, staves=part_staves_bucket[p.part_id])
                    for p in parts
                ],
            )
        )
        cumulative_mov_qn += act_dur_qn

    # Cross-check total pitched note count against ms3 notes_and_rests table!
    if df_nr is not None and not df_nr.empty:
        ms3_note_check_counter = int(df_nr["midi"].notna().sum())
        if parsed_pitched_note_counter != ms3_note_check_counter:
            issues.append(
                ConversionIssue(
                    code="MS3_NOTE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    stage="parse",
                    element_tag="Note",
                    message=(
                        f"Parsed {parsed_pitched_note_counter} pitched notes from XML vs "
                        f"{ms3_note_check_counter} reported by ms3."
                    ),
                )
            )

    diagnostics = ConversionDiagnostics(
        source_format="mscx",
        source_file_sha256=source_sha256,
        issues=issues,
        engraving_only_tag_counts=dict(sorted(engraving_counts.items())),
    )
    if strict:
        diagnostics.assert_no_musicological_loss()

    return CanonicalScore(
        score_version_id=score_version_id,
        work_id=work_id,
        edition_id=edition_id,
        source_file_sha256=source_sha256,
        source_relpath=source_relpath,
        source_format="mscx",
        is_synthetic_fixture=is_synthetic_fixture,
        parts=parts,
        movements=[
            Movement(
                movement_id=movement_id,
                movement_number=movement_number,
                title=resolved_title,
                measures=measures_out,
            )
        ],
        diagnostics=diagnostics,
    )
