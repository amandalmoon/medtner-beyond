"""MuseScore 3 (.mscx) parser with 4-way Ottava pitch, spans, beams, accidentals, and stable IDs."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import ms3

from medtner.registry.ingest import compute_file_sha256
from medtner.score.diagnostics import ConversionDiagnostics, ConversionIssue
from medtner.score.models import (
    OTTAVA_SUBTYPE_TO_OCTAVES,
    STEP_TO_SEMITONE,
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

BEAMABLE_DURATION_TYPES: frozenset[str] = frozenset(
    {"eighth", "16th", "32nd", "64th", "128th", "256th"}
)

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

MSCX_ACCIDENTAL_SUBTYPE_MAP: dict[str, str] = {
    "accidentalslashflat": "flat",
    "accidentalflat": "flat",
    "accidentalnatural": "natural",
    "accidentalsharp": "sharp",
    "accidentalsharp2": "double-sharp",
    "accidentaldoublesharp": "double-sharp",
    "accidentalflat2": "flat-flat",
    "accidentaldoubleflat": "flat-flat",
    "accidentalnaturalsharp": "natural-sharp",
    "accidentalnaturalflat": "natural-flat",
    "accidentaltriplesharp": "triple-sharp",
    "accidentaltripleflat": "triple-flat",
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

# STRICTLY pure graphical / pixel / layout-geometry tags (NOT musical grouping, accidentals, or stems!)
PURE_GRAPHICAL_MSCX_TAGS: frozenset[str] = frozenset(
    {
        "Segment",
        "offset",
        "off2",
        "pos",
        "visible",
        "vspacerUp",
        "vspacerDown",
        "vspacerFixed",
        "minDistance",
        "leadingSpace",
        "userLen",
        "userLen2",
        "irregular",
        "len",
        "Symbol",
    }
)

LAYOUT_PAGINATION_MSCX_TAGS: frozenset[str] = frozenset(
    {
        "LayoutBreak",
        "MeasureNumber",
    }
)

CRITICAL_UNSUPPORTED_MSCX_TAGS: frozenset[str] = frozenset(
    {
        "startRepeat",
        "endRepeat",
        "Jump",
        "Marker",
    }
)

HANDLED_VOICE_TAGS: frozenset[str] = frozenset(
    {
        "Chord",
        "Rest",
        "Beam",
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
        "SystemText",
        "Harmony",
        "BarLine",
    }
)

HANDLED_CHORD_TAGS: frozenset[str] = frozenset(
    {
        "durationType",
        "dots",
        "BeamMode",
        "StemDirection",
        "staffMove",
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
        "Accidental",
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


def _infer_family_and_role(
    inst_id: str, part_name: str, total_parts: int
) -> tuple[InstrumentFamily, EnsembleRole]:
    low = f"{inst_id} {part_name}".lower()
    if "piano" in low or "klavier" in low or "harpsichord" in low or "organ" in low:
        family: InstrumentFamily = "keyboard"
    elif "harp" in low:
        family = "harp_plucked"
    elif any(
        k in low
        for k in ("violin", "viola", "cello", "violoncello", "contrabass", "double bass", "strings")
    ):
        family = "strings"
    elif any(
        k in low
        for k in ("flute", "piccolo", "oboe", "english horn", "clarinet", "bassoon", "woodwind")
    ):
        family = "woodwinds"
    elif any(k in low for k in ("horn", "trumpet", "trombone", "tuba", "brass")):
        family = "brass"
    elif any(k in low for k in ("timpani", "percussion", "cymbal", "drum", "triangle")):
        family = "percussion"
    elif any(k in low for k in ("voice", "soprano", "alto", "tenor", "baritone", "bass")):
        family = "voice"
    else:
        family = "keyboard"

    role: EnsembleRole = (
        "soloist" if total_parts == 1 or "solo" in low else "orchestra_principal"
    )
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


def _parse_accidental_spec(acc_el: ET.Element) -> AccidentalDisplaySpec:
    sub_raw = (acc_el.findtext("subtype") or "accidentalNatural").strip()
    alter_name = MSCX_ACCIDENTAL_SUBTYPE_MAP.get(sub_raw.lower(), sub_raw)
    role_txt = (acc_el.findtext("role") or "0").strip()
    bracket_txt = (acc_el.findtext("bracket") or "0").strip()
    if bracket_txt == "1":
        bracket_style = "parentheses"
        role = "cautionary"
    elif bracket_txt == "2":
        bracket_style = "brackets"
        role = "editorial"
    elif role_txt == "1":
        bracket_style = "none"
        role = "editorial"
    else:
        bracket_style = "none"
        role = "explicit"
    return AccidentalDisplaySpec(
        alter_name=alter_name,
        role=role,  # type: ignore[arg-type]
        bracket_style=bracket_style,  # type: ignore[arg-type]
    )


def _prescan_staff_ottava_spans(
    *,
    staff_measures: list[ET.Element],
    measure_meta: list[tuple[int, str, Fraction, Fraction]],
    part_id: str,
    local_staff_num: int,
    movement_id: str,
) -> list[dict[str, Any]]:
    """Pre-scan a global <Staff> to determine exact [start_mov_qn, end_mov_qn) Ottava intervals."""
    open_span: dict[str, Any] | None = None
    completed: list[dict[str, Any]] = []
    seq = 0

    for m_idx, m_el in enumerate(staff_measures):
        mc, mn_printed, act_dur_whole, cum_mov_qn = measure_meta[m_idx]
        for v_el in m_el.findall("./voice"):
            cursor_whole = Fraction(0, 1)
            active_tuplets: list[tuple[int, int]] = []
            for item in v_el:
                tag = item.tag
                if tag == "location":
                    ft = item.findtext("fractions")
                    if ft:
                        cursor_whole += Fraction(ft.strip())
                elif tag == "Tuplet":
                    act_n = int(item.findtext("actualNotes") or "3")
                    norm_n = int(item.findtext("normalNotes") or "2")
                    active_tuplets.append((act_n, norm_n))
                elif tag == "endTuplet":
                    if active_tuplets:
                        active_tuplets.pop()
                elif tag == "Spanner" and item.attrib.get("type") == "Ottava":
                    onset_m_qn = cursor_whole * 4
                    onset_mov_qn = cum_mov_qn + onset_m_qn
                    if item.find("prev") is not None and open_span is not None:
                        open_span["end_measure_mc"] = mc
                        open_span["end_measure_printed"] = mn_printed
                        open_span["end_onset_qn"] = RationalTime(onset_m_qn)
                        open_span["end_movement_onset_qn"] = RationalTime(onset_mov_qn)
                        completed.append(open_span)
                        open_span = None
                    if item.find("next") is not None:
                        raw_sub = (item.findtext("./Ottava/subtype") or "8va").strip()
                        subtype: OttavaSubtype = (
                            raw_sub if raw_sub in OTTAVA_SUBTYPE_TO_OCTAVES else "8va"  # type: ignore[assignment]
                        )
                        seq += 1
                        open_span = {
                            "span_id": f"otv.{movement_id}.{part_id}.s{local_staff_num}.{seq}",
                            "part_id": part_id,
                            "staff_number": local_staff_num,
                            "subtype": subtype,
                            "octave_shift": OTTAVA_SUBTYPE_TO_OCTAVES[subtype],
                            "start_measure_mc": mc,
                            "start_measure_printed": mn_printed,
                            "start_onset_qn": RationalTime(onset_m_qn),
                            "start_movement_onset_qn": RationalTime(onset_mov_qn),
                            "start_event_id": None,
                            "end_measure_mc": mc,
                            "end_measure_printed": mn_printed,
                            "end_onset_qn": RationalTime(act_dur_whole * 4),
                            "end_movement_onset_qn": RationalTime(cum_mov_qn + act_dur_whole * 4),
                            "end_event_id": None,
                        }
                elif tag in ("Chord", "Rest"):
                    is_grace = any(item.find(gt) is not None for gt in GRACE_CHORD_TAGS)
                    if not is_grace:
                        dur_type = (item.findtext("durationType") or "quarter").strip()
                        dots = int(item.findtext("dots") or "0")
                        tf = Fraction(1, 1)
                        for a_n, n_n in active_tuplets:
                            tf *= Fraction(n_n, a_n)
                        if tag == "Rest" and dur_type == "measure":
                            rd = item.findtext("duration")
                            bw = Fraction(rd.strip()) if rd else act_dur_whole
                        else:
                            bw = DURATION_TYPE_WHOLE_FRACTIONS[dur_type] * _dots_multiplier(dots)
                        cursor_whole += bw * tf

    if open_span is not None:
        last_mc, last_mn, last_act_whole, last_cum_qn = measure_meta[-1]
        open_span["end_measure_mc"] = last_mc
        open_span["end_measure_printed"] = last_mn
        open_span["end_onset_qn"] = RationalTime(last_act_whole * 4)
        open_span["end_movement_onset_qn"] = RationalTime(last_cum_qn + last_act_whole * 4)
        completed.append(open_span)

    return completed


def _find_nearest_event_id_at_or_before(
    events_by_staff: list[tuple[Fraction, str]],
    target_mov_qn: Fraction,
    *,
    at_or_after: bool,
) -> str | None:
    if not events_by_staff:
        return None
    if at_or_after:
        for mov_on, eid in events_by_staff:
            if mov_on >= target_mov_qn:
                return eid
        return events_by_staff[-1][1]
    chosen: str | None = None
    for mov_on, eid in events_by_staff:
        if mov_on < target_mov_qn:
            chosen = eid
        else:
            break
    return chosen or events_by_staff[0][1]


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
    external_corpus_source: str = "dcml_medtner_tales_v2_3",
    is_synthetic_fixture: bool = False,
    strict: bool = True,
) -> CanonicalScore:
    """Parse a MuseScore 3 .mscx file into CanonicalScore v1.1.0, cross-verified against ms3."""
    if not mscx_path.is_file():
        raise FileNotFoundError(f"MSCX file not found: {mscx_path}")

    source_sha256, _ = compute_file_sha256(mscx_path)
    issues: list[ConversionIssue] = []
    pagination_counts: Counter[str] = Counter()
    engraving_counts: Counter[str] = Counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ms3_score = ms3.Score(str(mscx_path))
        df_measures = ms3_score.mscx.measures()
        df_nr = ms3_score.mscx.notes_and_rests()

    if df_measures is None or df_measures.empty:
        raise ValueError(f"ms3 extracted zero measures from {mscx_path}")

    for _, m_row in df_measures.iterrows():
        mc_val = int(m_row["mc"])
        mn_val = str(m_row["mn"])
        rep_val = m_row.get("repeats")
        if rep_val is not None and str(rep_val) not in (
            "nan",
            "<NA>",
            "None",
            "firstMeasure",
            "lastMeasure",
        ):
            issues.append(
                ConversionIssue(
                    code="REPEAT_STRUCTURE_NOT_UNFOLDED",
                    severity="musicological_critical",
                    loss_classification="musicological_critical_loss",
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

    resolved_title = movement_title
    if not resolved_title:
        for meta in score_el.findall("./metaTag"):
            if (
                meta.attrib.get("name") in ("movementTitle", "workTitle")
                and (meta.text or "").strip()
            ):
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
        short_name = (
            (inst_el.findtext("shortName") if inst_el is not None else None) or ""
        ).strip()

        trans_chrom = int(
            (inst_el.findtext("transposeChromatic") if inst_el is not None else None) or "0"
        )
        trans_diat = int(
            (inst_el.findtext("transposeDiatonic") if inst_el is not None else None) or "0"
        )
        trans_spec = TranspositionSpec(
            is_transposing=(trans_chrom != 0 or trans_diat != 0),
            chromatic_semitones=trans_chrom,
            diatonic_steps=trans_diat,
        )

        p_staff_els = p_el.findall("./Staff")
        staves_count = max(1, len(p_staff_els))
        part_id = (
            f"part_{p_idx}"
            if len(part_els) > 1
            else "piano"
            if "piano" in inst_id.lower()
            else "part_1"
        )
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
            def_clef = (
                s_el.findtext("defaultClef") or ("G" if local_s_idx == 1 else "F")
            ).strip()
            staff_default_clefs[g_staff_id] = "bass" if def_clef.startswith("F") else "treble"

    xml_staff_measures: dict[int, list[ET.Element]] = {}
    for s_body in score_el.findall("./Staff"):
        g_id = int(s_body.attrib["id"])
        xml_staff_measures[g_id] = s_body.findall("./Measure")

    total_measures = len(df_measures)
    measure_meta: list[tuple[int, str, Fraction, Fraction]] = []
    cum_qn_scan = Fraction(0, 1)
    for m_idx in range(total_measures):
        m_row = df_measures.iloc[m_idx]
        mc_i = int(m_row["mc"])
        mn_s = str(m_row["mn"])
        act_w = Fraction(str(m_row["act_dur"]))
        measure_meta.append((mc_i, mn_s, act_w, cum_qn_scan))
        cum_qn_scan += act_w * 4

    for g_id, m_list in xml_staff_measures.items():
        if len(m_list) != total_measures:
            issues.append(
                ConversionIssue(
                    code="MEASURE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    loss_classification="musicological_critical_loss",
                    stage="parse",
                    element_tag="Measure",
                    message=f"Staff {g_id} has {len(m_list)} XML measures vs ms3 {total_measures}.",
                )
            )

    # Pass 1: Pre-scan Ottava intervals per global staff so all voices on that staff get true octave shift
    raw_ottava_by_gstaff: dict[int, list[dict[str, Any]]] = {}
    for g_staff_id in sorted(global_staff_to_part_staff.keys()):
        pid, local_s_num, _ = global_staff_to_part_staff[g_staff_id]
        raw_ottava_by_gstaff[g_staff_id] = _prescan_staff_ottava_spans(
            staff_measures=xml_staff_measures[g_staff_id],
            measure_meta=measure_meta,
            part_id=pid,
            local_staff_num=local_s_num,
            movement_id=movement_id,
        )

    # Track open slurs, hairpins, pedals, and ties
    open_slur_slots: dict[tuple[int, str], list[tuple[int, str, int, str, int, Fraction, str]]] = {}
    part_active_slur_numbers: dict[str, set[int]] = {p.part_id: set() for p in parts}
    slur_spans_out: list[SlurSpan] = []

    open_hairpins_by_gstaff: dict[
        int, list[tuple[int, str, str, str, str, int, Fraction, str | None]]
    ] = {g: [] for g in global_staff_to_part_staff}
    hairpin_spans_out: list[HairpinSpan] = []

    open_pedal_by_gstaff: dict[int, tuple[str, int, Fraction, str | None]] = {}
    pedal_spans_out: list[PedalSpan] = []

    staff_pitched_timeline: dict[int, list[tuple[Fraction, str]]] = {
        g: [] for g in global_staff_to_part_staff
    }

    slur_counter = 0
    hairpin_counter = 0
    pedal_counter = 0
    tuplet_counter = 0
    parsed_pitched_note_counter = 0

    measures_out: list[Measure] = []
    cumulative_mov_qn = Fraction(0, 1)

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
        key_fifths = (
            int(keysig_val)
            if keysig_val is not None and str(keysig_val) not in ("nan", "<NA>")
            else None
        )
        key_mode: str | None = None
        tempo_text: str | None = None
        tempo_bpm_qn: float | None = None
        system_texts: list[str] = []
        barline_right: str | None = None

        part_staves_bucket: dict[str, list[StaffMeasure]] = {p.part_id: [] for p in parts}

        for g_staff_id in sorted(global_staff_to_part_staff.keys()):
            part_id, local_staff_num, trans_spec = global_staff_to_part_staff[g_staff_id]
            m_el = xml_staff_measures[g_staff_id][m_idx]
            gstaff_ottavas = raw_ottava_by_gstaff[g_staff_id]

            for m_child in m_el:
                if m_child.tag == "voice":
                    continue
                if m_child.tag in CRITICAL_UNSUPPORTED_MSCX_TAGS:
                    issues.append(
                        ConversionIssue(
                            code="CRITICAL_REPEAT_OR_JUMP_TAG",
                            severity="musicological_critical",
                            loss_classification="musicological_critical_loss",
                            stage="parse",
                            element_tag=m_child.tag,
                            message=f"Critical repeat/jump element <{m_child.tag}> is not unfolded.",
                            part_id=part_id,
                            staff_number=local_staff_num,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )
                elif m_child.tag in LAYOUT_PAGINATION_MSCX_TAGS:
                    pagination_counts[m_child.tag] += 1
                elif m_child.tag in PURE_GRAPHICAL_MSCX_TAGS:
                    engraving_counts[m_child.tag] += 1
                elif m_child.tag == "Spanner" and m_child.attrib.get("type") == "Volta":
                    issues.append(
                        ConversionIssue(
                            code="VOLTA_SPANNER_UNSUPPORTED",
                            severity="musicological_critical",
                            loss_classification="musicological_critical_loss",
                            stage="parse",
                            element_tag="Volta",
                            message="Volta ending bracket encountered without repeat unfolding.",
                            part_id=part_id,
                            staff_number=local_staff_num,
                            measure_mc=mc,
                            measure_printed=mn_printed,
                        )
                    )
                else:
                    issues.append(
                        ConversionIssue(
                            code="UNHANDLED_MEASURE_TAG",
                            severity="analytical_warning",
                            loss_classification="analytical_metadata_warning",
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
            staff_timed_annotations: list[TimedStaffAnnotation] = []

            for v_idx, v_el in enumerate(m_el.findall("./voice"), start=1):
                voice_id = str(v_idx)
                cursor_whole = Fraction(0, 1)
                active_tuplets: list[TupletRatio] = []
                tuplet_id_map: dict[str, TupletRatio] = {}
                onset_ord_counter: Counter[tuple[int, int, str]] = Counter()
                beam_group_open = False
                next_beam_stem_hint: str | None = None

                pending_dynamic: str | None = None
                pending_hairpins: list[HairpinMarker] = []
                pending_pedal_markers: list[PedalMarker] = []
                pending_ornaments: list[str] = []
                pending_fermata: str = "none"
                pending_pedal: str = "none"
                pending_staff_text: list[str] = []
                pending_ext_harmony: list[ExternalHarmonyAnnotation] = []
                events_out: list[ScoreEvent] = []

                def flush_detached_annotations(at_whole: Fraction) -> None:
                    nonlocal pending_dynamic, pending_staff_text, pending_ext_harmony
                    on_rt = RationalTime(at_whole * 4)
                    if pending_dynamic is not None:
                        staff_timed_annotations.append(
                            TimedStaffAnnotation(
                                kind="dynamic",
                                onset_in_measure_qn=on_rt,
                                value=pending_dynamic,
                            )
                        )
                        pending_dynamic = None
                    for st_val in pending_staff_text:
                        staff_timed_annotations.append(
                            TimedStaffAnnotation(
                                kind="staff_text",
                                onset_in_measure_qn=on_rt,
                                value=st_val,
                            )
                        )
                    pending_staff_text = []
                    for eh_val in pending_ext_harmony:
                        staff_timed_annotations.append(
                            TimedStaffAnnotation(
                                kind="external_harmony",
                                onset_in_measure_qn=on_rt,
                                value=eh_val.raw_label,
                                corpus_source=eh_val.corpus_source,
                            )
                        )
                    pending_ext_harmony = []

                for item in v_el:
                    tag = item.tag
                    if tag in CRITICAL_UNSUPPORTED_MSCX_TAGS:
                        issues.append(
                            ConversionIssue(
                                code="CRITICAL_REPEAT_OR_JUMP_TAG",
                                severity="musicological_critical",
                                loss_classification="musicological_critical_loss",
                                stage="parse",
                                element_tag=tag,
                                message=f"Critical repeat/jump element <{tag}> encountered.",
                                part_id=part_id,
                                staff_number=local_staff_num,
                                voice_id=voice_id,
                                measure_mc=mc,
                                measure_printed=mn_printed,
                            )
                        )
                        continue

                    if tag in LAYOUT_PAGINATION_MSCX_TAGS:
                        pagination_counts[tag] += 1
                        continue

                    if tag in PURE_GRAPHICAL_MSCX_TAGS:
                        engraving_counts[tag] += 1
                        continue

                    if tag not in HANDLED_VOICE_TAGS:
                        issues.append(
                            ConversionIssue(
                                code="UNHANDLED_VOICE_TAG",
                                severity="analytical_warning",
                                loss_classification="analytical_metadata_warning",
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

                    if tag == "Beam":
                        sd_txt = (item.findtext("StemDirection") or "").strip().lower()
                        next_beam_stem_hint = sd_txt if sd_txt in ("up", "down", "double") else None
                        continue

                    if tag == "location":
                        frac_txt = item.findtext("fractions")
                        if frac_txt:
                            delta_w = Fraction(frac_txt.strip())
                            if delta_w != 0:
                                flush_detached_annotations(cursor_whole)
                            cursor_whole += delta_w
                        continue

                    if tag == "Clef":
                        c_type = (
                            item.findtext("concertClefType")
                            or item.findtext("transposingClefType")
                            or "G"
                        ).strip()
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
                        continue

                    if tag == "Tempo":
                        raw_t = item.findtext("tempo")
                        if raw_t:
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
                            if pending_dynamic is not None:
                                flush_detached_annotations(cursor_whole)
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

                    if tag == "SystemText":
                        txt_el = item.find("text")
                        txt_val = "".join(txt_el.itertext()).strip() if txt_el is not None else ""
                        if txt_val:
                            system_texts.append(txt_val)
                        continue

                    if tag == "Harmony":
                        h_raw = _extract_harmony_text(item)
                        pending_ext_harmony.append(
                            ExternalHarmonyAnnotation(
                                corpus_source=external_corpus_source,
                                raw_label=h_raw,
                                is_project_functional_interpretation=False,
                            )
                        )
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
                        cur_on_qn = cursor_whole * 4

                        if sp_type == "Volta":
                            issues.append(
                                ConversionIssue(
                                    code="VOLTA_SPANNER_UNSUPPORTED",
                                    severity="musicological_critical",
                                    loss_classification="musicological_critical_loss",
                                    stage="parse",
                                    element_tag="Volta",
                                    message="Volta spanner encountered without repeat unfolding.",
                                    part_id=part_id,
                                    staff_number=local_staff_num,
                                    voice_id=voice_id,
                                    measure_mc=mc,
                                    measure_printed=mn_printed,
                                )
                            )
                        elif sp_type == "HairPin":
                            staff_hp_list = open_hairpins_by_gstaff[g_staff_id]
                            if has_prev:
                                matched_idx = next(
                                    (
                                        idx_hp
                                        for idx_hp, hp_t in enumerate(staff_hp_list)
                                        if hp_t[3] == voice_id
                                    ),
                                    None,
                                )
                                if matched_idx is None:
                                    matched_idx = next(
                                        (
                                            idx_hp
                                            for idx_hp, hp_t in enumerate(staff_hp_list)
                                            if hp_t[4] == "staff"
                                        ),
                                        None,
                                    )
                                open_hp = (
                                    staff_hp_list.pop(matched_idx)
                                    if matched_idx is not None
                                    else None
                                )
                                hp_num = open_hp[0] if open_hp else 1
                                hp_sp_id = open_hp[1] if open_hp else None
                                hp_v_id = open_hp[3] if open_hp else voice_id
                                hp_v_scope = open_hp[4] if open_hp else "staff"
                                pending_hairpins.append(
                                    HairpinMarker(
                                        kind="stop",
                                        number=hp_num,
                                        span_id=hp_sp_id,
                                        voice_id=hp_v_id if hp_v_scope == "voice_specific" else None,
                                        voice_scope=hp_v_scope,  # type: ignore[arg-type]
                                    )
                                )
                                if open_hp is not None:
                                    _, sp_id, k_orig, orig_vid, orig_scope, st_mc, st_on, st_ev = (
                                        open_hp
                                    )
                                    hairpin_spans_out.append(
                                        HairpinSpan(
                                            span_id=sp_id,
                                            part_id=part_id,
                                            staff_number=local_staff_num,
                                            voice_id=orig_vid
                                            if orig_scope == "voice_specific"
                                            else None,
                                            voice_scope=orig_scope,  # type: ignore[arg-type]
                                            kind=k_orig,  # type: ignore[arg-type]
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=mc,
                                            end_onset_qn=RationalTime(cur_on_qn),
                                            end_event_id=events_out[-1].event_id
                                            if events_out
                                            else None,
                                        )
                                    )
                            if has_next:
                                hp_sub = (item.findtext("./HairPin/subtype") or "0").strip()
                                hp_kind = "diminuendo" if hp_sub == "1" else "crescendo"
                                va_txt = (item.findtext("./HairPin/voiceAssignment") or "0").strip()
                                hp_scope = (
                                    "voice_specific"
                                    if va_txt in ("1", "currentVoiceOnly")
                                    else "staff"
                                )
                                used_hp_nums = {hp_t[0] for hp_t in staff_hp_list}
                                hp_num = next((n for n in range(1, 9) if n not in used_hp_nums), 1)
                                hairpin_counter += 1
                                hp_sp_id = f"hp.{movement_id}.{part_id}.s{local_staff_num}.{hairpin_counter}"
                                staff_hp_list.append(
                                    (
                                        hp_num,
                                        hp_sp_id,
                                        hp_kind,
                                        voice_id,
                                        hp_scope,
                                        mc,
                                        cur_on_qn,
                                        None,
                                    )
                                )
                                pending_hairpins.append(
                                    HairpinMarker(
                                        kind=hp_kind,
                                        number=hp_num,
                                        span_id=hp_sp_id,
                                        voice_id=voice_id if hp_scope == "voice_specific" else None,
                                        voice_scope=hp_scope,  # type: ignore[arg-type]
                                    )
                                )
                        elif sp_type == "Pedal":
                            if has_prev and has_next:
                                open_ped = open_pedal_by_gstaff.pop(g_staff_id, None)
                                if open_ped is not None:
                                    ped_spans_id, st_mc, st_on, st_ev = open_ped
                                    pedal_spans_out.append(
                                        PedalSpan(
                                            span_id=ped_spans_id,
                                            part_id=part_id,
                                            staff_number=local_staff_num,
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=mc,
                                            end_onset_qn=RationalTime(cur_on_qn),
                                            end_event_id=events_out[-1].event_id if events_out else None,
                                        )
                                    )
                                pedal_counter += 1
                                new_ped_id = f"ped.{movement_id}.{part_id}.s{local_staff_num}.{pedal_counter}"
                                open_pedal_by_gstaff[g_staff_id] = (new_ped_id, mc, cur_on_qn, None)
                                pending_pedal = "change"
                                pending_pedal_markers.append(
                                    PedalMarker(kind="change", placement="before", span_id=new_ped_id)
                                )
                            elif has_next:
                                if pending_pedal == "up":
                                    pending_pedal = "change"
                                    pedal_counter += 1
                                    new_ped_id = f"ped.{movement_id}.{part_id}.s{local_staff_num}.{pedal_counter}"
                                    open_pedal_by_gstaff[g_staff_id] = (new_ped_id, mc, cur_on_qn, None)
                                    pending_pedal_markers = [
                                        PedalMarker(kind="change", placement="before", span_id=new_ped_id)
                                    ]
                                else:
                                    pending_pedal = "down"
                                    pedal_counter += 1
                                    new_ped_id = f"ped.{movement_id}.{part_id}.s{local_staff_num}.{pedal_counter}"
                                    open_pedal_by_gstaff[g_staff_id] = (new_ped_id, mc, cur_on_qn, None)
                                    pending_pedal_markers.append(
                                        PedalMarker(kind="start", placement="before", span_id=new_ped_id)
                                    )
                            elif has_prev:
                                open_ped = open_pedal_by_gstaff.pop(g_staff_id, None)
                                ped_id = open_ped[0] if open_ped else None
                                if open_ped is not None:
                                    _, st_mc, st_on, st_ev = open_ped
                                    pedal_spans_out.append(
                                        PedalSpan(
                                            span_id=open_ped[0],
                                            part_id=part_id,
                                            staff_number=local_staff_num,
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev,
                                            end_measure_mc=mc,
                                            end_onset_qn=RationalTime(cur_on_qn),
                                            end_event_id=events_out[-1].event_id if events_out else None,
                                        )
                                    )
                                pending_pedal = "up"
                                pending_pedal_markers.append(
                                    PedalMarker(kind="stop", placement="before", span_id=ped_id)
                                )
                        elif sp_type == "Trill":
                            if has_next:
                                tr_sub = (
                                    (item.findtext("./Trill/subtype") or "trill").strip().lower()
                                )
                                pending_ornaments.append(
                                    MSCX_ORNAMENT_SUBTYPES.get(tr_sub, "trill")
                                )
                        elif sp_type == "Ottava":
                            # Handled losslessly via Pass 1 OttavaSpan intervals!
                            pass
                        else:
                            issues.append(
                                ConversionIssue(
                                    code="UNHANDLED_SPANNER_TYPE",
                                    severity="analytical_warning",
                                    loss_classification="analytical_metadata_warning",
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
                    onset_rt = RationalTime(onset_m_qn)

                    dur_type = (item.findtext("durationType") or "quarter").strip()
                    dots = int(item.findtext("dots") or "0")

                    local_tuplets = list(active_tuplets)
                    t_ref = item.findtext("Tuplet")
                    if t_ref and t_ref.strip() in tuplet_id_map:
                        local_tuplets.append(tuplet_id_map[t_ref.strip()])

                    tuplet_factor = Fraction(1, 1)
                    for tr in local_tuplets:
                        tuplet_factor *= Fraction(tr.normal_notes, tr.actual_notes)

                    if tag == "Rest":
                        if beam_group_open and events_out and events_out[-1].beam_state in ("begin", "continue"):
                            events_out[-1] = events_out[-1].model_copy(update={"beam_state": "end"})
                        beam_group_open = False
                        next_beam_stem_hint = None

                        if dur_type == "measure":
                            raw_d = item.findtext("duration")
                            base_whole = Fraction(raw_d.strip()) if raw_d else act_dur_whole
                            ev_dur_whole = base_whole * tuplet_factor
                        else:
                            base_whole = DURATION_TYPE_WHOLE_FRACTIONS[dur_type] * _dots_multiplier(
                                dots
                            )
                            ev_dur_whole = base_whole * tuplet_factor

                        ev_dur_qn = ev_dur_whole * 4
                        ord_key = (onset_rt.num, onset_rt.den, "rest")
                        ord_idx = onset_ord_counter[ord_key]
                        onset_ord_counter[ord_key] += 1
                        ev_id = make_stable_event_id(
                            movement_id=movement_id,
                            part_id=part_id,
                            staff_number=local_staff_num,
                            voice_id=voice_id,
                            measure_mc=mc,
                            onset_qn=onset_rt,
                            kind="rest",
                            ordinal_at_onset=ord_idx,
                        )

                        events_out.append(
                            ScoreEvent(
                                event_id=ev_id,
                                kind="rest",
                                onset_in_measure_qn=onset_rt,
                                onset_in_movement_qn=RationalTime(onset_mov_qn),
                                duration_qn=RationalTime(ev_dur_qn),
                                tuplet_stack=local_tuplets,
                                fermata=pending_fermata,  # type: ignore[arg-type]
                                dynamic_context=pending_dynamic,
                                hairpins=pending_hairpins,
                                pedal_state=pending_pedal,  # type: ignore[arg-type]
                                pedal_markers=pending_pedal_markers,
                                staff_text=pending_staff_text,
                                external_harmony_labels=pending_ext_harmony,
                                harmony_labels=[h.raw_label for h in pending_ext_harmony],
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
                                        source_onset_in_measure_qn=onset_rt,
                                    )
                                ],
                            )
                        )
                        pending_dynamic = None
                        pending_hairpins = []
                        pending_pedal_markers = []
                        pending_fermata = "none"
                        pending_pedal = "none"
                        pending_staff_text = []
                        pending_ext_harmony = []
                        cursor_whole += ev_dur_whole
                        continue

                    # Tag == "Chord"
                    for c_child in item:
                        if c_child.tag in PURE_GRAPHICAL_MSCX_TAGS:
                            engraving_counts[c_child.tag] += 1
                        elif c_child.tag in LAYOUT_PAGINATION_MSCX_TAGS:
                            pagination_counts[c_child.tag] += 1
                        elif c_child.tag not in HANDLED_CHORD_TAGS:
                            issues.append(
                                ConversionIssue(
                                    code="UNHANDLED_CHORD_TAG",
                                    severity="analytical_warning",
                                    loss_classification="analytical_metadata_warning",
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
                        base_whole = DURATION_TYPE_WHOLE_FRACTIONS[dur_type] * _dots_multiplier(
                            dots
                        )
                        ev_dur_whole = base_whole * tuplet_factor
                        ev_dur_qn = ev_dur_whole * 4

                    # Extract BeamMode, StemDirection, and cross-staff staffMove
                    raw_bm = (item.findtext("BeamMode") or "").strip().lower()
                    beam_state: BeamState = "none"
                    if not is_grace:
                        if raw_bm == "begin":
                            if beam_group_open and events_out and events_out[-1].beam_state in ("begin", "continue"):
                                events_out[-1] = events_out[-1].model_copy(update={"beam_state": "end"})
                            beam_state = "begin"
                            beam_group_open = True
                        elif raw_bm == "mid":
                            beam_state = "continue"
                            beam_group_open = True
                        elif raw_bm == "end":
                            beam_state = "end"
                            beam_group_open = False
                        elif raw_bm == "no":
                            if beam_group_open and events_out and events_out[-1].beam_state in ("begin", "continue"):
                                events_out[-1] = events_out[-1].model_copy(update={"beam_state": "end"})
                            beam_state = "no_beam"
                            beam_group_open = False
                        elif beam_group_open and dur_type in BEAMABLE_DURATION_TYPES:
                            beam_state = "end"
                            beam_group_open = False
                        else:
                            if beam_group_open and events_out and events_out[-1].beam_state in ("begin", "continue"):
                                events_out[-1] = events_out[-1].model_copy(update={"beam_state": "end"})
                            beam_group_open = False

                    raw_sd = (item.findtext("StemDirection") or "").strip().lower()
                    if raw_sd in ("up", "down", "double"):
                        stem_dir = raw_sd
                    elif next_beam_stem_hint in ("up", "down", "double"):
                        stem_dir = next_beam_stem_hint
                    else:
                        stem_dir = "none"
                    if not beam_group_open:
                        next_beam_stem_hint = None

                    staff_move_val = int((item.findtext("staffMove") or "0").strip())
                    target_staff_override = (
                        local_staff_num + staff_move_val if staff_move_val != 0 else None
                    )

                    # Compute active Ottava octave shift on this staff at onset_mov_qn
                    ottava_shift = 0
                    for otv_dict in gstaff_ottavas:
                        st_mov = otv_dict["start_movement_onset_qn"].as_fraction()
                        en_mov = otv_dict["end_movement_onset_qn"].as_fraction()
                        if st_mov <= onset_mov_qn < en_mov:
                            ottava_shift += int(otv_dict["octave_shift"])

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

                    raw_note_els = item.findall("./Note")
                    ev_kind = "grace" if is_grace else ("chord" if len(raw_note_els) > 1 else "note")
                    ord_key = (onset_rt.num, onset_rt.den, ev_kind)
                    ord_idx = onset_ord_counter[ord_key]
                    onset_ord_counter[ord_key] += 1
                    ev_id = make_stable_event_id(
                        movement_id=movement_id,
                        part_id=part_id,
                        staff_number=local_staff_num,
                        voice_id=voice_id,
                        measure_mc=mc,
                        onset_qn=onset_rt,
                        kind=ev_kind,
                        ordinal_at_onset=ord_idx,
                    )

                    # Slur start/stop pairing producing Movement.slur_spans + event SlurMarkers
                    for sp_el in item.findall("./Spanner"):
                        if sp_el.attrib.get("type") == "Slur":
                            sv_slur_key = (g_staff_id, voice_id)
                            if sp_el.find("prev") is not None:
                                slot_stack = open_slur_slots.setdefault(sv_slur_key, [])
                                popped = None
                                if slot_stack:
                                    popped = slot_stack.pop()
                                else:
                                    for other_k, other_stack in open_slur_slots.items():
                                        if (
                                            other_stack
                                            and global_staff_to_part_staff[other_k[0]][0] == part_id
                                        ):
                                            popped = other_stack.pop()
                                            break
                                if popped is not None:
                                    s_num, s_id, st_s, st_v, st_mc, st_on, st_ev_id = popped
                                    part_active_slur_numbers[part_id].discard(s_num)
                                    slur_spans_out.append(
                                        SlurSpan(
                                            slur_id=s_id,
                                            part_id=part_id,
                                            start_staff=st_s,
                                            start_voice=st_v,
                                            start_measure_mc=st_mc,
                                            start_onset_qn=RationalTime(st_on),
                                            start_event_id=st_ev_id,
                                            end_staff=local_staff_num,
                                            end_voice=voice_id,
                                            end_measure_mc=mc,
                                            end_onset_qn=onset_rt,
                                            end_event_id=ev_id,
                                        )
                                    )
                                else:
                                    slur_counter += 1
                                    s_num, s_id = 1, f"sl.{movement_id}.{part_id}.{slur_counter}"
                                chord_slurs.append(
                                    SlurMarker(slur_id=s_id, boundary="stop", number=s_num)
                                )
                            if sp_el.find("next") is not None:
                                used_nums = part_active_slur_numbers[part_id]
                                s_num = next((n for n in range(1, 17) if n not in used_nums), 1)
                                used_nums.add(s_num)
                                slur_counter += 1
                                s_id = f"sl.{movement_id}.{part_id}.{slur_counter}"
                                open_slur_slots.setdefault(sv_slur_key, []).append(
                                    (s_num, s_id, local_staff_num, voice_id, mc, onset_m_qn, ev_id)
                                )
                                chord_slurs.append(
                                    SlurMarker(slur_id=s_id, boundary="start", number=s_num)
                                )

                    # Attach start_event_id to any hairpin/pedal opened right before this chord
                    staff_hp_list = open_hairpins_by_gstaff[g_staff_id]
                    for idx_hp, hp_tup in enumerate(staff_hp_list):
                        if hp_tup[7] is None and (hp_tup[3] == voice_id or hp_tup[4] == "staff"):
                            staff_hp_list[idx_hp] = (*hp_tup[:7], ev_id)
                    if g_staff_id in open_pedal_by_gstaff and open_pedal_by_gstaff[g_staff_id][3] is None:
                        pd_id, pd_mc, pd_on, _ = open_pedal_by_gstaff[g_staff_id]
                        open_pedal_by_gstaff[g_staff_id] = (pd_id, pd_mc, pd_on, ev_id)

                    base_witness = EditionWitnessLocator(
                        edition_id=edition_id,
                        score_version_id=score_version_id,
                        source_file_sha256=source_sha256,
                        part_id=part_id,
                        staff_number=local_staff_num,
                        voice_id=voice_id,
                        source_measure_mc=mc,
                        source_measure_printed=mn_printed,
                        source_onset_in_measure_qn=onset_rt,
                    )

                    note_atoms: list[NoteAtom] = []
                    for atom_idx, n_el in enumerate(raw_note_els):
                        for n_child in n_el:
                            if n_child.tag in PURE_GRAPHICAL_MSCX_TAGS:
                                engraving_counts[n_child.tag] += 1
                            elif n_child.tag not in HANDLED_NOTE_TAGS:
                                issues.append(
                                    ConversionIssue(
                                        code="UNHANDLED_NOTE_TAG",
                                        severity="analytical_warning",
                                        loss_classification="analytical_metadata_warning",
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
                        notated_concert_p = pitch_from_midi_and_tpc(midi_val, tpc_val)
                        sounding_p = notated_concert_p.transpose(
                            diatonic_steps=7 * ottava_shift,
                            chromatic_semitones=12 * ottava_shift,
                        )

                        if trans_spec.is_transposing:
                            written_p = sounding_p.transpose(
                                diatonic_steps=-trans_spec.diatonic_steps,
                                chromatic_semitones=-trans_spec.chromatic_semitones,
                            )
                            staff_notated_p = written_p.transpose(
                                diatonic_steps=-7 * ottava_shift,
                                chromatic_semitones=-12 * ottava_shift,
                            )
                        else:
                            written_p = sounding_p
                            staff_notated_p = notated_concert_p

                        acc_el = n_el.find("Accidental")
                        acc_spec = _parse_accidental_spec(acc_el) if acc_el is not None else None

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
                        n_id = make_stable_note_id(ev_id, atom_idx, written_p)
                        n_loc = base_witness.model_copy(update={"note_index_in_chord": atom_idx})

                        note_atoms.append(
                            NoteAtom(
                                note_id=n_id,
                                staff_notated_pitch=staff_notated_p,
                                ottava_shift_octaves=ottava_shift,
                                written_pitch=written_p,
                                sounding_pitch=sounding_p,
                                accidental_display=acc_spec,
                                tie=tie_val,  # type: ignore[arg-type]
                                fingering=fing_txt,
                                staff_override=target_staff_override,
                                note_locator=n_loc,
                            )
                        )
                        parsed_pitched_note_counter += 1

                    staff_pitched_timeline[g_staff_id].append((onset_mov_qn, ev_id))

                    events_out.append(
                        ScoreEvent(
                            event_id=ev_id,
                            kind=ev_kind,  # type: ignore[arg-type]
                            onset_in_measure_qn=onset_rt,
                            onset_in_movement_qn=RationalTime(onset_mov_qn),
                            duration_qn=RationalTime(ev_dur_qn),
                            notes=note_atoms,
                            grace_type=detected_grace,
                            grace_note_type=dur_type if is_grace else None,
                            tuplet_stack=[] if is_grace else local_tuplets,
                            beam_state=beam_state,
                            stem_direction=stem_dir,  # type: ignore[arg-type]
                            cross_staff_offset=staff_move_val,
                            articulations=chord_artics,
                            ornaments=chord_ornaments,
                            fermata=chord_fermata,  # type: ignore[arg-type]
                            arpeggiated=chord_arpeggio,
                            dynamic_context=pending_dynamic,
                            hairpins=pending_hairpins,
                            slur_ids=[s.slur_id for s in chord_slurs],
                            slurs=chord_slurs,
                            pedal_state=pending_pedal,  # type: ignore[arg-type]
                            pedal_markers=pending_pedal_markers,
                            staff_text=pending_staff_text,
                            external_harmony_labels=pending_ext_harmony,
                            harmony_labels=[h.raw_label for h in pending_ext_harmony],
                            witness_locators=[base_witness],
                        )
                    )
                    pending_dynamic = None
                    pending_hairpins = []
                    pending_pedal_markers = []
                    pending_ornaments = []
                    pending_fermata = "none"
                    pending_pedal = "none"
                    pending_staff_text = []
                    pending_ext_harmony = []
                    cursor_whole += ev_dur_whole

                # Close any open beam at measure boundary
                if beam_group_open and events_out and events_out[-1].beam_state in ("begin", "continue"):
                    events_out[-1] = events_out[-1].model_copy(update={"beam_state": "end"})

                # Flush any trailing <location>-offset Dynamic / Harmony / StaffText at end of voice
                flush_detached_annotations(cursor_whole)

                # Trailing barline pedal stop or hairpin stop
                if (pending_pedal == "up" or pending_pedal_markers or pending_hairpins) and events_out:
                    last_ev = events_out[-1]
                    upd: dict[str, Any] = {}
                    if pending_pedal == "up" and last_ev.pedal_state == "none":
                        upd["pedal_state"] = "up"
                    if pending_pedal_markers:
                        trailing_marks = [
                            pm_m.model_copy(update={"placement": "after"})
                            if pm_m.kind == "stop"
                            else pm_m
                            for pm_m in pending_pedal_markers
                        ]
                        upd["pedal_markers"] = list(last_ev.pedal_markers) + trailing_marks
                    if pending_hairpins:
                        upd["hairpins"] = list(last_ev.hairpins) + pending_hairpins
                    if upd:
                        events_out[-1] = last_ev.model_copy(update=upd)

                if events_out:
                    voices_out.append(VoiceStream(voice_id=voice_id, events=events_out))

            part_staves_bucket[part_id].append(
                StaffMeasure(
                    staff_number=local_staff_num,
                    clef=current_clef,
                    voices=voices_out,
                    timed_annotations=staff_timed_annotations,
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
                system_texts=system_texts,
                barline_right=barline_right,
                part_measures=[
                    PartMeasure(part_id=p.part_id, staves=part_staves_bucket[p.part_id])
                    for p in parts
                ],
            )
        )
        cumulative_mov_qn += act_dur_qn

    # Link OttavaSpan start_event_id and end_event_id deterministically
    ottava_spans_out: list[OttavaSpan] = []
    for g_staff_id, raw_list in sorted(raw_ottava_by_gstaff.items()):
        timeline = staff_pitched_timeline[g_staff_id]
        for sp_dict in raw_list:
            st_mov = sp_dict["start_movement_onset_qn"].as_fraction()
            en_mov = sp_dict["end_movement_onset_qn"].as_fraction()
            sp_dict["start_event_id"] = _find_nearest_event_id_at_or_before(
                timeline, st_mov, at_or_after=True
            )
            sp_dict["end_event_id"] = _find_nearest_event_id_at_or_before(
                timeline, en_mov, at_or_after=False
            )
            ottava_spans_out.append(OttavaSpan.model_validate(sp_dict))

    # Resolve tie_target_note_id across consecutive tied notes of identical sounding pitch per (part, staff)
    measures_out = _link_tied_note_ids(measures_out)

    if df_nr is not None and not df_nr.empty:
        ms3_note_check_counter = int(df_nr["midi"].notna().sum())
        if parsed_pitched_note_counter != ms3_note_check_counter:
            issues.append(
                ConversionIssue(
                    code="MS3_NOTE_COUNT_MISMATCH",
                    severity="musicological_critical",
                    loss_classification="musicological_critical_loss",
                    stage="parse",
                    element_tag="Note",
                    message=(
                        f"Parsed {parsed_pitched_note_counter} pitched notes from XML vs "
                        f"{ms3_note_check_counter} reported by ms3."
                    ),
                )
            )

    repeat_issue_count = sum(
        1
        for iss in issues
        if any(
            tok in iss.code.lower() or tok in iss.element_tag.lower()
            for tok in ("repeat", "volta", "jump", "marker", "coda", "segno", "dacapo", "dalsegno")
        )
    )
    diagnostics = ConversionDiagnostics(
        source_format="mscx",
        source_file_sha256=source_sha256,
        repeat_inspection_completed=True,
        inspected_movement_ids=[movement_id],
        active_repeat_volta_jump_count=repeat_issue_count,
        issues=issues,
        layout_pagination_tag_counts=dict(sorted(pagination_counts.items())),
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
                ottava_spans=ottava_spans_out,
                slur_spans=slur_spans_out,
                hairpin_spans=hairpin_spans_out,
                pedal_spans=pedal_spans_out,
            )
        ],
        diagnostics=diagnostics,
    )


def _link_tied_note_ids(measures: list[Measure]) -> list[Measure]:
    """Populate tie_target_note_id linking each tie='start'|'continue' NoteAtom to its successor."""
    # Map (part_id, staff_number, midi_number) -> pending (m_idx, pm_idx, st_idx, vc_idx, ev_idx, n_idx)
    open_ties: dict[tuple[str, int, int], tuple[int, int, int, int, int, int]] = {}
    # Work on mutable nested list structure for updates, then re-wrap cleanly
    mut_measures = [m.model_dump() for m in measures]

    for m_i, m_d in enumerate(mut_measures):
        for pm_i, pm_d in enumerate(m_d["part_measures"]):
            pid = pm_d["part_id"]
            for st_i, st_d in enumerate(pm_d["staves"]):
                s_num = st_d["staff_number"]
                for vc_i, vc_d in enumerate(st_d["voices"]):
                    for ev_i, ev_d in enumerate(vc_d["events"]):
                        for n_i, n_d in enumerate(ev_d["notes"]):
                            sp = PitchSpec.model_validate(n_d["sounding_pitch"])
                            key = (pid, s_num, sp.midi_number)
                            t_state = n_d["tie"]
                            if t_state in ("stop", "continue") and key in open_ties:
                                pm0, ppm0, pst0, pvc0, pev0, pn0 = open_ties.pop(key)
                                prev_note = mut_measures[pm0]["part_measures"][ppm0]["staves"][
                                    pst0
                                ]["voices"][pvc0]["events"][pev0]["notes"][pn0]
                                prev_note["tie_target_note_id"] = n_d["note_id"]
                            if t_state in ("start", "continue"):
                                open_ties[key] = (m_i, pm_i, st_i, vc_i, ev_i, n_i)

    return [Measure.model_validate(m_d) for m_d in mut_measures]
