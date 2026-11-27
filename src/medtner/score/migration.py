"""Deterministic schema migration for CanonicalScore (v1.0.0 -> v1.1.0) preserving stable IDs."""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import Any

from medtner import CANONICAL_SCORE_SCHEMA_VERSION
from medtner.score.models import (
    CanonicalScore,
    EditionWitnessLocator,
    PitchSpec,
    RationalTime,
    make_stable_event_id,
    make_stable_note_id,
)


@dataclass(frozen=True)
class MigrationReport:
    """Audit record of migrating a CanonicalScore payload to v1.1.0."""

    from_version: str
    to_version: str
    events_migrated: int
    notes_migrated: int
    legacy_to_stable_event_ids: dict[str, str]
    slur_spans_reconstructed: int
    hairpin_spans_reconstructed: int


def migrate_canonical_score_payload(
    raw_payload: dict[str, Any],
    *,
    external_corpus_source: str = "legacy_pre_v1_2",
) -> tuple[CanonicalScore, MigrationReport]:
    """Migrate a v1.0.0, v1.1.0 (pre/post hardening), or v1.2.0 CanonicalScore dictionary to v1.2.0."""
    payload = copy.deepcopy(raw_payload)
    from_version = str(payload.get("schema_version") or "1.0.0")
    if from_version not in ("1.0.0", "1.1.0", "1.2.0"):
        raise ValueError(f"Unsupported CanonicalScore schema_version for migration: {from_version!r}")

    payload["schema_version"] = CANONICAL_SCORE_SCHEMA_VERSION
    edition_id = str(payload["edition_id"])
    score_version_id = str(payload["score_version_id"])
    source_sha = payload.get("source_file_sha256")

    legacy_to_stable: dict[str, str] = {}
    events_migrated = 0
    notes_migrated = 0
    total_slur_spans = 0
    total_hairpin_spans = 0

    for mov in payload.get("movements", []):
        mov_id = str(mov["movement_id"])
        open_slurs: dict[tuple[str, int], tuple[str, int, str, int, Any, str]] = {}
        open_hairpins: dict[tuple[str, int, int], tuple[str, str, int, Any, str]] = {}
        reconstructed_slurs: list[dict[str, Any]] = list(mov.get("slur_spans") or [])
        reconstructed_hairpins: list[dict[str, Any]] = list(mov.get("hairpin_spans") or [])
        has_existing_slur_spans = len(reconstructed_slurs) > 0
        has_existing_hp_spans = len(reconstructed_hairpins) > 0
        slur_seq = 0
        hp_seq = 0

        for measure in mov.get("measures", []):
            mc = int(measure["measure_mc"])
            mn = str(measure["measure_printed"])

            for pm in measure.get("part_measures", []):
                pid = str(pm["part_id"])
                for st in pm.get("staves", []):
                    s_num = int(st["staff_number"])
                    for vc in st.get("voices", []):
                        vid = str(vc["voice_id"])
                        onset_ord_counter: Counter[tuple[int, int, str]] = Counter()

                        for ev in vc.get("events", []):
                            events_migrated += 1
                            old_ev_id = str(ev["event_id"])
                            onset_rt = RationalTime.model_validate(ev["onset_in_measure_qn"])
                            kind = str(ev["kind"])
                            ord_key = (onset_rt.num, onset_rt.den, kind)
                            ord_idx = onset_ord_counter[ord_key]
                            onset_ord_counter[ord_key] += 1

                            if old_ev_id.startswith("ev."):
                                stable_ev_id = old_ev_id
                            else:
                                stable_ev_id = make_stable_event_id(
                                    movement_id=mov_id,
                                    part_id=pid,
                                    staff_number=s_num,
                                    voice_id=vid,
                                    measure_mc=mc,
                                    onset_qn=onset_rt,
                                    kind=kind,
                                    ordinal_at_onset=ord_idx,
                                )
                            legacy_to_stable[old_ev_id] = stable_ev_id
                            ev["event_id"] = stable_ev_id

                            # Upgrade witness_locators with missing v1.1 fields
                            locs = ev.get("witness_locators") or []
                            upgraded_locs: list[dict[str, Any]] = []
                            for loc in locs:
                                loc_copy = dict(loc)
                                loc_copy.setdefault("edition_id", edition_id)
                                loc_copy.setdefault("score_version_id", score_version_id)
                                if loc_copy.get("source_file_sha256") is None and source_sha:
                                    loc_copy["source_file_sha256"] = source_sha
                                if loc_copy.get("part_id") is None:
                                    loc_copy["part_id"] = pid
                                if loc_copy.get("staff_number") is None:
                                    loc_copy["staff_number"] = s_num
                                if loc_copy.get("voice_id") is None:
                                    loc_copy["voice_id"] = vid
                                if loc_copy.get("source_onset_in_measure_qn") is None:
                                    loc_copy["source_onset_in_measure_qn"] = onset_rt.model_dump()
                                upgraded_locs.append(loc_copy)
                            ev["witness_locators"] = upgraded_locs
                            base_loc = upgraded_locs[0] if upgraded_locs else None

                            # Upgrade NoteAtoms with stable note_id, staff_notated_pitch, and note_locator
                            for n_idx, note in enumerate(ev.get("notes", [])):
                                notes_migrated += 1
                                wp = PitchSpec.model_validate(note["written_pitch"])
                                note.setdefault("ottava_shift_octaves", 0)
                                if note.get("staff_notated_pitch") is None:
                                    shift_oct = int(note["ottava_shift_octaves"])
                                    snp = wp.transpose(
                                        diatonic_steps=-7 * shift_oct,
                                        chromatic_semitones=-12 * shift_oct,
                                    )
                                    note["staff_notated_pitch"] = snp.model_dump()
                                if not note.get("note_id"):
                                    note["note_id"] = make_stable_note_id(stable_ev_id, n_idx, wp)
                                if note.get("note_locator") is None and base_loc is not None:
                                    n_loc = dict(base_loc)
                                    n_loc["note_index_in_chord"] = n_idx
                                    note["note_locator"] = EditionWitnessLocator.model_validate(
                                        n_loc
                                    ).model_dump(mode="json")

                            # Migrate legacy harmony_labels into external_harmony_labels
                            raw_hl = ev.get("harmony_labels") or []
                            if raw_hl and not ev.get("external_harmony_labels"):
                                ev["external_harmony_labels"] = [
                                    {
                                        "corpus_source": external_corpus_source,
                                        "raw_label": str(lbl),
                                        "is_project_functional_interpretation": False,
                                    }
                                    for lbl in raw_hl
                                ]

                            # Reconstruct slur_spans & hairpin_spans if migrating from v1.0/pre-span payload
                            if not has_existing_slur_spans:
                                for sl in ev.get("slurs") or []:
                                    s_num_slot = int(sl.get("number", 1))
                                    b_type = sl.get("boundary")
                                    if b_type == "start":
                                        open_slurs[(pid, s_num_slot)] = (
                                            str(sl.get("slur_id", f"SL_{slur_seq + 1}")),
                                            s_num,
                                            vid,
                                            mc,
                                            onset_rt.model_dump(),
                                            stable_ev_id,
                                        )
                                    elif b_type == "stop" and (pid, s_num_slot) in open_slurs:
                                        sid, st_s, st_v, st_mc, st_on, st_ev = open_slurs.pop(
                                            (pid, s_num_slot)
                                        )
                                        slur_seq += 1
                                        reconstructed_slurs.append(
                                            {
                                                "slur_id": f"{sid}.{slur_seq}",
                                                "part_id": pid,
                                                "start_staff": st_s,
                                                "start_voice": st_v,
                                                "start_measure_mc": st_mc,
                                                "start_onset_qn": st_on,
                                                "start_event_id": st_ev,
                                                "end_staff": s_num,
                                                "end_voice": vid,
                                                "end_measure_mc": mc,
                                                "end_onset_qn": onset_rt.model_dump(),
                                                "end_event_id": stable_ev_id,
                                            }
                                        )

                            if not has_existing_hp_spans:
                                for hp in ev.get("hairpins") or []:
                                    hp_num = int(hp.get("number", 1))
                                    hp_kind = str(hp.get("kind"))
                                    if hp_kind in ("crescendo", "diminuendo"):
                                        hp_seq += 1
                                        open_hairpins[(pid, s_num, hp_num)] = (
                                            f"hp.{mov_id}.{pid}.s{s_num}.{hp_seq}",
                                            hp_kind,
                                            mc,
                                            onset_rt.model_dump(),
                                            stable_ev_id,
                                        )
                                    elif hp_kind == "stop" and (pid, s_num, hp_num) in open_hairpins:
                                        sp_id, k_orig, st_mc, st_on, st_ev = open_hairpins.pop(
                                            (pid, s_num, hp_num)
                                        )
                                        reconstructed_hairpins.append(
                                            {
                                                "span_id": sp_id,
                                                "part_id": pid,
                                                "staff_number": s_num,
                                                "kind": k_orig,
                                                "start_measure_mc": st_mc,
                                                "start_onset_qn": st_on,
                                                "start_event_id": st_ev,
                                                "end_measure_mc": mc,
                                                "end_onset_qn": onset_rt.model_dump(),
                                                "end_event_id": stable_ev_id,
                                            }
                                        )

        # Remap any existing span event_ids through legacy_to_stable
        for span_list_key in ("ottava_spans", "slur_spans", "hairpin_spans", "pedal_spans"):
            if span_list_key == "slur_spans" and not has_existing_slur_spans:
                mov["slur_spans"] = reconstructed_slurs
                total_slur_spans += len(reconstructed_slurs)
            elif span_list_key == "hairpin_spans" and not has_existing_hp_spans:
                mov["hairpin_spans"] = reconstructed_hairpins
                total_hairpin_spans += len(reconstructed_hairpins)
            for sp in mov.get(span_list_key) or []:
                if sp.get("start_event_id") in legacy_to_stable:
                    sp["start_event_id"] = legacy_to_stable[sp["start_event_id"]]
                if sp.get("end_event_id") in legacy_to_stable:
                    sp["end_event_id"] = legacy_to_stable[sp["end_event_id"]]

    migrated = CanonicalScore.model_validate(payload)
    report = MigrationReport(
        from_version=from_version,
        to_version=CANONICAL_SCORE_SCHEMA_VERSION,
        events_migrated=events_migrated,
        notes_migrated=notes_migrated,
        legacy_to_stable_event_ids=legacy_to_stable,
        slur_spans_reconstructed=total_slur_spans,
        hairpin_spans_reconstructed=total_hairpin_spans,
    )
    return migrated, report
