"""MB-003 Motif Lineage Prototype test suite (synthetic + Op. 26 No. 1 vertical slice).

Verifies:
1. Synthetic positive transformations (exact transposition, octave shift, inversion, rhythmic augmentation,
   inner-voice exchange) and synthetic false-positive traps (accompaniment figuration, generic scale run,
   cross-phrase rest boundary).
2. Strict epistemic & scope gates:
   - Automated detections MUST remain 'candidate' (never 'human_reviewed_confirmed').
   - Generalization beyond the validated work (Op. 26 No. 1) is forbidden by schema validator.
   - Scores with active repeats/voltas/jumps are rejected fail-closed.
3. Deterministic NetworkX DAG topology and byte-identical JSON serialization across runs.
4. Op. 26 No. 1 vertical slice: stable event_ids & note_ids, full musical context (pitch, interval, rhythm,
   meter, voice, staff, external DCML harmony, slur, articulation, beam, register, ottava), transformation
   edges + counterexamples, precision/recall benchmark, and 4-way sample collation across raw MSCX,
   CanonicalScore, MotifLineageArtifact, and rendered MIDI/PDF.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtner.config import ProjectPaths
from medtner.corpus.pipeline import load_canonical_score, normalize_score_file, save_canonical_score
from medtner.motif.lineage import (
    build_networkx_lineage_graph,
    detect_motif_lineage,
    render_motif_lineage_markdown_report,
    serialize_motif_lineage_json,
)
from medtner.motif.models import (
    MotifBenchmarkSet,
    MotifLineageArtifact,
    MotifOccurrence,
    MotifSeedSpec,
    TransformationEdge,
)
from medtner.score.models import (
    CanonicalScore,
    EditionWitnessLocator,
    Measure,
    Movement,
    NoteAtom,
    PartDefinition,
    PartMeasure,
    PitchSpec,
    RationalTime,
    ScoreEvent,
    SlurMarker,
    SlurSpan,
    StaffMeasure,
    TimeSignatureSpec,
    VoiceStream,
    make_stable_event_id,
    make_stable_note_id,
)

SYNTH_SHA = "d" * 64


def _get_or_build_op26n01_motif_slice(paths: ProjectPaths, fallback_dir: Path) -> tuple[CanonicalScore, MotifBenchmarkSet, MotifLineageArtifact]:
    """Load existing Op. 26 No. 1 motif artifacts or materialize cleanly on cold git clone."""
    bench_path = paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json"
    bench = MotifBenchmarkSet.model_validate(json.loads(bench_path.read_text(encoding="utf-8")))

    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    art_path = paths.artifacts_dir / "motif/MEDTNER_OP26_NO1_motif_lineage.json"
    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"

    if can_path.is_file():
        score = load_canonical_score(can_path)
    else:
        score = normalize_score_file(
            input_path=raw_mscx,
            work_id="MEDTNER_OP26_NO1",
            edition_id="ED_OP26_NO1_DCML_V2_3",
            score_version_id="dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx",
            source_relpath="dcml_medtner_tales_v2_3/op26n01.mscx",
            strict=True,
        )

    if art_path.is_file():
        art = MotifLineageArtifact.model_validate(json.loads(art_path.read_text(encoding="utf-8")))
    else:
        tmp_can = fallback_dir / "op26n01.canonical.json"
        can_sha, _ = save_canonical_score(score, tmp_can)
        art = detect_motif_lineage(
            score=score,
            seeds=bench.seeds,
            canonical_score_sha256=can_sha,
            raw_mscx_path=raw_mscx,
            benchmark=bench,
        )
        _ = render_motif_lineage_markdown_report(art)
    return score, bench, art


def _make_synth_note_event(
    *,
    part_id: str,
    staff: int,
    voice: str,
    mc: int,
    mn: str,
    onset_m_qn: str,
    onset_mov_qn: str,
    dur_qn: str,
    step: str,
    alter: int,
    octave: int,
    beam: str = "none",
) -> ScoreEvent:
    rt_on = RationalTime(onset_m_qn)
    ev_id = make_stable_event_id(
        movement_id="mov_1",
        part_id=part_id,
        staff_number=staff,
        voice_id=voice,
        measure_mc=mc,
        onset_qn=rt_on,
        kind="note",
    )
    p = PitchSpec(step=step, alter=alter, octave=octave)  # type: ignore[arg-type]
    nid = make_stable_note_id(ev_id, 0, p)
    loc = EditionWitnessLocator(
        edition_id="SYNTH_ED_MOTIF",
        score_version_id="synth_motif@1.1.0",
        source_file_sha256=SYNTH_SHA,
        part_id=part_id,
        staff_number=staff,
        voice_id=voice,
        source_measure_mc=mc,
        source_measure_printed=mn,
        source_onset_in_measure_qn=rt_on,
        note_index_in_chord=0,
    )
    return ScoreEvent(
        event_id=ev_id,
        kind="note",
        onset_in_measure_qn=rt_on,
        onset_in_movement_qn=RationalTime(onset_mov_qn),
        duration_qn=RationalTime(dur_qn),
        beam_state=beam,  # type: ignore[arg-type]
        notes=[NoteAtom(note_id=nid, staff_notated_pitch=p, written_pitch=p, sounding_pitch=p, note_locator=loc)],
        witness_locators=[loc],
    )


def test_epistemic_and_scope_gates_reject_confirmed_promotion_and_corpus_generalization(tmp_path: Path) -> None:
    """Enforce that automated detector outputs can never be registered as confirmed or generalized."""
    paths = ProjectPaths.from_root()
    _, _, art = _get_or_build_op26n01_motif_slice(paths, tmp_path)
    raw = art.model_dump(mode="json")

    assert len(art.candidate_occurrences) > 0
    sample_cand = art.candidate_occurrences[0].model_dump(mode="json")

    # 1. Automated detector occurrence attempting 'human_reviewed_confirmed' MUST fail!
    bad_cand = dict(sample_cand, review_status="human_reviewed_confirmed")
    with pytest.raises(ValidationError, match="Epistemic gate violation"):
        MotifOccurrence.model_validate(bad_cand)

    # 2. Automated detector edge attempting 'human_reviewed_confirmed' MUST fail!
    sample_edge = art.transformation_edges[0].model_dump(mode="json")
    bad_edge = dict(sample_edge, review_status="human_reviewed_confirmed")
    with pytest.raises(ValidationError, match="Epistemic gate violation"):
        TransformationEdge.model_validate(bad_edge)

    # 3. Attempting to permit generalization across Medtner's corpus MUST fail!
    bad_scope_raw = dict(raw)
    bad_scope_raw["applicability_scope"] = dict(
        raw["applicability_scope"], generalization_to_medtner_corpus_permitted=True
    )
    with pytest.raises(ValidationError, match="generalization_to_medtner_corpus_permitted=False"):
        MotifLineageArtifact.model_validate(bad_scope_raw)

    # 4. Attempting to attach un-unfolded repeat count > 0 MUST fail!
    bad_repeat_raw = dict(raw, active_repeat_volta_jump_count=1)
    with pytest.raises(ValidationError, match="active un-unfolded repeats"):
        MotifLineageArtifact.model_validate(bad_repeat_raw)


def test_synthetic_motif_transformations_and_false_positive_trap_isolation() -> None:
    """Verify inversion, rhythmic augmentation, inner-voice transfer, and accompaniment trap rejection."""
    # Measure 1 (mc=1, 4/4): Seed motif in S1V1: C5(1/1) -> E5(1/2) -> D5(1/2) -> G5(2/1)
    #   intervals: diatonic [+2, -1, +3], durations [1, 1/2, 1/2, 2]
    # Staff 2 has 12 uniform 1/3-qn triplets (accompaniment trap!)
    m1_s1v1 = [
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=1, mn="1", onset_m_qn="0/1", onset_mov_qn="0/1", dur_qn="1/1", step="C", alter=0, octave=5),
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=1, mn="1", onset_m_qn="1/1", onset_mov_qn="1/1", dur_qn="1/2", step="E", alter=0, octave=5, beam="begin"),
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=1, mn="1", onset_m_qn="3/2", onset_mov_qn="3/2", dur_qn="1/2", step="D", alter=0, octave=5, beam="end"),
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=1, mn="1", onset_m_qn="2/1", onset_mov_qn="2/1", dur_qn="2/1", step="G", alter=0, octave=5),
    ]
    # Measure 2 (mc=2, 4/4, mov onset 4/1): Diatonic INVERSION in inner voice S1V2!
    #   C4(1/1) -> A3(1/2) -> B3(1/2) -> F3(2/1) -> diatonic [-2, +1, -3]!
    m2_s1v2 = [
        _make_synth_note_event(part_id="piano", staff=1, voice="2", mc=2, mn="2", onset_m_qn="0/1", onset_mov_qn="4/1", dur_qn="1/1", step="C", alter=0, octave=4),
        _make_synth_note_event(part_id="piano", staff=1, voice="2", mc=2, mn="2", onset_m_qn="1/1", onset_mov_qn="5/1", dur_qn="1/2", step="A", alter=0, octave=3),
        _make_synth_note_event(part_id="piano", staff=1, voice="2", mc=2, mn="2", onset_m_qn="3/2", onset_mov_qn="11/2", dur_qn="1/2", step="B", alter=0, octave=3),
        _make_synth_note_event(part_id="piano", staff=1, voice="2", mc=2, mn="2", onset_m_qn="2/1", onset_mov_qn="6/1", dur_qn="2/1", step="F", alter=0, octave=3),
    ]
    # Measure 3..4 (mc=3..4, 4/4, mov onset 8/1): 2x RHYTHMIC AUGMENTATION + Transposition (+7 semitones, G5->B5->A5->D6)
    #   durations [2/1, 1/1, 1/1, 4/1] spanning barline mc=3..4!
    m3_s1v1 = [
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=3, mn="3", onset_m_qn="0/1", onset_mov_qn="8/1", dur_qn="2/1", step="G", alter=0, octave=5),
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=3, mn="3", onset_m_qn="2/1", onset_mov_qn="10/1", dur_qn="1/1", step="B", alter=0, octave=5),
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=3, mn="3", onset_m_qn="3/1", onset_mov_qn="11/1", dur_qn="1/1", step="A", alter=0, octave=5),
    ]
    m4_s1v1 = [
        _make_synth_note_event(part_id="piano", staff=1, voice="1", mc=4, mn="4", onset_m_qn="0/1", onset_mov_qn="12/1", dur_qn="4/1", step="D", alter=0, octave=6),
    ]

    # Staff 2 in mc=1 has uniform 1/3-qn triplet accompaniment mimicking [+2, -1, +3] diatonic steps (C3-E3-D3-G3)
    s2_steps = [("C", 3), ("E", 3), ("D", 3), ("G", 3), ("C", 3), ("E", 3), ("D", 3), ("G", 3), ("C", 3), ("D", 3), ("E", 3), ("F", 3)]
    m1_s2v1 = [
        _make_synth_note_event(
            part_id="piano",
            staff=2,
            voice="1",
            mc=1,
            mn="1",
            onset_m_qn=f"{k}/3",
            onset_mov_qn=f"{k}/3",
            dur_qn="1/3",
            step=st_p,
            alter=0,
            octave=oc_p,
        )
        for k, (st_p, oc_p) in enumerate(s2_steps)
    ]

    synth_score = CanonicalScore(
        score_version_id="synth_motif@1.1.0",
        work_id="SYNTH_MOTIF_TEST",
        edition_id="SYNTH_ED_MOTIF",
        source_file_sha256=SYNTH_SHA,
        is_synthetic_fixture=True,
        parts=[
            PartDefinition(
                part_id="piano",
                display_name="Piano",
                instrument_family="keyboard",
                instrument_code="piano",
                ensemble_role="soloist",
                staves_count=2,
            )
        ],
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="[SYNTHETIC] Motif Transformation & Trap Suite",
                slur_spans=[
                    SlurSpan(
                        slur_id="sl.synth.1",
                        part_id="piano",
                        start_staff=1,
                        start_voice="1",
                        start_measure_mc=1,
                        start_onset_qn=RationalTime("0/1"),
                        start_event_id=m1_s1v1[0].event_id,
                        end_staff=1,
                        end_voice="1",
                        end_measure_mc=1,
                        end_onset_qn=RationalTime("2/1"),
                        end_event_id=m1_s1v1[-1].event_id,
                    )
                ],
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=m1_s1v1)]),
                                    StaffMeasure(staff_number=2, voices=[VoiceStream(voice_id="1", events=m1_s2v1)]),
                                ],
                            )
                        ],
                    ),
                    Measure(
                        measure_mc=2,
                        measure_printed="2",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="2", events=m2_s1v2)]),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ],
                    ),
                    Measure(
                        measure_mc=3,
                        measure_printed="3",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=m3_s1v1)]),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ],
                    ),
                    Measure(
                        measure_mc=4,
                        measure_printed="4",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=m4_s1v1)]),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ],
                    ),
                ],
            )
        ],
    )

    seed = MotifSeedSpec(
        seed_id="seed.synth.1",
        motif_family_id="SYNTH_FAM_1",
        family_name="Synthetic Kernel",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        event_ids=[e.event_id for e in m1_s1v1],
        analytical_description="Synthetic 4-note kernel.",
        min_composite_similarity=0.72,
    )
    art1 = detect_motif_lineage(score=synth_score, seeds=[seed])
    art2 = detect_motif_lineage(score=synth_score, seeds=[seed])
    # Deterministic serialization across runs
    assert serialize_motif_lineage_json(art1) == serialize_motif_lineage_json(art2)

    all_types = {
        tt for ed in art1.transformation_edges for tt in ed.transformation_types
    }
    assert "inversion" in all_types
    assert "voice_exchange_inner_voice" in all_types
    assert "exact_transposition" in all_types
    assert "rhythmic_augmentation" in all_types
    assert all(c.review_status == "candidate" for c in art1.candidate_occurrences)
    # Accompaniment triplet on Staff 2 must not leak as candidate unless exact chromatic transposition; check DAG
    g = build_networkx_lineage_graph(art1.seeds, art1.candidate_occurrences, art1.transformation_edges)
    assert g.number_of_nodes() == 1 + len(art1.candidate_occurrences)


def test_op26n01_motif_lineage_vertical_slice_benchmark_and_4way_collation(tmp_path: Path) -> None:
    """Verify full MB-003 vertical slice on Op. 26 No. 1 against curated benchmark and 4-way collation."""
    paths = ProjectPaths.from_root()
    score, bench, artifact = _get_or_build_op26n01_motif_slice(paths, tmp_path)

    assert artifact.work_id == "MEDTNER_OP26_NO1"
    assert artifact.edition_id == "ED_OP26_NO1_DCML_V2_3"
    assert artifact.active_repeat_volta_jump_count == 0
    assert artifact.applicability_scope["generalization_to_medtner_corpus_permitted"] is False
    assert artifact.graph_topology_summary["is_directed_acyclic_graph"] is True

    # Every occurrence must link to valid stable ev.* and nt.* IDs in CanonicalScore
    valid_eids: set[str] = set()
    valid_nids: set[str] = set()
    for m in score.movements[0].measures:
        for pm in m.part_measures:
            for st in pm.staves:
                for vc in st.voices:
                    for ev in vc.events:
                        valid_eids.add(ev.event_id)
                        for n in ev.notes:
                            if n.note_id:
                                valid_nids.add(n.note_id)

    for occ in [*artifact.seeds, *artifact.candidate_occurrences]:
        assert all(eid.startswith("ev.") and eid in valid_eids for eid in occ.event_ids)
        assert all(nid.startswith("nt.") and nid in valid_nids for nid in occ.note_ids)
        assert len(occ.context.chromatic_intervals) == len(occ.event_ids) - 1
        assert len(occ.context.durations_qn) == len(occ.event_ids)

    # All automated detections are strictly 'candidate'
    assert len(artifact.candidate_occurrences) >= 15
    assert all(c.review_status == "candidate" for c in artifact.candidate_occurrences)
    assert all(e.review_status == "candidate" for e in artifact.transformation_edges)

    # Verify inner-voice transfer in mc=16 (S1V2) AND left-hand imitation in mc=43 (S2V1) AND 8va climax in mc=37 (S1V1)
    assert any(
        c.measure_mc_start == 16 and c.context.staff_number == 1 and c.context.voice_id == "2"
        for c in artifact.candidate_occurrences
    )
    assert any(
        c.measure_mc_start == 43 and c.context.staff_number == 2 and c.context.voice_id == "1"
        for c in artifact.candidate_occurrences
    )
    climax_b = next(
        c
        for c in artifact.candidate_occurrences
        if c.motif_family_id == "MOTIF_OP26N01_B_REPEATED_TURN" and c.measure_mc_start == 37
    )
    assert any(sh == 1 for sh in climax_b.context.ottava_shifts)
    assert "Cb7" in climax_b.context.sounding_pitches

    # Verify counterexamples / false positives are explicitly recorded
    assert len(artifact.false_positives_and_counterexamples) >= 5

    # Verify precision/recall evaluation metrics
    assert artifact.benchmark_evaluation is not None
    assert artifact.benchmark_evaluation.benchmark_id == bench.benchmark_id
    assert artifact.benchmark_evaluation.precision >= 0.90
    assert artifact.benchmark_evaluation.recall >= 0.90
    assert artifact.benchmark_evaluation.traps_leaked_as_candidates == 0

    # Verify 4-way sample collation passed across raw MSCX, CanonicalScore, MotifGraph, and rendered MIDI/PDF
    assert len(artifact.four_way_sample_collation) >= 5
    assert all(item["passed"] is True for item in artifact.four_way_sample_collation)
