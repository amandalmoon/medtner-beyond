"""MB-035A & MB-035B core verification suite (clean-checkout reproducible)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.models import (
    AnalyticalNode,
    CreativeExplorationHypothesis,
    InterpretiveReading,
    LayerRelationEdge,
    MultiLayerAnalysisGraph,
    PassExecutionRecord,
    ScoreCoordinateSpan,
    WorkAnalysisBundle,
)
from medtner.analysis.motif_discovery import discover_and_trace_motifs, discover_seedless_motifs
from medtner.analysis.passes import (
    export_annotated_movements_to_musicxml,
    export_annotated_musicxml,
    load_reference_analysis_annotation,
    render_holistic_analysis_markdown,
    run_mb035b_bounded_holistic_analysis,
    verify_work_analysis_bundle_integrity,
)
from medtner.config import ProjectPaths
from medtner.corpus.pipeline import (
    load_canonical_score_with_provenance,
    normalize_score_file,
    save_canonical_score,
)
from medtner.motif.fingerprints import extract_voice_note_streams
from medtner.motif.lineage import detect_motif_lineage, render_motif_lineage_markdown_report
from medtner.motif.models import MotifBenchmarkSet, MotifSeedSpec
from medtner.score.inventory import extract_canonical_feature_inventory, validate_musicxml_4_0_xsd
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
from medtner.score.musicxml_io import (
    export_canonical_movements_to_musicxml,
    export_canonical_to_musicxml,
    parse_musicxml_movements_to_canonical,
)
from medtner.score.roundtrip import compare_canonical_scores

SYNTH_SHA = "a" * 64
EXPECTED_OP26_V1_2_SHA256 = "cb782601f823ebe5f1d24108795dafc048bb521fcc29447f905915f15c0d2112"


def ensure_op26n01_v1_2_canonical(
    paths: ProjectPaths, tmp_path: Path
) -> tuple[CanonicalScore, str, str]:
    """Load v1.2.0 Op. 26 No. 1 CanonicalScore or normalize deterministically from raw MSCX on clean checkout."""
    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    if can_path.is_file():
        score, f_sha, sem_dig, migrated = load_canonical_score_with_provenance(can_path)
        if not migrated:
            return score, f_sha, sem_dig

    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    score = normalize_score_file(
        input_path=raw_mscx,
        work_id="MEDTNER_OP26_NO1",
        edition_id="ED_OP26_NO1_DCML_V2_3",
        score_version_id="dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx",
        source_relpath="dcml_medtner_tales_v2_3/op26n01.mscx",
        strict=True,
    )
    tmp_can = tmp_path / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    f_sha, _ = save_canonical_score(score, tmp_can, paths=paths)
    _, _, sem_dig, _ = load_canonical_score_with_provenance(tmp_can)
    return score, f_sha, sem_dig


def _make_ev(
    mov_id: str,
    staff: int,
    voice: str,
    mc: int,
    onset_m: str,
    onset_mov: str,
    dur: str,
    step: str,
    alter: int,
    octave: int,
    part_id: str = "piano",
) -> ScoreEvent:
    rt_on = RationalTime(onset_m)
    ev_id = make_stable_event_id(
        movement_id=mov_id,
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
        edition_id="SYNTH_ED_MM",
        score_version_id="synth_mm@1.2.0",
        source_file_sha256=SYNTH_SHA,
        part_id=part_id,
        staff_number=staff,
        voice_id=voice,
        source_measure_mc=mc,
        source_measure_printed=str(mc),
        source_onset_in_measure_qn=rt_on,
        note_index_in_chord=0,
    )
    return ScoreEvent(
        event_id=ev_id,
        kind="note",
        onset_in_measure_qn=rt_on,
        onset_in_movement_qn=RationalTime(onset_mov),
        duration_qn=RationalTime(dur),
        notes=[
            NoteAtom(
                note_id=nid,
                staff_notated_pitch=p,
                written_pitch=p,
                sounding_pitch=p,
                note_locator=loc,
            )
        ],
        witness_locators=[loc],
    )


def _build_two_movement_synthetic_score() -> CanonicalScore:
    """Build a valid 2-movement score where mov_1 states a 4-note kernel and mov_2 recalls it transposed."""
    m1_evs = [
        _make_ev("mov_1", 1, "1", 1, "0/1", "0/1", "1/1", "C", 0, 5),
        _make_ev("mov_1", 1, "1", 1, "1/1", "1/1", "1/2", "E", -1, 5),
        _make_ev("mov_1", 1, "1", 1, "3/2", "3/2", "1/2", "D", 0, 5),
        _make_ev("mov_1", 1, "1", 1, "2/1", "2/1", "2/1", "G", 0, 4),
    ]
    m2_evs = [
        _make_ev("mov_2", 1, "1", 1, "0/1", "0/1", "1/1", "G", 0, 5),
        _make_ev("mov_2", 1, "1", 1, "1/1", "1/1", "1/2", "B", -1, 5),
        _make_ev("mov_2", 1, "1", 1, "3/2", "3/2", "1/2", "A", 0, 5),
        _make_ev("mov_2", 1, "1", 1, "2/1", "2/1", "2/1", "D", 0, 5),
    ]
    m2_evs[0] = m2_evs[0].model_copy(
        update={"slurs": [SlurMarker(slur_id="sl.m2.1", boundary="start", number=1)]}
    )
    m2_evs[-1] = m2_evs[-1].model_copy(
        update={"slurs": [SlurMarker(slur_id="sl.m2.1", boundary="stop", number=1)]}
    )

    return CanonicalScore(
        score_version_id="synth_mm@1.2.0",
        work_id="SYNTH_TWO_MOVEMENT_WORK",
        edition_id="SYNTH_ED_MM",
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
                title="I. Sostenuto",
                attacca_next=True,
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
                                    StaffMeasure(
                                        staff_number=1,
                                        voices=[VoiceStream(voice_id="1", events=m1_evs)],
                                    ),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ],
                    )
                ],
            ),
            Movement(
                movement_id="mov_2",
                movement_number=2,
                title="II. Allegro risoluto",
                attacca_next=False,
                slur_spans=[
                    SlurSpan(
                        slur_id="sl.m2.1",
                        part_id="piano",
                        start_staff=1,
                        start_voice="1",
                        start_measure_mc=1,
                        start_onset_qn=RationalTime("0/1"),
                        start_event_id=m2_evs[0].event_id,
                        end_staff=1,
                        end_voice="1",
                        end_measure_mc=1,
                        end_onset_qn=RationalTime("2/1"),
                        end_event_id=m2_evs[-1].event_id,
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
                                    StaffMeasure(
                                        staff_number=1,
                                        voices=[VoiceStream(voice_id="1", events=m2_evs)],
                                    ),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )


def test_multi_movement_catches_intentional_errors_in_movement_2_when_movement_1_is_valid() -> None:
    """Movement 1 is 100% clean; errors in Movement 2 MUST be caught everywhere."""
    base = _build_two_movement_synthetic_score()

    with pytest.raises(ValueError, match="prevent silent movement\\[0\\] truncation"):
        export_canonical_to_musicxml(base)
    with pytest.raises(ValueError, match="extract_movement_voice_note_streams"):
        extract_voice_note_streams(base)

    xml_pairs = export_canonical_movements_to_musicxml(base)
    assert [m_id for m_id, _ in xml_pairs] == ["mov_1", "mov_2"]
    for _, x_txt in xml_pairs:
        validate_musicxml_4_0_xsd(x_txt)
    reconstructed = parse_musicxml_movements_to_canonical([x for _, x in xml_pairs])
    rt_clean = compare_canonical_scores(base, reconstructed)
    rt_clean.assert_passed()
    assert rt_clean.summary_counts["measures_compared"] == 2
    assert rt_clean.summary_counts["original_noteheads"] == 8

    # Intentional pitch + slur corruption in Movement 2 ONLY
    mov2_bad_ev = _make_ev("mov_2", 1, "1", 1, "2/1", "2/1", "2/1", "F", 1, 5)
    mov2_evs_corrupted = [
        *reconstructed.movements[1].measures[0].part_measures[0].staves[0].voices[0].events[:3],
        mov2_bad_ev,
    ]
    bad_mov2_pitch = reconstructed.movements[1].model_copy(
        update={
            "slur_spans": [],
            "measures": [
                reconstructed.movements[1]
                .measures[0]
                .model_copy(
                    update={
                        "part_measures": [
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(
                                        staff_number=1,
                                        voices=[VoiceStream(voice_id="1", events=mov2_evs_corrupted)],
                                    ),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ]
                    }
                )
            ],
        }
    )
    score_bad_m2 = reconstructed.model_copy(
        update={"movements": [reconstructed.movements[0], bad_mov2_pitch]}
    )
    rt_bad_pitch = compare_canonical_scores(base, score_bad_m2)
    assert rt_bad_pitch.passed is False
    assert rt_bad_pitch.summary_counts["unexplained_pitch_changes"] >= 1
    assert rt_bad_pitch.summary_counts["slur_mismatches"] >= 1
    assert any(m.category.startswith("mov_2:") for m in rt_bad_pitch.mismatches)

    truncated_to_m1 = reconstructed.model_copy(update={"movements": [reconstructed.movements[0]]})
    rt_trunc = compare_canonical_scores(base, truncated_to_m1)
    assert rt_trunc.passed is False
    assert rt_trunc.summary_counts["measure_structure_mismatches"] >= 1

    inv_full = extract_canonical_feature_inventory(base)
    inv_trunc = extract_canonical_feature_inventory(truncated_to_m1)
    assert inv_full["movements"] == 2
    assert inv_full["total_noteheads"] == 8
    assert inv_trunc["total_noteheads"] == 4

    m1_seed_eids = [
        e.event_id
        for e in base.movements[0].measures[0].part_measures[0].staves[0].voices[0].events
    ]
    seed_m1 = MotifSeedSpec(
        seed_id="seed.mm.1",
        motif_family_id="CYCLIC_KERNEL",
        family_name="Cyclic Kernel",
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        event_ids=m1_seed_eids,
        analytical_description="Opening mov_1 kernel recalled in mov_2.",
    )
    art_mm = detect_motif_lineage(score=base, seeds=[seed_m1])
    assert art_mm.repeat_verification_status == "unknown"
    assert len(art_mm.candidate_occurrences) == 1
    assert art_mm.candidate_occurrences[0].context.movement_id == "mov_2"
    assert art_mm.transformation_edges[0].parameters.get("cross_movement_transfer") is True

    bad_seed_m2 = MotifSeedSpec(
        seed_id="seed.mm.bad_m2",
        motif_family_id="BAD_M2",
        family_name="Corrupted M2 Seed",
        movement_id="mov_2",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        event_ids=["ev.mov_2.nonexistent.1", "ev.mov_2.nonexistent.2", "ev.mov_2.nonexistent.3"],
        analytical_description="Intentional missing events in movement 2.",
    )
    with pytest.raises(ValueError, match="mov_2"):
        detect_motif_lineage(score=base, seeds=[bad_seed_m2])

    mm_bundle = run_mb035b_bounded_holistic_analysis(base, null_trials=20)
    assert mm_bundle.audit_summary["movements_surveyed"] == 2
    # Multi-movement annotated MusicXML refuses silent movement[0] truncation without movement_index
    with pytest.raises(ValueError, match="specify movement_index"):
        export_annotated_musicxml(base, mm_bundle)
    ann_pairs = export_annotated_movements_to_musicxml(base, mm_bundle)
    assert [m_id for m_id, _ in ann_pairs] == ["mov_1", "mov_2"]

    corrupted_survey = [r for r in mm_bundle.measure_voice_survey if r.movement_id == "mov_1"]
    mm_bundle_missing_m2 = mm_bundle.model_copy(update={"measure_voice_survey": corrupted_survey})
    with pytest.raises(ValueError, match="mov_2"):
        verify_work_analysis_bundle_integrity(mm_bundle_missing_m2, base)


def test_expressive_multigraph_and_transitive_dependency_invalidation() -> None:
    """Verify multi-parent, discontiguous, multi-movement/multi-work spans, and cycle-safe stale invalidation."""
    sp_m1 = ScoreCoordinateSpan(
        work_id="MEDTNER_OP26_NO1",
        edition_id="ED_OP26_NO1_DCML_V2_3",
        score_version_id="v2.3",
        movement_id="mov_1",
        measure_mc_start=2,
        measure_mc_end=43,
        measure_printed_start="1",
        measure_printed_end="42",
        event_ids=["ev.1", "ev.5"],
        is_discontiguous_event_set=True,
        discontiguous_measure_mcs=[2, 43],
    )
    sp_m2_other_work = ScoreCoordinateSpan(
        work_id="MEDTNER_OP60",
        edition_id="ED_OP60_COLLECTED_1962_VOL10",
        score_version_id="vol10",
        movement_id="mov_1",
        measure_mc_start=10,
        measure_mc_end=14,
        measure_printed_start="10",
        measure_printed_end="14",
    )
    n_root_a = AnalyticalNode(
        node_id="n.root.A",
        layer=2,
        domain="symbolic_events_voices_and_spans",
        label="Root A",
        analysis_status="observed",
        coordinate_spans=[sp_m1],
    )
    n_root_b = AnalyticalNode(
        node_id="n.root.B",
        layer=7,
        domain="form_phrase_and_expression_engines",
        label="Root B",
        analysis_status="observed",
        capability_basis="observable_proxy_only",
        coordinate_spans=[sp_m1],
    )
    n_mid = AnalyticalNode(
        node_id="n.mid",
        layer=5,
        domain="motif_discovery_and_lineage",
        label="Multi-Parent Cross-Work Node",
        analysis_status="hypothesis",
        coordinate_spans=[sp_m1, sp_m2_other_work],
        parent_node_ids=["n.root.A", "n.root.B"],
    )
    n_leaf = AnalyticalNode(
        node_id="n.leaf",
        layer=9,
        domain="motif_discovery_and_lineage",
        label="Downstream Synthesis",
        analysis_status="hypothesis",
        coordinate_spans=[sp_m1],
        depends_on_node_ids=["n.mid"],
    )
    graph = MultiLayerAnalysisGraph(
        nodes=[n_root_a, n_root_b, n_mid, n_leaf],
        edges=[
            LayerRelationEdge(
                edge_id="e.1",
                source_node_id="n.root.A",
                target_node_id="n.mid",
                direction="bottom_up_aggregation",
                relation_type="feeds_into",
                rationale="Test link.",
            )
        ],
    )
    assert n_mid.covered_work_ids == ["MEDTNER_OP26_NO1", "MEDTNER_OP60"]
    assert graph.find_impacted_dependents({"n.root.A"}) == ["n.leaf", "n.mid"]


def test_honesty_and_epistemic_guards_block_fake_completion_and_historical_promotion() -> None:
    """Block completed_full before MB-035C, private-intent certainty, and creative->historical promotion."""
    with pytest.raises(ValidationError, match="composer_intent_hypothesis"):
        InterpretiveReading(
            reading_id="rd.bad.intent",
            epistemic_tier="composer_intent_hypothesis",
            analytical_framework="motivic_developing_variation",
            certainty="established",
            summary="Invalid private-intent certainty.",
        )

    with pytest.raises(ValidationError):
        CreativeExplorationHypothesis(
            hypothesis_id="chyp.bad",
            exploration_mode="experimental_multi_variable_combination",
            historical_claim_promotion_permitted=True,  # type: ignore[arg-type]
            statement="Invalid promotion.",
            target_creative_context="Test",
        )

    base = _build_two_movement_synthetic_score()
    bundle = run_mb035b_bounded_holistic_analysis(base, null_trials=10)
    bad_ledger = [
        PassExecutionRecord(
            pass_number=p.pass_number,
            pass_name=p.pass_name,
            status="completed_full" if p.pass_number == 4 else p.status,
            implemented_scope_summary=p.implemented_scope_summary,
        )
        for p in bundle.pass_ledger
    ]
    with pytest.raises(ValidationError, match="Honesty gate violation"):
        WorkAnalysisBundle.model_validate(
            {
                **bundle.model_dump(mode="json"),
                "pass_ledger": [p.model_dump(mode="json") for p in bad_ledger],
            }
        )


def test_op26n01_mb035b_real_holistic_vertical_slice_memory_and_annotated_musicxml(
    tmp_path: Path,
) -> None:
    """Verify clean-checkout reproducible Op. 26 No. 1 MB-035B slice, separated reference, and XSD annotated XML."""
    paths = ProjectPaths.from_root()
    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    assert can_sha == EXPECTED_OP26_V1_2_SHA256

    bench_path = paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json"
    ref_path = (
        paths.annotations_dir
        / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/reference_analysis.json"
    )
    bench = MotifBenchmarkSet.model_validate(json.loads(bench_path.read_text(encoding="utf-8")))
    ref_ann = load_reference_analysis_annotation(ref_path)

    raw_mscx = paths.raw_dir / "dcml_medtner_tales_v2_3/op26n01.mscx"
    motif_art = detect_motif_lineage(
        score=score,
        seeds=bench.seeds,
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        raw_mscx_path=raw_mscx,
        benchmark=bench,
    )
    assert motif_art.repeat_verification_status == "verified_repeat_free"
    md_motif = render_motif_lineage_markdown_report(motif_art)
    assert "(0 anchored to benchmark trap probes + 0 additional" not in md_motif

    # Purely seedless discovery (zero benchmark access!)
    seedless_only = discover_seedless_motifs(score, null_trials=40)
    seedless_classes = {m.pattern_class for m in seedless_only["discovered_motifs"]}
    assert "thematic_melodic_kernel" in seedless_classes
    assert "structural_accompaniment_motor" in seedless_classes
    motor_sl = next(
        m
        for m in seedless_only["discovered_motifs"]
        if m.pattern_class == "structural_accompaniment_motor"
    )
    assert motor_sl.earliest_occurrence_span is not None
    assert motor_sl.earliest_occurrence_span.measure_mc_start == 2
    assert motor_sl.earliest_occurrence_span.staff_number == 2
    assert motor_sl.inner_voice_or_hand_transfer_count == 1  # Only mc=43 S1V1!
    assert motor_sl.occurrence_count == len(motor_sl.full_occurrences)

    # Pure automated mode (exclude reference): Pass 5 MUST be deferred_unimplemented_engine!
    pure_auto_bundle = run_mb035b_bounded_holistic_analysis(
        score,
        benchmark=bench,
        reference_mode="exclude",
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=40,
    )
    p5_auto = next(p for p in pure_auto_bundle.pass_ledger if p.pass_number == 5)
    assert p5_auto.status == "deferred_unimplemented_engine"
    assert len(pure_auto_bundle.deep_event_analyses) == 0

    # Attached tagged reference mode: preserves reference_provenance and tracks stale invalidation!
    bundle = run_mb035b_bounded_holistic_analysis(
        score,
        benchmark=bench,
        reference_annotation=ref_ann,
        reference_mode="attach_tagged_reference",
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=40,
    )
    # Note: Pass 6 motor revision leaves attached project_curated_reference deep events stale until curator review!
    assert any(d.review_stale for d in bundle.deep_event_analyses)
    store = WorkMemoryStore(bundle)
    inv_id = store.bundle.invalidation_history[0].invalidation_id
    for d in list(store.bundle.deep_event_analyses):
        if d.review_stale:
            store.resolve_stale_entity(
                target_entity_kind="deep_event",
                target_entity_id=d.record_id,
                invalidation_id=inv_id,
                resolution_method="curator_reassessment",
                reviewer_type="project_curator",
                reviewer_id="curator_ref_check_v1",
                review_evidence_ref=f"review.op26n01.{d.record_id}",
                interpretation_unchanged_rationale="Checked Pass 6 motor agency note against curated deep analysis; interpretation remains consistent.",
                outcome_summary="Verified reference deep analysis remains consistent with Pass 6 motor agency note.",
            )
    for s in list(store.bundle.compositional_choice_studies):
        if s.review_stale:
            store.resolve_stale_entity(
                target_entity_kind="choice_study",
                target_entity_id=s.study_id,
                invalidation_id=inv_id,
                resolution_method="curator_reassessment",
                reviewer_type="project_curator",
                reviewer_id="curator_ref_check_v1",
                review_evidence_ref=f"review.op26n01.{s.study_id}",
                interpretation_unchanged_rationale="Checked Pass 6 motor agency note against curated choice study; study remains consistent.",
                outcome_summary="Verified choice study remains consistent with Pass 6 motor agency note.",
            )

    aud = verify_work_analysis_bundle_integrity(
        store.bundle,
        score,
        expected_canonical_file_sha256=can_sha,
        expected_canonical_semantic_digest=sem_dig,
        require_zero_stale_for_gate=True,
    )
    assert aud["passed"] is True
    assert aud["measures_surveyed"] == 48
    assert aud["unique_events_accounted"] == 1019
    assert aud["noteheads_accounted"] == 1052
    assert aud["rests_accounted"] == 52
    assert aud["unresolved_stale_count"] == 0

    out_bundle_path = tmp_path / "op26_bundle.json"
    store.save(out_bundle_path, paths=paths)
    reloaded = WorkMemoryStore.load(out_bundle_path)
    ctx_retrans = reloaded.query_window_context(
        movement_id="mov_1", measure_mc_start=33, measure_mc_end=35, overlap_bars=2
    )
    assert len(ctx_retrans["macro_overview_nodes"]) >= 2
    assert len(ctx_retrans["window_nodes"]) >= 2

    ann_xml = export_annotated_musicxml(score, store.bundle, movement_index=0)
    assert "[medtner-analysis][L7]" in ann_xml
    assert validate_musicxml_4_0_xsd(ann_xml)["valid"] is True

    md_rep = render_holistic_analysis_markdown(store.bundle)
    assert "Q2 (Antecedent Links)" in md_rep
    assert "Q9 (Alternative Readings/Choices)" in md_rep
    assert "MOTIF_STRUCTURAL_ACCOMP_MOTOR_01" in md_rep
