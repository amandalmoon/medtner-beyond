"""MB-035A & MB-035B verification suite:
1. Multi-movement traversal across roundtrip, inventory, MusicXML I/O, fingerprints, and motif lineage,
   including MANDATORY tests where Movement 1 is 100% clean and Movement 2 contains intentional errors.
2. Expressive non-tree MultiLayerAnalysisGraph (multi-parent, overlapping phrases, discontiguous events,
   multi-movement & multi-work nodes, cross-edition correspondence) + WorkMemoryStore transitive dependency
   invalidation.
3. Three-capability motif analysis (seedless discovery, exact-vs-adaptive/subcell-split/combination/hand-swap,
   and context-preserving Markov/rhythm null model) without auto-rejecting accompaniment motor function.
4. Strict MB-035A/B capability-honesty & epistemic separation guards (forbidding fake completion of MB-040..MB-090,
   private-intent certainty, or historical promotion of creative hypotheses).
5. Real Op. 26 No. 1 MB-035B vertical slice (48/48 measures, 1,052 noteheads, 52 rests, XSD-valid annotated MusicXML).
"""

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
from medtner.analysis.motif_discovery import discover_and_trace_motifs
from medtner.analysis.passes import (
    export_annotated_musicxml,
    render_holistic_analysis_markdown,
    run_mb035b_bounded_holistic_analysis,
    verify_work_analysis_bundle_integrity,
)
from medtner.config import ProjectPaths
from medtner.corpus.pipeline import load_canonical_score
from medtner.motif.fingerprints import extract_movement_voice_note_streams, extract_voice_note_streams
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
) -> ScoreEvent:
    rt_on = RationalTime(onset_m)
    ev_id = make_stable_event_id(
        movement_id=mov_id,
        part_id="piano",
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
        part_id="piano",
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
        notes=[NoteAtom(note_id=nid, staff_notated_pitch=p, written_pitch=p, sounding_pitch=p, note_locator=loc)],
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
    # Movement 2: Cyclic recall transposed +7 semitones (G5 -> Bb5 -> A5 -> D5) with a slur span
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
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=m1_evs)]),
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
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=m2_evs)]),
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
    """§2 Mandatory regression guard: Movement 1 is 100% clean; errors in Movement 2 MUST be caught everywhere."""
    base = _build_two_movement_synthetic_score()

    # 1. Single-movement MusicXML exporter & stream extractor MUST refuse silent movement[0] truncation
    with pytest.raises(ValueError, match="prevent silent movement\\[0\\] truncation"):
        export_canonical_to_musicxml(base)
    with pytest.raises(ValueError, match="extract_movement_voice_note_streams"):
        extract_voice_note_streams(base)

    # 2. Multi-movement MusicXML round-trip passes cleanly when both movements are intact
    xml_pairs = export_canonical_movements_to_musicxml(base)
    assert [m_id for m_id, _ in xml_pairs] == ["mov_1", "mov_2"]
    for _, x_txt in xml_pairs:
        validate_musicxml_4_0_xsd(x_txt)
    reconstructed = parse_musicxml_movements_to_canonical([x for _, x in xml_pairs])
    rt_clean = compare_canonical_scores(base, reconstructed)
    rt_clean.assert_passed()
    assert rt_clean.summary_counts["measures_compared"] == 2
    assert rt_clean.summary_counts["original_noteheads"] == 8

    # 3. INTENTIONAL ERROR A in Movement 2 ONLY (pitch corruption in mov_2, mov_1 untouched!)
    mov2_bad_ev = _make_ev("mov_2", 1, "1", 1, "2/1", "2/1", "2/1", "F", 1, 5)  # F#5 instead of D5!
    mov2_evs_corrupted = [*reconstructed.movements[1].measures[0].part_measures[0].staves[0].voices[0].events[:3], mov2_bad_ev]
    bad_mov2_pitch = reconstructed.movements[1].model_copy(
        update={
            "slur_spans": [],
            "measures": [
                reconstructed.movements[1].measures[0].model_copy(
                    update={
                        "part_measures": [
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=mov2_evs_corrupted)]),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            )
                        ]
                    }
                )
            ],
        }
    )
    score_bad_m2 = reconstructed.model_copy(update={"movements": [reconstructed.movements[0], bad_mov2_pitch]})
    rt_bad_pitch = compare_canonical_scores(base, score_bad_m2)
    assert rt_bad_pitch.passed is False
    assert rt_bad_pitch.summary_counts["unexplained_pitch_changes"] >= 1
    assert rt_bad_pitch.summary_counts["slur_mismatches"] >= 1
    assert any(m.category.startswith("mov_2:") for m in rt_bad_pitch.mismatches)

    # 4. INTENTIONAL ERROR B: Dropping Movement 2 completely MUST fail round-trip & inventory
    truncated_to_m1 = reconstructed.model_copy(update={"movements": [reconstructed.movements[0]]})
    rt_trunc = compare_canonical_scores(base, truncated_to_m1)
    assert rt_trunc.passed is False
    assert rt_trunc.summary_counts["measure_structure_mismatches"] >= 1

    inv_full = extract_canonical_feature_inventory(base)
    inv_trunc = extract_canonical_feature_inventory(truncated_to_m1)
    assert inv_full["movements"] == 2
    assert inv_full["total_noteheads"] == 8
    assert inv_trunc["total_noteheads"] == 4

    # 5. Cross-movement motif lineage (mov_1 seed -> mov_2 cyclic candidate) + intentional bad seed in mov_2 caught!
    m1_seed_eids = [e.event_id for e in base.movements[0].measures[0].part_measures[0].staves[0].voices[0].events]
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

    # 6. Analysis bundle integrity verifier catches missing survey or bad event_id in Movement 2!
    mm_bundle = run_mb035b_bounded_holistic_analysis(base, null_trials=20)
    assert mm_bundle.audit_summary["movements_surveyed"] == 2
    corrupted_survey = [r for r in mm_bundle.measure_voice_survey if r.movement_id == "mov_1"]
    mm_bundle_missing_m2 = mm_bundle.model_copy(update={"measure_voice_survey": corrupted_survey})
    with pytest.raises(ValueError, match="mov_2"):
        verify_work_analysis_bundle_integrity(mm_bundle_missing_m2, base)


def test_expressive_multigraph_and_transitive_dependency_invalidation() -> None:
    """§2 Verify multi-parent, discontiguous, multi-movement/multi-work spans, and stale invalidation."""
    sp_m1 = ScoreCoordinateSpan(
        work_id="MEDTNER_OP26_NO1",
        edition_id="ED_OP26_NO1_DCML_V2_3",
        score_version_id="v2.3",
        movement_id="mov_1",
        measure_mc_start=2,
        measure_mc_end=3,
        measure_printed_start="1",
        measure_printed_end="2",
        event_ids=["ev.1", "ev.5"],
        is_discontiguous_event_set=True,
    )
    sp_m2_other_work = ScoreCoordinateSpan(
        work_id="MEDTNER_OP60",
        edition_id="ED_OP60_COLLECTED_1962_VOL10",
        score_version_id="vol10",
        movement_id="mov_3",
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
        analysis_status="analyzed",
        coordinate_spans=[sp_m1],
    )
    n_root_b = AnalyticalNode(
        node_id="n.root.B",
        layer=7,
        domain="form_phrase_and_expression_engines",
        label="Root B",
        analysis_status="analyzed",
        capability_basis="observable_proxy_only",
        coordinate_spans=[sp_m1],
    )
    # Multi-parent + multi-movement + multi-work node!
    n_mid = AnalyticalNode(
        node_id="n.mid",
        layer=5,
        domain="motif_discovery_and_lineage",
        label="Multi-Parent Cross-Work Node",
        analysis_status="analyzed",
        coordinate_spans=[sp_m1, sp_m2_other_work],
        parent_node_ids=["n.root.A", "n.root.B"],
    )
    n_leaf = AnalyticalNode(
        node_id="n.leaf",
        layer=9,
        domain="motif_discovery_and_lineage",
        label="Downstream Synthesis",
        analysis_status="analyzed",
        coordinate_spans=[sp_m1],
        depends_on_node_ids=["n.mid"],
    )
    n_unrelated = AnalyticalNode(
        node_id="n.unrelated",
        layer=3,
        domain="symbolic_events_voices_and_spans",
        label="Unrelated Node",
        analysis_status="structural_support_non_thematic",
        coordinate_spans=[sp_m1],
    )
    graph = MultiLayerAnalysisGraph(
        nodes=[n_root_a, n_root_b, n_mid, n_leaf, n_unrelated],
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
    assert n_mid.covered_movement_ids == ["mov_1", "mov_3"]
    assert graph.find_impacted_dependents({"n.root.A"}) == ["n.leaf", "n.mid"]


def test_honesty_and_epistemic_guards_block_fake_completion_and_historical_promotion() -> None:
    """§§1, 4, 5: Block completed_full before MB-035C, private-intent certainty, and creative->historical promotion."""
    # 1. Composer intent hypothesis cannot claim 'established' certainty
    with pytest.raises(ValidationError, match="composer_intent_hypothesis"):
        InterpretiveReading(
            reading_id="rd.bad.intent",
            epistemic_tier="composer_intent_hypothesis",
            analytical_framework="motivic_developing_variation",
            certainty="established",
            summary="Medtner definitely intended a hidden autobiographical cipher here.",
        )

    # 2. CreativeExplorationHypothesis cannot set historical_claim_promotion_permitted=True
    with pytest.raises(ValidationError):
        CreativeExplorationHypothesis(
            hypothesis_id="chyp.bad",
            exploration_mode="experimental_multi_variable_combination",
            historical_claim_promotion_permitted=True,  # type: ignore[arg-type]
            statement="Invalid promotion.",
            target_creative_context="Test",
        )

    # 3. MB-035B bundle cannot claim completed_full on unimplemented passes or deferred domains
    base = _build_two_movement_synthetic_score()
    bundle = run_mb035b_bounded_holistic_analysis(base, null_trials=10)
    bad_ledger = [
        PassExecutionRecord(
            pass_number=4,
            pass_name="Fake Full Expression Pass",
            status="completed_full",
            implemented_scope_summary="Faked.",
        )
    ]
    with pytest.raises(ValidationError, match="Honesty gate violation"):
        WorkAnalysisBundle.model_validate(
            {**bundle.model_dump(mode="json"), "pass_ledger": [p.model_dump(mode="json") for p in bad_ledger]}
        )


def test_op26n01_mb035b_real_holistic_vertical_slice_memory_and_annotated_musicxml(tmp_path: Path) -> None:
    """§11 Verify full real-score Op. 26 No. 1 MB-035B vertical slice, seedless/motor analysis, and XSD annotated XML."""
    paths = ProjectPaths.from_root()
    can_path = paths.canonical_scores_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json"
    bench_path = paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json"

    score = load_canonical_score(can_path)
    bench = MotifBenchmarkSet.model_validate(json.loads(bench_path.read_text(encoding="utf-8")))

    # Verify bug fix in motif markdown report (logged_fp_records_matching_trap_probes_count > 0)
    motif_art = detect_motif_lineage(score=score, seeds=bench.seeds, benchmark=bench)
    md_motif = render_motif_lineage_markdown_report(motif_art)
    assert "(0 anchored to benchmark trap probes + 0 additional" not in md_motif

    # Verify purely seedless discovery (curated_seeds=None) finds both melodic themes AND the 12-triplet motor!
    seedless_only = discover_and_trace_motifs(score, curated_seeds=None, null_trials=40)
    seedless_classes = {m.pattern_class for m in seedless_only["discovered_motifs"]}
    assert "thematic_melodic_kernel" in seedless_classes
    assert "structural_accompaniment_motor" in seedless_classes
    assert len(seedless_only["subcell_detachments"]) >= 2  # mc=33 and mc=38 detached 6-note tails!

    # Run full MB-035B bounded vertical slice
    bundle = run_mb035b_bounded_holistic_analysis(score, benchmark=bench, null_trials=60)
    aud = bundle.audit_summary
    assert aud["passed"] is True
    assert aud["measures_surveyed"] == 48
    assert aud["noteheads_accounted"] == 1052
    assert aud["rests_accounted"] == 52
    assert aud["multi_parent_node_count"] >= 1
    assert aud["discontiguous_span_count"] >= 1
    assert aud["retrospective_revision_count"] >= 1
    assert aud["invalidation_records_logged"] >= 1

    # Verify WorkMemoryStore persistence, window query, and live invalidation propagation
    out_bundle_path = tmp_path / "op26_bundle.json"
    store = WorkMemoryStore(bundle)
    store.save(out_bundle_path)
    reloaded = WorkMemoryStore.load(out_bundle_path)

    ctx_retrans = reloaded.query_window_context(
        movement_id="mov_1", measure_mc_start=33, measure_mc_end=35, overlap_bars=2
    )
    assert len(ctx_retrans["macro_overview_nodes"]) >= 2
    assert any("mc33" in n["node_id"] or "recap" in n["node_id"] for n in ctx_retrans["window_nodes"])
    assert len(ctx_retrans["long_range_and_cross_layer_edges"]) >= 1

    # Mutate mc=2 accompaniment motor node and confirm transitive dependents turn review_stale=True
    motor_node = next(
        n for n in reloaded.bundle.graph.nodes if n.node_id == "an.OP26N01.L2.mc2_lh_triplet_motor"
    )
    mutated_motor = motor_node.model_copy(
        update={"observed_facts": {**motor_node.observed_facts, "test_mutation": True}}
    )
    inv_rec = reloaded.update_node_and_invalidate_dependents(
        mutated_motor, reason="Unit-test upstream change propagation."
    )
    assert inv_rec is not None
    assert "an.OP26N01.L3.mc33_rh_detached_tail" in inv_rec.impacted_node_ids
    assert "an.OP26N01.L3.mc38_s1v2_fb_tail_bridge" in inv_rec.impacted_node_ids
    assert "an.OP26N01.L2.mc43_hand_role_inversion" in inv_rec.impacted_node_ids
    assert "deep.OP26N01.mc33_34_retransition_and_ppp_recap" in inv_rec.impacted_deep_event_ids
    assert "choice.OP26N01.mc43_hand_role_inversion" in inv_rec.impacted_choice_study_ids

    # Verify annotated MusicXML export passes W3C MusicXML 4.0 XSD validation
    ann_xml = export_annotated_musicxml(score, bundle, movement_index=0)
    assert "[L7]" in ann_xml
    assert validate_musicxml_4_0_xsd(ann_xml)["valid"] is True

    md_rep = render_holistic_analysis_markdown(bundle)
    assert "MB-035B_bounded_real_slice" in md_rep
    assert "MOTIF_STRUCTURAL_ACCOMP_MOTOR_01" in md_rep
