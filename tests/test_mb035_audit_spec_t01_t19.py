"""Comprehensive verification matrix T-01 through T-19 for MB-035A/B Engineering Change Specification."""

from __future__ import annotations

import importlib.metadata
import json
import tomllib
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from medtner import (
    CANONICAL_SCORE_SCHEMA_VERSION,
    KNOWLEDGE_LEDGER_SCHEMA_VERSION,
    MOTIF_LINEAGE_SCHEMA_VERSION,
    SQLITE_INDEX_SCHEMA_VERSION,
    WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION,
    __version__,
)
from medtner.analysis.cli import main as analysis_cli_main
from medtner.analysis.memory import WorkMemoryStore
from medtner.analysis.models import (
    AnalyticalNode,
    DiscoveredMotifSummary,
    EditionCorrespondenceEdge,
    InterpretiveReading,
    PassExecutionRecord,
    ScoreCoordinateSpan,
    WorkAnalysisBundle,
)
from medtner.analysis.motif_discovery import (
    count_non_overlapping_matches_in_series,
    discover_and_trace_motifs,
    discover_seedless_motifs,
    evaluate_pattern_against_null_models,
)
from medtner.analysis.passes import (
    export_annotated_musicxml,
    load_reference_analysis_annotation,
    run_mb035b_bounded_holistic_analysis,
    strip_analysis_annotations_from_musicxml,
    verify_work_analysis_bundle_integrity,
)
from medtner.config import ProjectPaths, assert_safe_output_path
from medtner.corpus.pipeline import (
    compute_canonical_semantic_digest,
    save_canonical_score,
)
from medtner.evaluation.regression import run_regression_gate
from medtner.evidence.verifier import verify_knowledge_evidence_integrity
from medtner.exceptions import StaleIndexError
from medtner.knowledge.indexer import KnowledgeIndexReader, rebuild_sqlite_index
from medtner.knowledge.loader import generate_json_schemas, load_knowledge_bundle, serialize_canonical_json
from medtner.motif.lineage import detect_motif_lineage, evaluate_against_benchmark
from medtner.motif.models import MotifBenchmarkCase, MotifBenchmarkSet, MotifSeedSpec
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
    StaffMeasure,
    TimeSignatureSpec,
    TranspositionSpec,
    VoiceStream,
    make_stable_event_id,
    make_stable_note_id,
)
from medtner.score.musicxml_io import (
    export_canonical_movements_to_musicxml,
    parse_musicxml_movements_to_canonical,
)
from test_mb035_holistic_analysis import (
    EXPECTED_OP26_V1_2_SHA256,
    _build_two_movement_synthetic_score,
    _make_ev,
    ensure_op26n01_v1_2_canonical,
)

SYNTH_SHA = "b" * 64


def test_t01_t02_clean_checkout_normalization_and_byte_vs_semantic_hash_provenance(
    tmp_path: Path,
) -> None:
    """T-01 & T-02: Normalize from raw MSCX into isolated dir and reject byte-tampered CanonicalScore in audit-bundle."""
    paths = ProjectPaths.from_root()
    # Single runtime canonical path policy: duplicate data/canonical_scores/ must not exist
    assert not (paths.data_dir / "canonical_scores").exists()

    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    assert can_sha == EXPECTED_OP26_V1_2_SHA256
    assert sem_dig == compute_canonical_semantic_digest(score)

    bundle = run_mb035b_bounded_holistic_analysis(
        score,
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=15,
    )
    bundle_path = tmp_path / "bundle.json"
    WorkMemoryStore(bundle).save(bundle_path, paths=paths)

    can_tmp = tmp_path / "clean_v1_2.canonical.json"
    save_canonical_score(score, can_tmp, paths=paths)
    assert (
        analysis_cli_main(
            [
                "audit-bundle",
                "--bundle",
                str(bundle_path),
                "--canonical-score",
                str(can_tmp),
            ]
        )
        == 0
    )

    # Same semantic JSON content re-serialized with extra trailing whitespace changes byte SHA-256 -> MUST fail audit-bundle!
    reformatted_can = tmp_path / "reformatted_whitespace.canonical.json"
    reformatted_can.write_text(can_tmp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert (
        analysis_cli_main(
            [
                "audit-bundle",
                "--bundle",
                str(bundle_path),
                "--canonical-score",
                str(reformatted_can),
            ]
        )
        != 0
    )


def test_t03_bijective_event_and_notehead_tamper_attacks_all_caught() -> None:
    """T-03: Catch same-count delete+duplicate, slice relocation, cross-chord note swap, and out-of-bounds span events."""
    score = _build_two_movement_synthetic_score()
    bundle = run_mb035b_bounded_holistic_analysis(score, null_trials=10)

    # Attack 1: Same total event count, delete 1 event + duplicate another event!
    r0 = bundle.measure_voice_survey[0]
    attacked_eids = [r0.event_ids[0], r0.event_ids[0], *r0.event_ids[2:]]
    assert len(attacked_eids) == len(r0.event_ids)
    bad_b1 = bundle.model_copy(
        update={
            "measure_voice_survey": [
                r0.model_copy(update={"event_ids": attacked_eids}),
                *bundle.measure_voice_survey[1:],
            ]
        }
    )
    with pytest.raises(ValueError, match="Bijective event mismatch"):
        verify_work_analysis_bundle_integrity(bad_b1, score)

    # Attack 2: Valid event from mov_2 placed into mov_1 survey slice!
    m2_eid = bundle.measure_voice_survey[1].event_ids[0]
    bad_b2 = bundle.model_copy(
        update={
            "measure_voice_survey": [
                r0.model_copy(update={"event_ids": [m2_eid, *r0.event_ids[1:]]}),
                *bundle.measure_voice_survey[1:],
            ]
        }
    )
    with pytest.raises(ValueError, match="Bijective event mismatch"):
        verify_work_analysis_bundle_integrity(bad_b2, score)

    # Attack 3: Swap note_id belonging to a different event into a coordinate span!
    ev0 = score.movements[0].measures[0].part_measures[0].staves[0].voices[0].events[0]
    ev1 = score.movements[0].measures[0].part_measures[0].staves[0].voices[0].events[1]
    wrong_nid = ev1.notes[0].note_id
    assert wrong_nid is not None
    bad_span = ScoreCoordinateSpan(
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        measure_mc_start=1,
        measure_mc_end=1,
        measure_printed_start="1",
        measure_printed_end="1",
        event_ids=[ev0.event_id],
        note_ids=[wrong_nid],
    )
    bad_node = AnalyticalNode(
        node_id="n.bad.note.owner",
        layer=1,
        domain="symbolic_events_voices_and_spans",
        label="Wrong note owner",
        analysis_status="observed",
        coordinate_spans=[bad_span],
    )
    bad_b3 = bundle.model_copy(
        update={"graph": bundle.graph.model_copy(update={"nodes": [*bundle.graph.nodes, bad_node]})}
    )
    with pytest.raises(ValueError, match="not in span.event_ids"):
        verify_work_analysis_bundle_integrity(bad_b3, score)

    # Attack 4: Valid event whose onset (2/1) lies outside span time bounds [0/1, 1/1]!
    ev_late = score.movements[0].measures[0].part_measures[0].staves[0].voices[0].events[3]
    out_of_time_span = ScoreCoordinateSpan(
        work_id=score.work_id,
        edition_id=score.edition_id,
        score_version_id=score.score_version_id,
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        measure_mc_start=1,
        measure_mc_end=1,
        measure_printed_start="1",
        measure_printed_end="1",
        onset_start_in_movement_qn=RationalTime("0/1"),
        end_in_movement_qn=RationalTime("1/1"),
        event_ids=[ev_late.event_id],
    )
    bad_node_t = AnalyticalNode(
        node_id="n.bad.time",
        layer=1,
        domain="symbolic_events_voices_and_spans",
        label="Out of time",
        analysis_status="observed",
        coordinate_spans=[out_of_time_span],
    )
    bad_b4 = bundle.model_copy(
        update={"graph": bundle.graph.model_copy(update={"nodes": [*bundle.graph.nodes, bad_node_t]})}
    )
    with pytest.raises(ValueError, match="lies outside span time"):
        verify_work_analysis_bundle_integrity(bad_b4, score)


def test_t04_memory_work_identity_discontiguous_exclusion_and_cross_part_transfer() -> None:
    """T-04: Prevent cross-work mov_1 leakage, mid-gap discontiguous hits, and conflating Violin S1V1 with Piano S1V1."""
    # Build a Violin + Piano duo score where a 5-note motif moves from violin S1V1 (mc=1) to piano S1V1 (mc=2)
    vln_evs = [
        _make_ev("mov_1", 1, "1", 1, "0/1", "0/1", "1/1", "D", 0, 5, part_id="violin"),
        _make_ev("mov_1", 1, "1", 1, "1/1", "1/1", "1/2", "F", 0, 5, part_id="violin"),
        _make_ev("mov_1", 1, "1", 1, "3/2", "3/2", "1/2", "E", 0, 5, part_id="violin"),
        _make_ev("mov_1", 1, "1", 1, "2/1", "2/1", "1/1", "A", 0, 5, part_id="violin"),
        _make_ev("mov_1", 1, "1", 1, "3/1", "3/1", "1/1", "G", 0, 5, part_id="violin"),
    ]
    pno_evs = [
        _make_ev("mov_1", 1, "1", 2, "0/1", "4/1", "1/1", "D", 0, 4, part_id="piano"),
        _make_ev("mov_1", 1, "1", 2, "1/1", "5/1", "1/2", "F", 0, 4, part_id="piano"),
        _make_ev("mov_1", 1, "1", 2, "3/2", "11/2", "1/2", "E", 0, 4, part_id="piano"),
        _make_ev("mov_1", 1, "1", 2, "2/1", "6/1", "1/1", "A", 0, 4, part_id="piano"),
        _make_ev("mov_1", 1, "1", 2, "3/1", "7/1", "1/1", "G", 0, 4, part_id="piano"),
    ]
    duo = CanonicalScore(
        score_version_id="synth_duo@1.2.0",
        work_id="SYNTH_DUO_OP",
        edition_id="SYNTH_DUO_ED",
        source_file_sha256=SYNTH_SHA,
        is_synthetic_fixture=True,
        parts=[
            PartDefinition(
                part_id="violin",
                display_name="Violin",
                instrument_family="strings",
                instrument_code="violin",
                ensemble_role="soloist",
                staves_count=1,
            ),
            PartDefinition(
                part_id="piano",
                display_name="Piano",
                instrument_family="keyboard",
                instrument_code="piano",
                ensemble_role="accompaniment",
                staves_count=2,
            ),
        ],
        movements=[
            Movement(
                movement_id="mov_1",
                movement_number=1,
                title="Duo Test",
                measures=[
                    Measure(
                        measure_mc=1,
                        measure_printed="1",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="violin",
                                staves=[StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=vln_evs)])],
                            ),
                            PartMeasure(
                                part_id="piano",
                                staves=[StaffMeasure(staff_number=1, voices=[]), StaffMeasure(staff_number=2, voices=[])],
                            ),
                        ],
                    ),
                    Measure(
                        measure_mc=2,
                        measure_printed="2",
                        time_signature=TimeSignatureSpec(beats=4, beat_type=4),
                        actual_duration_qn=RationalTime("4/1"),
                        part_measures=[
                            PartMeasure(
                                part_id="violin",
                                staves=[StaffMeasure(staff_number=1, voices=[])],
                            ),
                            PartMeasure(
                                part_id="piano",
                                staves=[
                                    StaffMeasure(staff_number=1, voices=[VoiceStream(voice_id="1", events=pno_evs)]),
                                    StaffMeasure(staff_number=2, voices=[]),
                                ],
                            ),
                        ],
                    ),
                ],
            )
        ],
    )

    sl = discover_seedless_motifs(duo, null_trials=15)
    assert len(sl["discovered_motifs"]) == 1
    dm = sl["discovered_motifs"][0]
    assert dm.cross_part_transfer_count == 1
    assert dm.inner_voice_or_hand_transfer_count == 1

    bundle = run_mb035b_bounded_holistic_analysis(duo, null_trials=15)
    # Inject a node from ANOTHER work's mov_1 mc=1..2 AND a discontiguous node on [mc=1, mc=40]
    other_work_node = AnalyticalNode(
        node_id="n.other_work.mov1",
        layer=3,
        domain="symbolic_events_voices_and_spans",
        label="Other Work Node",
        analysis_status="interpretation_deferred",
        coordinate_spans=[
            ScoreCoordinateSpan(
                work_id="MEDTNER_OP60",
                edition_id="ED_OP60_COLLECTED_1962_VOL10",
                score_version_id="vol10",
                movement_id="mov_1",
                measure_mc_start=1,
                measure_mc_end=2,
                measure_printed_start="1",
                measure_printed_end="2",
            )
        ],
    )
    disc_node = AnalyticalNode(
        node_id="n.disc.1_and_40",
        layer=3,
        domain="symbolic_events_voices_and_spans",
        label="Discontiguous 1 and 40",
        analysis_status="observed",
        coordinate_spans=[
            ScoreCoordinateSpan(
                work_id=duo.work_id,
                edition_id=duo.edition_id,
                score_version_id=duo.score_version_id,
                movement_id="mov_1",
                measure_mc_start=1,
                measure_mc_end=40,
                measure_printed_start="1",
                measure_printed_end="40",
                is_discontiguous_event_set=True,
                discontiguous_measure_mcs=[1, 40],
            )
        ],
    )
    store = WorkMemoryStore(
        bundle.model_copy(
            update={
                "graph": bundle.graph.model_copy(
                    update={"nodes": [*bundle.graph.nodes, other_work_node, disc_node]}
                )
            }
        )
    )
    ctx_mc1 = store.query_window_context(movement_id="mov_1", measure_mc_start=1, measure_mc_end=2, overlap_bars=0)
    win_ids_mc1 = {n["node_id"] for n in ctx_mc1["window_nodes"]}
    assert "n.other_work.mov1" not in win_ids_mc1  # MEM-01: other work excluded!
    assert "n.disc.1_and_40" in win_ids_mc1

    ctx_mc20 = store.query_window_context(movement_id="mov_1", measure_mc_start=20, measure_mc_end=20, overlap_bars=2)
    win_ids_mc20 = {n["node_id"] for n in ctx_mc20["window_nodes"]}
    assert "n.disc.1_and_40" not in win_ids_mc20  # MEM-02: gap bar mc=20 excluded!

    # T-15: Multi-part annotated MusicXML places Violin annotations on P1 and Piano annotations on P2!
    ann_duo_xml = export_annotated_musicxml(duo, bundle, movement_index=0)
    import xml.etree.ElementTree as ET

    root = ET.fromstring(ann_duo_xml)
    parts = root.findall("./part")
    assert len(parts) == 2
    p1_words = [w.text or "" for w in parts[0].findall(".//direction-type/words")]
    p2_words = [w.text or "" for w in parts[1].findall(".//direction-type/words")]
    assert any("violin:mc=1" in w for w in p1_words)
    assert not any("piano:mc=2" in w for w in p1_words)
    assert any("piano:mc=2" in w for w in p2_words)
    # Stripping annotations restores exact musical content
    stripped = strip_analysis_annotations_from_musicxml(ann_duo_xml)
    assert "[medtner-analysis]" not in stripped


def test_t05_t06_t07_t08_reference_independence_seedless_invariance_and_epistemic_guards(
    tmp_path: Path,
) -> None:
    """T-05, T-06, T-07, T-08: Zero work-ID dependence, zero benchmark leakage in seedless mode, and zero auto-promotion."""
    paths = ProjectPaths.from_root()
    # 1. Zero hardcoded MEDTNER_OP26_NO1 strings anywhere in src/medtner/analysis/
    for py_f in (paths.root / "src/medtner/analysis").glob("*.py"):
        assert "MEDTNER_OP26_NO1" not in py_f.read_text(encoding="utf-8")

    score, _, _ = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    bench = MotifBenchmarkSet.model_validate(
        json.loads((paths.annotations_dir / "MEDTNER_OP26_NO1_motif_benchmark.json").read_text(encoding="utf-8"))
    )

    # T-06: Seedless digest is 100% identical with curated_seeds=None vs curated_seeds=bench.seeds!
    sl_pure = discover_and_trace_motifs(score, curated_seeds=None, mode="seedless_only", null_trials=20)
    sl_with_bench = discover_and_trace_motifs(
        score, curated_seeds=bench.seeds, mode="seedless_only", null_trials=20
    )
    assert (
        sl_pure["search_ledger"]["seedless_result_digest_sha256"]
        == sl_with_bench["search_ledger"]["seedless_result_digest_sha256"]
    )

    # T-05: Renaming work_id & edition_id yields identical survey role distribution and motif counts!
    renamed_score = score.model_copy(
        update={
            "work_id": "RENAMED_TEST_PIECE",
            "edition_id": "ED_RENAMED_TEST",
            "is_synthetic_fixture": True,
        }
    )
    b_orig = run_mb035b_bounded_holistic_analysis(score, motif_mode="seedless_only", null_trials=15)
    b_ren = run_mb035b_bounded_holistic_analysis(renamed_score, motif_mode="seedless_only", null_trials=15)
    assert (
        b_orig.audit_summary["role_distribution_by_measure_voice"]
        == b_ren.audit_summary["role_distribution_by_measure_voice"]
    )
    orig_apex_count = sum(
        1
        for n in b_orig.graph.nodes
        if n.parameter_state and n.parameter_state.interaction_mode == "counter_coupled_inward_poetic_apex"
    )
    assert orig_apex_count >= 1

    # Mutate mc=33..34 dynamics/texts from ppp/leggierissimo to ff -> counter-coupled inward apex MUST disappear!
    mut_measures = []
    for m in renamed_score.movements[0].measures:
        if m.measure_mc in (33, 34, 35):
            new_pms = []
            for pm in m.part_measures:
                new_sts = []
                for st in pm.staves:
                    clean_tas = [
                        ta
                        for ta in st.timed_annotations
                        if ta.value.lower() not in ("ppp", "pp", "leggierissimo")
                    ]
                    new_vcs = []
                    for vc in st.voices:
                        new_evs = [
                            ev.model_copy(
                                update={
                                    "dynamic_context": "ff" if ev.dynamic_context else None,
                                    "staff_text": [
                                        t for t in ev.staff_text if "leggierissimo" not in t.lower()
                                    ],
                                }
                            )
                            for ev in vc.events
                        ]
                        new_vcs.append(vc.model_copy(update={"events": new_evs}))
                    new_sts.append(st.model_copy(update={"timed_annotations": clean_tas, "voices": new_vcs}))
                new_pms.append(pm.model_copy(update={"staves": new_sts}))
            mut_measures.append(m.model_copy(update={"part_measures": new_pms}))
        else:
            mut_measures.append(m)
    loud_score = renamed_score.model_copy(
        update={"movements": [renamed_score.movements[0].model_copy(update={"measures": mut_measures})]}
    )
    b_loud = run_mb035b_bounded_holistic_analysis(loud_score, motif_mode="seedless_only", null_trials=15)
    loud_apex_count = sum(
        1
        for n in b_loud.graph.nodes
        if n.parameter_state and n.parameter_state.interaction_mode == "counter_coupled_inward_poetic_apex"
    )
    assert loud_apex_count < orig_apex_count

    # T-08: Automated motif summary CANNOT claim verified_derivation or primary_thematic_nucleus without review_evidence_id!
    sample_dm = b_orig.discovered_motifs[0].model_dump(mode="json")
    with pytest.raises(ValidationError, match="Epistemic gate violation"):
        DiscoveredMotifSummary.model_validate({**sample_dm, "derivation_status": "verified_derivation"})
    with pytest.raises(ValidationError, match="Epistemic gate violation"):
        DiscoveredMotifSummary.model_validate({**sample_dm, "compositional_importance": "primary_thematic_nucleus"})


def test_t09_t10_symmetric_null_models_and_one_to_one_benchmark_matching() -> None:
    """T-09 & T-10: Verify null_trials validation, symmetric observed/null matcher, max-stat adjustment, and 1-to-1 matching."""
    base = _build_two_movement_synthetic_score()
    from medtner.motif.fingerprints import extract_movement_voice_note_streams
    from fractions import Fraction

    streams = extract_movement_voice_note_streams(base)
    with pytest.raises(ValueError, match="null_trials"):
        evaluate_pattern_against_null_models(
            target_diatonic_intervals=(2, -1, -4),
            target_durations=[Fraction(1, 1), Fraction(1, 2), Fraction(1, 2), Fraction(2, 1)],
            streams=streams,
            trials=0,
        )

    ev1 = evaluate_pattern_against_null_models(
        target_diatonic_intervals=(2, -1, -4),
        target_durations=[Fraction(1, 1), Fraction(1, 2), Fraction(1, 2), Fraction(2, 1)],
        streams=streams,
        match_mode="exact_diatonic_and_rhythm",
        statistical_test_scope="exploratory_post_selection_adjusted",
        trials=25,
        rng_seed=99,
    )
    ev2 = evaluate_pattern_against_null_models(
        target_diatonic_intervals=(2, -1, -4),
        target_durations=[Fraction(1, 1), Fraction(1, 2), Fraction(1, 2), Fraction(2, 1)],
        streams=streams,
        match_mode="exact_diatonic_and_rhythm",
        statistical_test_scope="exploratory_post_selection_adjusted",
        trials=25,
        rng_seed=99,
    )
    assert ev1 == ev2
    assert ev1.observed_non_overlapping_count == 2
    assert ev1.familywise_max_stat_p_value is not None
    assert ev1.familywise_max_stat_p_value >= ev1.unadjusted_p_value

    # T-10: Two benchmark positive cases pointing to the SAME single candidate occurrence MUST yield TP=1, FN=1 (never TP=2!)
    m1_eids = [e.event_id for e in base.movements[0].measures[0].part_measures[0].staves[0].voices[0].events]
    m2_eids = [e.event_id for e in base.movements[1].measures[0].part_measures[0].staves[0].voices[0].events]
    seed = MotifSeedSpec(
        seed_id="seed.1",
        motif_family_id="FAM_1",
        family_name="Fam 1",
        movement_id="mov_1",
        part_id="piano",
        staff_number=1,
        voice_id="1",
        event_ids=m1_eids,
        analytical_description="Test",
    )
    art = detect_motif_lineage(score=base, seeds=[seed])
    assert len(art.candidate_occurrences) == 1

    dup_bench = MotifBenchmarkSet(
        benchmark_id="BENCH_DUP",
        work_id=base.work_id,
        edition_id=base.edition_id,
        score_version_id=base.score_version_id,
        source_file_sha256=SYNTH_SHA,
        seeds=[seed],
        cases=[
            MotifBenchmarkCase(
                case_id="case.1",
                motif_family_id="FAM_1",
                expected_label="positive_candidate",
                movement_id="mov_2",
                part_id="piano",
                staff_number=1,
                voice_id="1",
                measure_mc_start=1,
                measure_mc_end=1,
                anchor_start_event_id=m2_eids[0],
                rationale="First claim on sole candidate.",
            ),
            MotifBenchmarkCase(
                case_id="case.2.dup",
                motif_family_id="FAM_1",
                expected_label="positive_candidate",
                movement_id="mov_2",
                part_id="piano",
                staff_number=1,
                voice_id="1",
                measure_mc_start=1,
                measure_mc_end=1,
                anchor_start_event_id=m2_eids[0],
                rationale="Duplicate claim on same candidate.",
            ),
            MotifBenchmarkCase(
                case_id="case.3.wrong_mov",
                motif_family_id="FAM_1",
                expected_label="positive_candidate",
                movement_id="mov_1",
                part_id="piano",
                staff_number=1,
                voice_id="1",
                measure_mc_start=1,
                measure_mc_end=1,
                anchor_start_event_id=m2_eids[0],
                rationale="Wrong movement_id.",
            ),
        ],
    )
    metrics = evaluate_against_benchmark(
        benchmark=dup_bench,
        candidates=art.candidate_occurrences,
        false_positives=art.false_positives_and_counterexamples,
    )
    assert metrics.true_positives == 1
    assert metrics.false_negatives == 2


def test_t11_selective_stale_resolution_forged_clear_rejection_and_second_edit_invalidation(
    tmp_path: Path,
) -> None:
    """T-11: Resolving 1 stale item keeps others stale; forged clears & outdated review digests fail closed."""
    paths = ProjectPaths.from_root()
    score, can_sha, sem_dig = ensure_op26n01_v1_2_canonical(paths, tmp_path)
    ref_ann = load_reference_analysis_annotation(
        paths.annotations_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/reference_analysis.json"
    )
    bundle = run_mb035b_bounded_holistic_analysis(
        score,
        reference_annotation=ref_ann,
        reference_mode="attach_tagged_reference",
        canonical_score_sha256=can_sha,
        canonical_semantic_digest=sem_dig,
        null_trials=15,
    )
    store = WorkMemoryStore(bundle)
    stale_deeps = [d.record_id for d in store.bundle.deep_event_analyses if d.review_stale]
    assert len(stale_deeps) >= 2
    inv_id = store.bundle.invalidation_history[0].invalidation_id

    # 1. Resolve ONLY the first stale deep event -> the second MUST stay review_stale=True!
    first_id = stale_deeps[0]
    second_id = stale_deeps[1]
    store.resolve_stale_entity(
        target_entity_kind="deep_event",
        target_entity_id=first_id,
        invalidation_id=inv_id,
        resolution_method="curator_reassessment",
        reviewer_type="project_curator",
        reviewer_id="curator_1",
        review_evidence_ref="review.op26n01.curator_note.001",
        interpretation_unchanged_rationale="Checked motor agency revision against mc33..34 deep analysis; interpretation remains valid.",
        outcome_summary="Reviewed first item only.",
    )
    d_map = {d.record_id: d for d in store.bundle.deep_event_analyses}
    assert d_map[first_id].review_stale is False
    assert d_map[second_id].review_stale is True

    # Gate check MUST fail while second_id remains stale!
    with pytest.raises(ValueError, match="unresolved review_stale"):
        verify_work_analysis_bundle_integrity(store.bundle, score, require_zero_stale_for_gate=True)

    # 2. Forging review_stale=False on second_id WITHOUT StaleReviewResolutionRecord MUST fail closed!
    forged_deeps = [
        d.model_copy(update={"review_stale": False, "reanalysis_status": "current"})
        for d in store.bundle.deep_event_analyses
    ]
    forged_bundle = store.bundle.model_copy(update={"deep_event_analyses": forged_deeps})
    with pytest.raises(ValueError, match="Unjustified stale clearance"):
        verify_work_analysis_bundle_integrity(forged_bundle, score)

    # 3. Mutating upstream motor node a SECOND time invalidates first_id's old review digest!
    motor_n = next(
        n
        for n in store.bundle.graph.nodes
        if n.node_id == "an.MEDTNER_OP26_NO1.L2.motor_establisher.MOTIF_STRUCTURAL_ACCOMP_MOTOR_01"
    )
    store.update_node_and_invalidate_dependents(
        motor_n.model_copy(update={"observed_facts": {**motor_n.observed_facts, "second_change": 2}}),
        reason="Second upstream edit.",
    )
    assert {d.record_id: d.review_stale for d in store.bundle.deep_event_analyses}[first_id] is True
    # Attempting to flip first_id back to False while keeping only the old resolution record MUST fail closed!
    stale_bypass = [
        d.model_copy(update={"review_stale": False, "reanalysis_status": "current"})
        if d.record_id == first_id
        else d
        for d in store.bundle.deep_event_analyses
    ]
    with pytest.raises(ValueError, match="Outdated stale resolution"):
        verify_work_analysis_bundle_integrity(
            store.bundle.model_copy(update={"deep_event_analyses": stale_bypass}), score
        )


def test_t12_t13_t16_t17_t18_t19_gates_index_freshness_safety_and_version_sync(
    tmp_path: Path,
) -> None:
    """T-12, T-13, T-16, T-17, T-18, T-19: Multi-movement merge guards, SQLite freshness, safe paths, gates, & doc sync."""
    paths = ProjectPaths.from_root()

    # T-13: Merging two MusicXML movements from DIFFERENT works or transpositions MUST fail!
    mm = _build_two_movement_synthetic_score()
    xmls = [x for _, x in export_canonical_movements_to_musicxml(mm)]
    tampered_m2_xml = xmls[1].replace("SYNTH_TWO_MOVEMENT_WORK", "OTHER_WORK_ID")
    with pytest.raises(ValueError, match="mismatches Movement #1"):
        parse_musicxml_movements_to_canonical([xmls[0], tampered_m2_xml])

    # T-16: SQLite stores real score_version_id (never gate_level) and detects bundle-only edits!
    iso_analyses = tmp_path / "analyses"
    committed_bundle_path = (
        paths.analyses_dir / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/work_analysis_bundle.json"
    )
    b_real = WorkAnalysisBundle.model_validate(
        json.loads(committed_bundle_path.read_text(encoding="utf-8"))
    )
    b_file = iso_analyses / "MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/work_analysis_bundle.json"
    b_file.parent.mkdir(parents=True)
    b_file.write_text(serialize_canonical_json(b_real.model_dump(mode="json")), encoding="utf-8")

    iso_db = tmp_path / "index.sqlite"
    rebuild_sqlite_index(
        knowledge_dir=paths.knowledge_dir,
        sqlite_path=iso_db,
        analyses_dir=iso_analyses,
    )
    reader = KnowledgeIndexReader(
        sqlite_path=iso_db,
        knowledge_dir=paths.knowledge_dir,
        analyses_dir=iso_analyses,
    )
    rows = reader.query_all(
        "SELECT score_version_id, payload_json FROM annotations WHERE annotation_id = ?;",
        (b_real.bundle_id,),
    )
    assert len(rows) == 1
    assert rows[0]["score_version_id"] == "dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx"
    assert "MB-035" not in rows[0]["score_version_id"]

    # Mutate ONLY work_analysis_bundle.json without touching knowledge/ YAML -> StaleIndexError!
    b_file.write_text(
        b_file.read_text(encoding="utf-8").replace('"rng_seed": 2601', '"rng_seed": 9999'),
        encoding="utf-8",
    )
    with pytest.raises(StaleIndexError, match="derived_inputs_sha256"):
        reader.assert_in_sync()

    # T-17: Output path guards & unacquired edition correspondence verification guard
    b_synth = run_mb035b_bounded_holistic_analysis(mm, null_trials=10)
    with pytest.raises(ValueError, match="immutable raw corpus"):
        assert_safe_output_path(paths.raw_dir / "bad.json", paths)
    with pytest.raises(ValueError, match="derived SQLite index"):
        assert_safe_output_path(paths.sqlite_index_path, paths)
    with pytest.raises(ValueError, match="synthetic fixture output into research directory"):
        assert_safe_output_path(
            paths.canonical_scores_dir / "synth_leak.json", paths, is_synthetic_fixture=True
        )

    bad_corr = EditionCorrespondenceEdge(
        correspondence_id="corr.fake.verified",
        source_span=b_synth.graph.nodes[0].coordinate_spans[0],
        target_span=ScoreCoordinateSpan(
            work_id="MEDTNER_OP60",
            edition_id="ED_UNACQUIRED_PRINT",
            score_version_id="print:1",
            movement_id="mov_1",
            measure_mc_start=1,
            measure_mc_end=1,
            measure_printed_start="1",
            measure_printed_end="1",
        ),
        correspondence_kind="pending_physical_score_collation",
        verification_status="verified_symbolic",
        notes="Falsely marked verified_symbolic on unacquired edition.",
    )
    with pytest.raises(ValueError, match="unacquired edition"):
        verify_work_analysis_bundle_integrity(
            b_synth.model_copy(
                update={
                    "graph": b_synth.graph.model_copy(
                        update={"edition_correspondences": [bad_corr]}
                    )
                }
            ),
            mm,
        )

    # T-18: Ticket gate profile negative tests (unknown gate, --skip-pytest official fail, MB-035C blocked)
    rep_unknown = run_regression_gate(
        paths=paths,
        gate_id="MB-999-UNKNOWN",
        run_pytest=False,
        allow_skip_pytest_for_nested_test=True,
        output_report_path=tmp_path / "rep_unknown.json",
    )
    assert rep_unknown["gate_passed"] is False

    rep_skip = run_regression_gate(
        paths=paths,
        gate_id="MB-001",
        run_pytest=False,
        allow_skip_pytest_for_nested_test=False,
        output_report_path=tmp_path / "rep_skip.json",
    )
    assert rep_skip["gate_passed"] is False
    assert rep_skip["official_completion_eligible"] is False

    rep_035c = run_regression_gate(
        paths=paths,
        gate_id="MB-035C",
        run_pytest=False,
        allow_skip_pytest_for_nested_test=True,
        output_report_path=tmp_path / "rep_035c.json",
    )
    assert rep_035c["gate_passed"] is False

    # T-19: Package version, uv.lock, installed dist metadata, JSON Schemas, and project_status_ledger.yaml sync!
    pyproj = tomllib.loads((paths.root / "pyproject.toml").read_text(encoding="utf-8"))
    ledger = yaml.safe_load((paths.root / "docs/project_status_ledger.yaml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == __version__
    assert importlib.metadata.version("medtner-beyond") == __version__
    assert ledger["package_version"] == __version__
    assert ledger["schema_versions"]["canonical_score"] == CANONICAL_SCORE_SCHEMA_VERSION
    assert ledger["schema_versions"]["knowledge_ledger"] == KNOWLEDGE_LEDGER_SCHEMA_VERSION
    assert ledger["schema_versions"]["motif_lineage"] == MOTIF_LINEAGE_SCHEMA_VERSION
    assert ledger["schema_versions"]["sqlite_index"] == SQLITE_INDEX_SCHEMA_VERSION
    assert ledger["schema_versions"]["work_analysis_bundle"] == WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION

    for fname, schema_obj in generate_json_schemas().items():
        disk_txt = (paths.schemas_dir / fname).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert disk_txt == serialize_canonical_json(schema_obj), f"Schema drift in {fname}"
