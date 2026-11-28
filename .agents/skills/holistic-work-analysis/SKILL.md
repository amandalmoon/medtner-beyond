---
name: holistic-work-analysis
description: >-
  Executes generic MB-035A/B multi-layer bounded work analysis, unconditioned seedless motif/motor
  discovery, symmetric null-model tests, identity-scoped WorkMemoryStore queries, and bijective bundle audits.
---

# Holistic Bounded Work Analysis & Memory Skill (`MB-035A/B` Bounded Prototype)

## Epistemic, Provenance, & Honesty Guards
- **Generic Observation vs. Curated Reference (`FIX-03`)**: `src/medtner/analysis/` contains zero hardcoded work-specific prose. By default (`--reference-mode exclude`), `analyze` outputs strictly content-driven observations and hypotheses (`Pass 5 = deferred_unimplemented_engine`). External curated analyses (`data/annotations/<WORK>__<EDITION>/reference_analysis.json`) carry `provenance_source: "project_curated_reference"` (`Pass 5 = reference_attached_not_auto_generated`).
- **Seedless Independence & Null Symmetry (`MOT-01`, `MOT-05`, `STAT-01`–`06`)**: `--mode seedless_only` never reads benchmark seeds; automated motifs are never auto-promoted to `verified_derivation` or `primary_thematic_nucleus`; observed and null counts share identical window matchers with post-selection max-`k`-gram adjustment.
- **Bijective Audit & Stale Resolution (`FIX-05`, `FIX-07`)**: `audit-bundle` verifies exact byte & semantic `CanonicalScore` hashes, bijective `(movement, measure, part, staff, voice, event_id, note_id)` equality, span time bounds, and upstream-digest-bound `StaleReviewResolutionRecord`s.
- **Annotated MusicXML (`ANN-01`, `SCORE-05`)**: Places `[medtner-analysis]` labels on the exact `(part_id, staff_number, measure_mc)` and exports all movements via `--output-annotated-dir` without mutating musical content.

## Commands

1. **Run pure unconditioned seedless or reconciled bounded work analysis**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli analyze --canonical-score <CANONICAL_JSON> --mode seedless_only --reference-mode exclude --output-bundle <BUNDLE_JSON>
   uv run --locked python -m medtner.analysis.cli analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --reference-annotation <REFERENCE_JSON> --reference-mode attach_tagged_reference --output-bundle <BUNDLE_JSON> --output-report <REPORT_MD> --output-annotated-musicxml <ANNOTATED_MUSICXML>
   ```

2. **Query identity-scoped `WorkMemoryStore` context for a measure window**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli query-memory --bundle <BUNDLE_JSON> --work-id MEDTNER_OP26_NO1 --edition-id ED_OP26_NO1_DCML_V2_3 --movement-id mov_1 --mc-start 33 --mc-end 39 --overlap-bars 2
   ```

3. **Run bijective event/notehead/span/hash & stale-resolution audit**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli audit-bundle --bundle <BUNDLE_JSON> --canonical-score <CANONICAL_JSON> --require-zero-stale
   ```

## Validation
```powershell
uv run --locked pytest tests/test_mb035_holistic_analysis.py -q
```
