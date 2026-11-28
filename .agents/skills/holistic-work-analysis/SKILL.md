---
name: holistic-work-analysis
description: >-
  Executes MB-035A/B multi-layer work analysis over CanonicalScore v1.2.0 (exhaustive all-movement
  measure/voice survey, seedless motif & accompaniment-motor discovery, context-preserving null-model
  evaluation, WorkMemoryStore window queries, dependency invalidation, and W3C XSD-valid annotated
  MusicXML export) while enforcing strict capability-honesty gates.
---

# Holistic Bounded Work Analysis & Memory Skill

## Epistemic & Honesty Guards
- Never mark unimplemented harmony (`MB-040`), counterpoint/idiom (`MB-050`), rhythm (`MB-060`), form (`MB-070`), expression (`MB-080`), or recording/multimodal (`MB-090`) engines as `completed_full` or fill them with unverified prose.
- Do not auto-dismiss recurring accompaniment figures from structural/textural function; separate statistical null-model rarity, derivation plausibility, and compositional importance.
- Keep `generalization_to_medtner_corpus_permitted: false` on single-work bundles.

## Commands

1. **Run bounded multi-pass work analysis and export annotated MusicXML**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --output-bundle <BUNDLE_JSON> --output-report <REPORT_MD> --output-annotated-musicxml <ANNOTATED_MUSICXML>
   ```

2. **Query `WorkMemoryStore` context for an adaptive measure window**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli query-memory --bundle <BUNDLE_JSON> --movement-id mov_1 --mc-start 31 --mc-end 35 --overlap-bars 2
   ```

3. **Verify 100% event accounting, locators, and capability honesty**:
   ```powershell
   uv run --locked python -m medtner.analysis.cli audit-bundle --bundle <BUNDLE_JSON> --canonical-score <CANONICAL_JSON>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_mb035_holistic_analysis.py -q
```
