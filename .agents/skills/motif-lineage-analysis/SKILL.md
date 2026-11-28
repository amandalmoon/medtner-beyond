---
name: motif-lineage-analysis
description: >-
  Runs curated-seed motif retrieval, false-positive counterexample logging, 1-to-1 bipartite
  benchmark evaluation, and explicit repeat-status tracking over CanonicalScore v1.2.0.
---

# Motif Lineage & Curated Retrieval Skill (`MB-003`)

## Scope & Epistemic Guards
- **Responsibility Split**: `medtner.motif.cli` executes curated-seed candidate retrieval, NetworkX DAG construction, false-positive trap logging, and 1-to-1 bipartite benchmark evaluation (`MB-003`). For unconditioned seedless discovery, fragment detachment, reciprocal role exchange, and symmetric null-model testing, use `medtner.analysis.cli` (`holistic-work-analysis`).
- Automated detections remain `review_status: "candidate"` (or `"rejected_false_positive"`), never auto-promoted to `"human_reviewed_confirmed"`.
- Tracks `repeat_verification_status` (`verified_repeat_free`, `contains_repeat`, `unknown`, `unfolded_verified`): when raw `.mscx` or parser diagnostics are absent, status is `"unknown"` and long-range performance-order claims are restricted.
- Keeps `generalization_to_medtner_corpus_permitted: false` on single-work benchmarks.

## Commands

1. **Run curated motif lineage detection, false-positive audit, and 4-way sample collation**:
   ```powershell
   uv run --locked python -m medtner.motif.cli analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --output-json <LINEAGE_JSON> --output-report <REPORT_MD> --raw-mscx <RAW_MSCX> --rendered-midi <MIDI_PATH> --rendered-pdf <PDF_PATH>
   ```

2. **Invoke module entrypoint directly via `medtner.motif.lineage`**:
   ```powershell
   uv run --locked python -m medtner.motif.lineage analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --output-json <LINEAGE_JSON>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_motif_lineage_mb003.py -q
```
