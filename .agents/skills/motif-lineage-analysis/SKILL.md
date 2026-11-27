---
name: motif-lineage-analysis
description: >-
  Extracts voice-stream interval/rhythm/context fingerprints over CanonicalScore v1.2.0, detects
  candidate motivic transformations, logs accompaniment/scale false positives, builds a
  deterministic NetworkX lineage DAG, and evaluates precision/recall. Use when analyzing motivic
  lineage on repeat-free or explicitly scoped CanonicalScore artifacts.
---

# Motif Lineage & Transformation Analysis Skill

## Epistemic & Musicological Guards
- Automated motif detections MUST remain `review_status: "candidate"` (or `"rejected_false_positive"`). Never promote automated outputs to confirmed historical lineage without independent review.
- Verify that the target score has `0` active un-unfolded repeats/voltas/jumps before running long-range motif graph analysis.
- Keep `generalization_to_medtner_corpus_permitted: false` — never extrapolate findings from a single work (such as `MEDTNER_OP26_NO1`) to all of Nikolai Medtner's oeuvre.

## Commands

1. **Run motif lineage candidate detection, false-positive audit, and 4-way sample collation**:
   ```powershell
   uv run --locked python -m medtner.motif.cli analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --output-json <LINEAGE_JSON> --output-report <REPORT_MD> --raw-mscx <RAW_MSCX> --rendered-midi <MIDI_PATH> --rendered-pdf <PDF_PATH>
   ```

2. **Invoke module directly via `medtner.motif.lineage`**:
   ```powershell
   uv run --locked python -m medtner.motif.lineage analyze --canonical-score <CANONICAL_JSON> --benchmark <BENCHMARK_JSON> --output-json <LINEAGE_JSON>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_motif_lineage_mb003.py -q
```
