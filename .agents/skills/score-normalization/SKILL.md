---
name: score-normalization
description: >-
  Parses MuseScore 3 (.mscx) and MusicXML (.musicxml/.xml) scores into CanonicalScore v1.2.0 in
  data/canonical/, exports single- or multi-movement MusicXML 4.0, and verifies 13-axis round-trip fidelity.
---

# Score Normalization & Semantic Round-Trip Skill

## Preconditions & Path Policy
- `data/canonical/` is the single canonical runtime directory for normalized `CanonicalScore v1.2.0` JSON files (never maintain duplicate fallback directories).
- Ensure raw corpus integrity passes (`uv run --locked python -m medtner.registry.cli verify`), and never write synthetic fixtures into `data/canonical/`.
- Multi-movement scores (`len(movements) > 1`) require `--movement-index` for single-file MusicXML export or `--output-dir` to export and round-trip-verify all movements without silent `movements[0]` truncation.

## Commands

1. **Normalize an `.mscx` or `.musicxml` score into `CanonicalScore` v1.2.0 JSON**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli normalize --input <INPUT_SCORE> --output data/canonical/<WORK>__<EDITION>.canonical.json --work-id <WORK_ID> --edition-id <EDITION_ID> --score-version-id <SCORE_VERSION_ID> --source-relpath <RAW_RELPATH>
   ```

2. **Export `CanonicalScore` JSON to MusicXML 4.0 (single movement or multi-movement directory)**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli export-musicxml --input <CANONICAL_JSON> --output <OUTPUT_MUSICXML>
   uv run --locked python -m medtner.corpus.cli export-musicxml --input <MULTI_MOV_CANONICAL_JSON> --output-dir <OUTPUT_DIR>
   ```

3. **Run single-movement vertical-slice round-trip + optional headless MuseScore CLI renders**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli roundtrip --input <INPUT_SCORE> --work-id <WORK_ID> --edition-id <EDITION_ID> --score-version-id <SCORE_VERSION_ID> --source-relpath <RAW_RELPATH> --canonical-output <CANONICAL_JSON> --musicxml-output <OUTPUT_MUSICXML> --report-output <REPORT_JSON>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_complex_roundtrip_elements.py tests/test_dcml_op26n01_vertical_slice.py tests/test_mb002_1_hardening.py -q
```
