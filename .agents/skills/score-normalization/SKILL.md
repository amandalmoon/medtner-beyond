---
name: score-normalization
description: >-
  Parses MuseScore 3 (.mscx) and MusicXML (.musicxml/.xml) scores into CanonicalScore v1.1.0,
  exports lossless MusicXML 4.0, and runs 13-axis semantic round-trip verification with full
  source SHA-256, edition, part, voice, measure, and rational-time traceability. Use when
  normalizing corpus scores or verifying symbolic round-trip fidelity.
---

# Score Normalization & Semantic Round-Trip Skill

## Preconditions
- Ensure raw corpus integrity passes (`uv run --locked python -m medtner.registry.cli verify`).
- Never ignore `musicological_critical` conversion issues (such as un-unfolded repeat/volta jumps or note/duration discrepancies).
- Keep synthetic fixtures isolated under `tests/fixtures/synthetic/` and `artifacts/synthetic_smoke/`.

## Commands

1. **Normalize an `.mscx` or `.musicxml` score into `CanonicalScore` v1.1.0 JSON**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli normalize --input <INPUT_SCORE> --output <CANONICAL_JSON> --work-id <WORK_ID> --edition-id <EDITION_ID> --score-version-id <SCORE_VERSION_ID> --source-relpath <RAW_RELPATH>
   ```

2. **Export `CanonicalScore` JSON to MusicXML 4.0 (with automatic semantic round-trip check)**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli export-musicxml --input <CANONICAL_JSON> --output <OUTPUT_MUSICXML>
   ```

3. **Run complete vertical-slice round-trip + optional headless MuseScore CLI renders**:
   ```powershell
   uv run --locked python -m medtner.corpus.cli roundtrip --input <INPUT_SCORE> --work-id <WORK_ID> --edition-id <EDITION_ID> --score-version-id <SCORE_VERSION_ID> --source-relpath <RAW_RELPATH> --canonical-output <CANONICAL_JSON> --musicxml-output <OUTPUT_MUSICXML> --report-output <REPORT_JSON> --pdf-output <PDF_PATH> --midi-output <MIDI_PATH> --wav-output <WAV_PATH>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_complex_roundtrip_elements.py tests/test_dcml_op26n01_vertical_slice.py -q
```
