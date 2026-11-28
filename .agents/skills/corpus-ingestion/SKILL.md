---
name: corpus-ingestion
description: >-
  Atomically ingests raw score, text, or audio files into data/raw/ with SHA-256 checksum
  recording and verifies cryptographic integrity of the raw corpus across research and public checkouts.
---

# Corpus Ingestion & Raw Integrity Skill

## Preconditions & Boundaries
- Distinguish catalogue metadata (`knowledge/catalogue/works.yaml`, `105` entities) from locally acquired files in `data/raw/manifest.json`.
- Verify rights and provenance metadata (`source_id`, `copyright_jurisdiction`, `license`, `redistribution_allowed`) before ingesting any source file.
- Never copy, overwrite, or delete files inside `data/raw/` via shell commands, and never distribute non-redistributable local derivatives (`data/raw/literature/*`) externally without explicit user approval.
- Under `MEDTNER_PUBLIC_CHECKOUT=1`, intentional omission of `redistribution_allowed: false` files is logged explicitly while any missing or tampered score file still halts fail-closed (`RawCorpusTamperError`).

## Commands

1. **Verify existing raw corpus integrity**:
   ```powershell
   uv run --locked python -m medtner.registry.cli verify
   ```

2. **Atomically ingest a raw file**:
   ```powershell
   uv run --locked python -m medtner.registry.cli ingest --source-file <PATH_TO_FILE> --dest-relpath <CATEGORY/FILENAME> --source-id <SOURCE_ID>
   ```

3. **Record provenance in canonical SSOT and rebuild derived index**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli build-index
   ```

## Validation
```powershell
uv run --locked pytest tests/test_raw_immutability.py -q
```
