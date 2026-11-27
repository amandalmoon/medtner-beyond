---
name: corpus-ingestion
description: >-
  Atomically ingests raw score, text, or audio files into data/raw/ with SHA-256 checksum
  recording and verifies cryptographic integrity of the raw corpus. Use when registering new
  raw files or auditing data/raw/ for tampering before analysis.
---

# Corpus Ingestion & Raw Integrity Skill

## Preconditions
- Verify rights and provenance metadata (`source_id`, `copyright_jurisdiction`, `license`, `redistribution_allowed`) before ingesting any source file.
- Never copy or overwrite files into `data/raw/` manually via shell commands.

## Commands

1. **Verify existing raw corpus integrity**:
   ```powershell
   uv run --locked python -m medtner.registry.cli verify
   ```

2. **Atomically ingest a raw file**:
   ```powershell
   uv run --locked python -m medtner.registry.cli ingest --source-file <PATH_TO_FILE> --dest-relpath <CATEGORY/FILENAME> --source-id <SOURCE_ID>
   ```

3. **Record provenance in canonical SSOT**:
   - Add the corresponding `SourceRecord` (including the returned `sha256` and `local_relpath`) to `knowledge/catalogue/sources.yaml`, then rebuild the derived index:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli build-index
   ```

## Validation
```powershell
uv run --locked pytest tests/test_raw_immutability.py -q
```
