---
trigger: always_on
description: Copyright jurisdiction, licensing, and raw corpus immutability constraints.
---

# Copyright & Raw Source Protection Rule

1. Every entry in `knowledge/catalogue/sources.yaml` must record `copyright_jurisdiction`, `license`, and `redistribution_allowed` (`true`, `false`, or `"unknown"`).
2. Never overwrite or delete any file in `data/raw/`. Always ingest via `uv run --locked python -m medtner.registry.cli ingest`.
3. Do not overwrite MuseScore 3 `.mscx` corpus files (e.g., DCML Medtner Tales) in place with MuseScore 4 saves.
4. Halt immediately if SHA-256 verification fails on any registered raw source.
