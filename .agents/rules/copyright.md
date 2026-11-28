---
trigger: always_on
description: Copyright jurisdiction, four-layer licensing, public-checkout boundaries, and raw corpus immutability constraints.
---

# Copyright & Raw Source Protection Rule

1. Every entry in `knowledge/catalogue/sources.yaml` must record `copyright_jurisdiction`, `license`, `redistribution_allowed` (`true`, `false`, or `"unknown"`), and four-layer `rights_note` separating original authorial work, translation/editorial mediation, digital scan/encoding/annotations, and local derivatives.
2. Never overwrite or delete any file in `data/raw/`. Always ingest via `uv run --locked python -m medtner.registry.cli ingest`, and enforce output-path guards (`assert_safe_output_path`) across all CLIs.
3. Do not overwrite MuseScore 3 `.mscx` corpus files (e.g., DCML Medtner Tales) in place with MuseScore 4 saves.
4. Halt immediately if SHA-256 verification fails on any registered raw source. In public checkouts (`MEDTNER_PUBLIC_CHECKOUT=1`) where Git-ignored `data/raw/literature/*` (`redistribution_allowed: false`) is intentionally omitted, record `verbatim_quotes_fully_verified: false` rather than counting omitted files as verified, and never push or redistribute restricted sources externally without explicit user approval.
