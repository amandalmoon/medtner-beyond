---
trigger: always_on
description: Locked dependency execution, synthetic vs research isolation, and regression provenance rules.
---

# Experiment Reproducibility & Isolation Rule

1. Execute all Python tools and tests inside the locked Python 3.12.10 environment via `uv run --locked ...`.
2. Keep `src/medtner/` completely independent of `.agents/` and agent host runtimes.
3. Keep synthetic test fixtures (`tests/fixtures/synthetic/`, `artifacts/synthetic_smoke/`) strictly isolated from real Medtner research data (`knowledge/`, `data/`).
4. Every ticket gate completion requires generating a regression report via `uv run --locked python -m medtner.evaluation.cli --gate <TICKET_ID>` recording environment details, Git commit, `uv.lock` SHA-256, schema versions, test status, and artifact hashes.
