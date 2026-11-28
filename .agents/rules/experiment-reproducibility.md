---
trigger: always_on
description: Locked dependency execution, single canonical path policy, ticket-scoped gates, and synthetic isolation rules.
---

# Experiment Reproducibility & Isolation Rule

1. Execute all Python tools and tests inside the locked Python 3.12.10 environment via `uv run --locked ...`, keeping `pyproject.toml`, `uv.lock`, and `src/medtner/__init__.py` versions synchronized.
2. Keep `src/medtner/` completely independent of `.agents/` and agent host runtimes, with zero work-ID-specific musicological prose hardcoded inside generic analysis modules.
3. Maintain `data/canonical/` as the sole runtime directory for normalized `CanonicalScore` JSONs (no hidden fallback folders), and keep synthetic test fixtures (`tests/fixtures/`, `artifacts/synthetic_smoke/`) strictly isolated from real Medtner research data (`knowledge/`, `data/`).
4. Official ticket gate completion requires running `uv run --locked python -m medtner.evaluation.cli --gate <TICKET_ID>` **without** `--skip-pytest`, passing all required checks in `TICKET_GATE_PROFILES`, verifying exact byte and semantic input hashes, and disclosing any skipped public-checkout or tool-dependent checks honestly.
