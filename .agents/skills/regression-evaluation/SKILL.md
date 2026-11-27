---
name: regression-evaluation
description: >-
  Executes ticket acceptance gates (raw corpus SHA-256 verification, SSOT-to-SQLite sync,
  schema drift check, synthetic-data isolation check, and pytest suite) and writes a
  provenance-complete regression report. Use before closing any ticket or release gate.
---

# Regression Evaluation & Provenance Gate Skill

## Commands

1. **Run full gate verification and write provenance JSON report**:
   ```powershell
   uv run --locked python -m medtner.evaluation.cli --gate MB-001
   ```

2. **Inspect generated report**:
   - Output is written to `artifacts/reports/mb001_regression_report.json` with environment versions, Git commit & dirty flag, `uv.lock` SHA-256, schema versions, SSOT tree hashes, pytest summary, and classified artifact SHA-256 digests.

## Validation
```powershell
uv run --locked pytest -q
```
