---
name: regression-evaluation
description: >-
  Executes fail-closed ticket-scoped acceptance gates (TICKET_GATE_PROFILES: raw SHA-256,
  SSOT/SQLite freshness, version sync, bijective bundle audit, and full pytest) and writes provenance reports.
---

# Regression Evaluation & Ticket Gate Skill

## Gate Rules
- Supported ticket profiles (`TICKET_GATE_PROFILES` v1.0.0): `MB-001`, `MB-002`, `MB-002.1`, `MB-003`, `MB-010`, `MB-010.1`, `MB-020`, `MB-035A`, `MB-035B`, `MB-035C`. Unknown gate IDs fail closed.
- Official gate completion (`gate_passed: true`, `official_completion_eligible: true`) requires running **without** `--skip-pytest`. Invoking `--skip-pytest` fails `pytest_suite_green` so partial runs can never claim official sign-off.
- `MB-010` / `MB-010.1` require local restricted literature files (`verbatim_quotes_fully_verified: true`) and fail closed under `MEDTNER_PUBLIC_CHECKOUT=1`. `MB-035C` remains fail-closed until `MB-040`–`MB-090` domain engines are implemented.

## Commands

1. **Run official ticket gate verification and write provenance JSON report**:
   ```powershell
   uv run --locked python -m medtner.evaluation.cli --gate MB-035B
   ```

2. **Inspect generated report**:
   - Written to `artifacts/reports/<gate>_regression_report.json` with `required_checks_for_gate`, `failed_required_checks`, environment versions, Git commit & dirty state, `uv.lock` SHA-256, schema versions, live bundle audit summary, and artifact SHA-256 digests.

## Validation
```powershell
uv run --locked pytest -q
```
