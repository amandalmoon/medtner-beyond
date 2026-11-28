---
name: medtner-technique-audit
description: >-
  Audits the canonical Git-tracked knowledge base, exports versioned JSON Schemas (including
  WorkAnalysisBundle), and rebuilds/verifies the derived read-only SQLite index with full input-hash freshness.
---

# Medtner Technique & Knowledge SSOT Audit Skill

## Core Rules
- Edit only canonical YAML files under `knowledge/`. Never modify `data/registry/medtner_index.sqlite` directly.
- `build-index` records both `knowledge_tree_sha256` and `derived_inputs_sha256` (covering indexed `data/annotations/`, `data/analyses/`, and `experiments/` JSONs), storing the true `primary_score_version_id` on `WorkAnalysisBundle` rows.
- In `MEDTNER_PUBLIC_CHECKOUT=1` mode, omitted restricted literature texts are reported with `verbatim_quotes_fully_verified: false` (never counted as quote-verified).
- Do not promote `literature_verification` or `score_verification` to `verified` without linked `supporting` non-hypothesis claims and `ScoreLocationRecord` evidence.

## Commands

1. **Export all 4 versioned JSON Schemas (`canonical_score`, `knowledge_ledger`, `motif_lineage`, `work_analysis_bundle`)**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli export-schemas
   ```

2. **Rebuild derived SQLite index and `technique_coverage.json` from SSOT + derived bundles**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli build-index
   ```

3. **Audit epistemic, referential, schema-sync, and index-freshness integrity**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli audit
   ```

4. **Query structured philosophy/technique evidence profiles**:
   ```powershell
   uv run --locked python -m medtner.evidence.cli verify
   uv run --locked python -m medtner.evidence.cli query --technique-id theme.motive_kernel_germination
   ```

## Validation
```powershell
uv run --locked pytest tests/test_knowledge_ssot_and_sqlite.py tests/test_evidence_and_coverage.py tests/test_philosophy_evidence_mb010.py -q
```
