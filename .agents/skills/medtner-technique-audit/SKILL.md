---
name: medtner-technique-audit
description: >-
  Audits the canonical Git-tracked knowledge base (works, sources, editions, claims, score
  locations, counterexamples, and 5-axis technique coverage), exports JSON Schemas, and
  rebuilds the derived read-only SQLite index. Use when updating musicological evidence,
  checking technique coverage, or validating epistemic constraints.
---

# Medtner Technique & Knowledge SSOT Audit Skill

## Core Rules
- Edit only canonical YAML files under `knowledge/`. Never modify `data/registry/medtner_index.sqlite` directly.
- Do not promote `literature_verification` or `score_verification` to `verified` without linked `supporting` claims, source reliability rationale, and edition-aware `score_locations`.

## Commands

1. **Rebuild derived SQLite index and `technique_coverage.json` from canonical YAML**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli build-index
   ```

2. **Export versioned JSON Schemas (`canonical_score` and `knowledge_ledger`)**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli export-schemas
   ```

3. **Audit epistemic, referential, and verbatim primary-quote integrity across all SSOT files**:
   ```powershell
   uv run --locked python -m medtner.knowledge.cli audit
   ```

4. **Verify verbatim primary-source excerpts & query structured philosophy/technique constraints**:
   ```powershell
   uv run --locked python -m medtner.evidence.cli verify
   uv run --locked python -m medtner.evidence.cli query --technique-id theme.motive_kernel_germination
   ```

## Validation
```powershell
uv run --locked pytest tests/test_knowledge_ssot_and_sqlite.py tests/test_evidence_and_coverage.py tests/test_philosophy_evidence_mb010.py -q
```
