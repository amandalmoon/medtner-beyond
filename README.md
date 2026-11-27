# Medtner Beyond

Evidence-driven computational musicology and composition system studying Nikolai Medtner's compositional principles, musical philosophy, performance practice, and structural reasoning — transferring verified principles to new musical material and uncomposed genres without copying existing melodies.

## Core Architectural Invariants

1. **Single Source of Truth (Git SSOT → Derived Index)**
   - Human-auditable YAML files under `knowledge/` (`catalogue/`, `evidence/`, `techniques/`, `counterexamples/`) are the sole authoritative knowledge store.
   - `data/registry/medtner_index.sqlite` is a deterministic, Git-ignored **derived read-only index** rebuilt via `python -m medtner.knowledge.cli build-index`. Never edit the SQLite database directly.
2. **Multi-Dimensional Evidence & Orthogonal Coverage**
   - Evidence records separate `evidence_type`, `source_reliability`, `claim_certainty`, and `applicability_scope`, linked many-to-many to techniques with `supporting`, `counterexample`, or `qualifying_scope` roles.
   - Coverage tracks five independent axes: `source_accessibility`, `literature_verification`, `score_verification`, `code_implementation`, and `regression_verification`.
   - Unverified hypotheses are never registered as established Medtner principles.
3. **Defense-in-Depth Raw Corpus Immutability**
   - Raw source files enter `data/raw/` only via atomic staging (`python -m medtner.registry.cli ingest`), tracked in `data/raw/manifest.json` with SHA-256 checksums and OS read-only attributes.
   - Any checksum mismatch or missing raw file halts execution (`RawCorpusTamperError`).
4. **Research vs. Synthetic Data Isolation**
   - Synthetic test fixtures live exclusively under `tests/fixtures/synthetic/` and write smoke outputs only to `artifacts/synthetic_smoke/` or temporary test directories.
5. **Platform Independence**
   - `src/medtner/` is a standalone deterministic Python engine with zero dependencies on any agent runtime or IDE orchestration folder.

## Quickstart (Locked Python 3.12.10 Environment)

```powershell
uv sync --locked
uv run --locked python -m medtner.knowledge.cli build-index
uv run --locked pytest -v
uv run --locked python -m medtner.evaluation.cli --gate MB-001
```
