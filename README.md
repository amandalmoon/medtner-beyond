# Medtner Beyond

Evidence-driven computational musicology and composition research system (`v0.5.1`) studying Nikolai Medtner's compositional principles, musical philosophy, performance practice, and structural reasoning — aimed at transferring verified principles and explicitly separated creative hypotheses to new musical material (from *Skazka* miniatures to cyclic sonatas, Violin Concerto, and Symphony) without copying existing melodies.

> **Current Verified Status**: See `docs/project_status_ledger.yaml` and `docs/masterplan_roadmap.md` for exact per-ticket implementation, verification scope, and deferred capabilities. `MB-001`–`MB-020` and `MB-035A` are implemented and regression-tested; `MB-035B` provides a **bounded real-score prototype** on `MEDTNER_OP26_NO1` (`ED_OP26_NO1_DCML_V2_3`), while domain-specific harmony/counterpoint/rhythm/form/expression/audio engines (`MB-040`–`MB-090`), `MB-035C`, and composition engines (`MC-01`–`MC-03`, `MB-100`–`MB-190`) remain planned.

## Core Architectural & Epistemic Boundaries

1. **Authority Hierarchy (`knowledge/` SSOT -> Reconstructible Derived Data)**
   - `knowledge/` YAML manifests are the sole authoritative historical/musicological ledger.
   - `data/raw/` holds immutable raw sources tracked in `data/raw/manifest.json` with SHA-256 verification.
   - `data/canonical/` is the single runtime path for normalized `CanonicalScore v1.2.0` JSON files regenerated from `data/raw/`.
   - `data/annotations/<WORK>__<EDITION>/reference_analysis.json` stores explicitly tagged `project_curated_reference` analyses separated from generic Python analysis code.
   - `data/analyses/<WORK>__<EDITION>/work_analysis_bundle.json` stores deterministic `WorkAnalysisBundle v1.1.0` outputs with execution-backed stale dependency tracking.
   - `data/registry/medtner_index.sqlite` is a read-only derived SQLite index verified against both `knowledge/` YAML and indexed JSON artifacts.
2. **Public Checkout vs. Full Research Checkout (`DATA-01`)**
   - Seven non-redistributable local literature derivatives (`data/raw/literature/*`) are excluded from public Git checkouts.
   - Setting `MEDTNER_PUBLIC_CHECKOUT=1` permits those 7 restricted files to be absent during structural/score CI checks, while **explicitly recording `verbatim_quotes_fully_verified = false`** (never counting omitted literature checks as verified).
3. **Platform Independence & Synthetic Isolation**
   - `src/medtner/` has zero dependencies on agent runtimes or IDE configuration folders.
   - Synthetic fixtures stay inside `tests/fixtures/` and `artifacts/synthetic_smoke/`.

## Reproducible Quickstart (Locked Python 3.12.10)

```powershell
uv sync --locked
$env:MEDTNER_PUBLIC_CHECKOUT = "1"  # Omit only when local data/raw/literature/ is populated

# 1. Normalize Op. 26 No. 1 from immutable raw MSCX into CanonicalScore v1.2.0
uv run --locked python -m medtner.corpus.cli normalize `
  --input data/raw/dcml_medtner_tales_v2_3/op26n01.mscx `
  --output data/canonical/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json `
  --work-id MEDTNER_OP26_NO1 `
  --edition-id ED_OP26_NO1_DCML_V2_3 `
  --score-version-id dcml_medtner_tales@v2.3:1d2e58ba:MS3/op26n01.mscx `
  --source-relpath dcml_medtner_tales_v2_3/op26n01.mscx

# 2. Run bounded MB-035B analysis & bijective bundle audit
uv run --locked python -m medtner.analysis.cli analyze `
  --canonical-score data/canonical/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json `
  --benchmark data/annotations/MEDTNER_OP26_NO1_motif_benchmark.json `
  --reference-annotation data/annotations/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/reference_analysis.json `
  --reference-mode compare_only `
  --output-bundle data/analyses/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/work_analysis_bundle.json `
  --output-report artifacts/reports/MEDTNER_OP26_NO1_holistic_analysis_mb035b.md `
  --output-annotated-musicxml artifacts/musicxml/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.annotated.musicxml

uv run --locked python -m medtner.analysis.cli audit-bundle `
  --bundle data/analyses/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3/work_analysis_bundle.json `
  --canonical-score data/canonical/MEDTNER_OP26_NO1__ED_OP26_NO1_DCML_V2_3.canonical.json `
  --require-zero-stale

# 3. Rebuild & audit derived SQLite index, run pytest, and execute ticket-scoped regression gate
uv run --locked python -m medtner.knowledge.cli build-index
uv run --locked python -m medtner.knowledge.cli audit
uv run --locked pytest -v
uv run --locked python -m medtner.evaluation.cli --gate MB-035B
```
