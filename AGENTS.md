# Medtner Beyond — Project Rules & Invariants

## 1. Epistemic & Musicological Integrity
- Never register an unverified musicological hypothesis, heuristic, or prompt assumption as an established compositional principle of Nikolai Medtner.
- Every claim in `knowledge/evidence/claims.yaml` must separate:
  1. `evidence_type` (`author_statement`, `score_observation`, `performance_observation`, `scholarly_analysis`, `project_hypothesis`, `engineering_construct`),
  2. `source_id` + `source_locator` (pointing to a source whose `source_reliability` and `reliability_rationale` are independently recorded),
  3. `claim_certainty` (`established`, `probable`, `plausible`, `speculative`, `refuted`),
  4. `applicability_scope` (genres, periods, instrumentations, works, conditions).
- Techniques link many-to-many to claims with explicit roles (`supporting`, `counterexample`, `qualifying_scope`) and track counterexamples explicitly.
- Automated motif/score detections must separate surface observation (`observed_exact_recurrence_candidate`), derivation hypothesis (`plausible_derivation_hypothesis`), `project_curated_reference` annotations, and `independent_human_review`. Never auto-promote recurring patterns to `verified_derivation` or `primary_thematic_nucleus` by count, name, or `p`-value alone.
- System evaluation constructs (`Motivic Generative Potential`) must set `is_engineering_construct: true`, and experimental creative hypotheses (`CreativeExplorationHypothesis`) must keep `historical_claim_promotion_permitted: false`.
- Coverage must always be tracked orthogonally across five independent axes (`source_accessibility`, `literature_verification`, `score_verification`, `code_implementation`, `regression_verification`); never declare Medtner's compositional language "100% complete."

## 2. Authority Boundaries & Single Source of Truth
- Human-readable YAML manifests under `knowledge/` are the sole authoritative historical/musicological knowledge store.
- `data/canonical/` is the sole runtime directory for normalized `CanonicalScore v1.2.0` JSONs (regenerated from `data/raw/`). Never maintain hidden fallback directories.
- Work-specific curated musicological interpretations live in external reference files (`data/annotations/<WORK>__<EDITION>/reference_analysis.json`, tagged `project_curated_reference`), never hardcoded inside generic `src/medtner/analysis/` code.
- Upstream node mutations in `WorkMemoryStore` mark dependent entities `review_stale: true`; clearing `review_stale` requires an explicit, upstream-digest-bound `StaleReviewResolutionRecord` (never a blanket reset).
- `data/registry/medtner_index.sqlite` is a reconstructible, read-only derived index built exclusively via `uv run --locked python -m medtner.knowledge.cli build-index` and verified against both `knowledge/` YAML and indexed analysis/annotation/experiment hashes. Never write directly to SQLite.

## 3. Raw Corpus Immutability & Copyright Safety
- Never overwrite, modify, or delete files inside `data/raw/`. Raw sources enter `data/raw/` solely via `uv run --locked python -m medtner.registry.cli ingest`, which enforces SHA-256 verification and read-only protection.
- If `verify_raw_corpus_integrity` raises `RawCorpusTamperError`, halt all downstream work immediately. In public checkouts (`MEDTNER_PUBLIC_CHECKOUT=1`), omitted non-redistributable literature files must be explicitly logged as unverified rather than counted as quote-verified.
- Never equate "publicly downloadable" with "licensed for redistribution or model training." Record `copyright_jurisdiction`, `license`, `redistribution_allowed`, and `sha256` on every source.
- Never push to remote repositories or upload restricted archival material externally without explicit user approval.

## 4. Symbolic Score & Composition Invariants
- Never treat MIDI as the authoritative symbolic score format. Use `CanonicalScore` (preserving enharmonic spelling, voices, divisi, transposing instruments, rational time coordinates, `measure_mc` vs. `measure_printed`, `edition_id`, and `score_version_id`) and MusicXML/MSCX across all movements (`movements[0..K-1]`).
- Do not rely on MuseScore GUI automation as a core dependency; use headless MuseScore CLI (`medtner.rendering.cli`) as the canonical rendering path. Any optional GUI edits must pass through an isolated candidate file, structural diff, round-trip verification, and explicit approval.
- No generated work may be described as "what Medtner would have written" or as a lost/discovered work by Medtner; always label outputs as new works derived from studied compositional principles.
- Never permit a composer agent to approve its own final output without independent critic and originality checks, and never misrepresent same-model critique (`agent_adversarial_audit`) as independent human verification.

## 5. Data Isolation & Platform Independence
- Synthetic test fixtures must stay strictly inside `tests/fixtures/` and write outputs only to `artifacts/synthetic_smoke/` or temporary test directories — never polluting `knowledge/` or `data/`.
- `src/medtner/` must remain 100% platform-independent with zero imports or path references to `.agents/` or agent runtime internals.
