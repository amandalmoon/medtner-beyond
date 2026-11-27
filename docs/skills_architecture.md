# Medtner Beyond — Agent Skills Architecture & Promotion Roadmap

Per Architectural Invariant #4, **only Skills backed by implemented and tested Python CLI modules are placed in `.agents/skills/`**. Unimplemented Skills remain documented here until their target ticket passes its acceptance gate.

## Active Skills (`MB-001` — Implemented & Tested)

| Skill Name | Location | Python CLI Module | Primary Test Suite |
| :--- | :--- | :--- | :--- |
| `corpus-ingestion` | `.agents/skills/corpus-ingestion/SKILL.md` | `medtner.registry.cli` | `tests/test_raw_immutability.py` |
| `medtner-technique-audit` | `.agents/skills/medtner-technique-audit/SKILL.md` | `medtner.knowledge.cli` | `tests/test_knowledge_ssot_and_sqlite.py`, `tests/test_evidence_and_coverage.py` |
| `score-rendering` | `.agents/skills/score-rendering/SKILL.md` | `medtner.rendering.cli` | `tests/test_musescore_smoke.py` |
| `regression-evaluation` | `.agents/skills/regression-evaluation/SKILL.md` | `medtner.evaluation.cli` | `tests/test_skills_and_platform_independence.py` |

## Planned Skills (Deferred — Activate Only When Engine & Tests Land)

| Planned Skill Name | Target Ticket | Planned Python Module | Prerequisite Gate & Promotion Criteria |
| :--- | :--- | :--- | :--- |
| `score-normalization` | `MB-002` | `medtner.corpus.normalize` | Requires `ms3` / MusicXML parser -> `CanonicalScore` v1.0.0 converter + round-trip diff validator. |
| `motif-lineage-analysis` | `MB-003` | `medtner.motif.lineage` | Requires interval/rhythm fingerprints, `NetworkX` lineage graph builder, and precision/recall evaluation on validated Tale. |
| `harmony-counterpoint-validation` | `MB-040` / `MB-050` | `medtner.harmony.cli` / `medtner.counterpoint.cli` | Requires deterministic tonal/Roman-numeral timeline and hard/soft voice-leading & range validators. |
| `form-planning` | `MB-070` | `medtner.form.cli` | Requires `FormGraph` with `why_exists` and counterfactual `removal_cost` checks. |
| `expressive-phrasing` | `MB-080` | `medtner.expression.cli` | Requires measurable phrase-breath, harmonic-arrival-delay, and agogic proxy analyzers. |
| `audio-critique` | `MB-090` | `medtner.evaluation.audio_critic` | Requires reproducible reference audio renderer + spectral/dynamic/masking feature extractor. |
| `originality-audit` | `MB-110` | `medtner.evaluation.originality` | Requires exact note n-gram, interval-contour, rhythmic-fingerprint, and phrase-alignment similarity checks against corpus. |
| `orchestration-dialogue` | `MB-160` | `medtner.orchestration.cli` | Requires solo-orchestra `DialogueState` state machine, transposing score checks, and register-masking analyzer. |
