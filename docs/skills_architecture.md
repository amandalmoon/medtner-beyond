# Medtner Beyond — Agent Skills Architecture & Promotion Roadmap

Per Architectural Invariant #5, **only Skills backed by implemented and tested Python CLI modules are placed in `.agents/skills/`**. Unimplemented Skills remain documented here until their target ticket passes its acceptance gate.

## Active Skills (`MB-001`, `MB-002.1`, `MB-003`, & `MB-035B` — Implemented & Tested)

| Skill Name | Ticket | Location | Python CLI Module | Primary Test Suite |
| :--- | :---: | :--- | :--- | :--- |
| `corpus-ingestion` | `MB-001` | `.agents/skills/corpus-ingestion/SKILL.md` | `medtner.registry.cli` | `tests/test_raw_immutability.py` |
| `medtner-technique-audit` | `MB-001` | `.agents/skills/medtner-technique-audit/SKILL.md` | `medtner.knowledge.cli` | `tests/test_knowledge_ssot_and_sqlite.py`, `tests/test_evidence_and_coverage.py` |
| `score-rendering` | `MB-001` | `.agents/skills/score-rendering/SKILL.md` | `medtner.rendering.cli` | `tests/test_musescore_smoke.py` |
| `regression-evaluation` | `MB-001` | `.agents/skills/regression-evaluation/SKILL.md` | `medtner.evaluation.cli` | `tests/test_skills_and_platform_independence.py` |
| `score-normalization` | `MB-002.1` | `.agents/skills/score-normalization/SKILL.md` | `medtner.corpus.cli` | `tests/test_complex_roundtrip_elements.py`, `tests/test_mb002_1_hardening.py` |
| `motif-lineage-analysis` | `MB-003` | `.agents/skills/motif-lineage-analysis/SKILL.md` | `medtner.motif.cli`, `medtner.motif.lineage` | `tests/test_motif_lineage_mb003.py` |
| `holistic-work-analysis` | `MB-035B` | `.agents/skills/holistic-work-analysis/SKILL.md` | `medtner.analysis.cli` | `tests/test_mb035_holistic_analysis.py` |

## Planned Skills (Deferred — Activate Only When Engine & Tests Land)

| Planned Skill Name | Target Ticket | Planned Python Module | Prerequisite Gate & Promotion Criteria |
| :--- | :--- | :--- | :--- |
| `harmony-counterpoint-validation` | `MB-040` / `MB-050` | `medtner.harmony.cli` / `medtner.counterpoint.cli` | Requires deterministic prototype-vs-accidental harmony timeline, pluralistic framework tags, and voice-leading/idiom validators. |
| `chamber-orchestral-dialogue` | `MB-055` / `MB-160` | `medtner.dialogue.cli` / `medtner.orchestration.cli` | Requires accompaniment-to-theme promotion detector, violin-piano & solo-orchestra `DialogueState` analyzer, and masking checks. |
| `form-planning` | `MB-070` | `medtner.form.cli` | Requires `FormGraph` with `why_exists`, counterfactual `removal_cost`, and `CompositionalChoiceStudy` comparator. |
| `expressive-phrasing` | `MB-080` | `medtner.expression.cli` | Requires measurable phrase-breath, decoupled/joint parameter interaction model, and renderer-drift compensation. |
| `audio-critique` | `MB-090` | `medtner.evaluation.audio_critic` | Requires recording alignment, acoustic feature extractor, and verified multimodal score-image/audio comprehension benchmarks. |
| `controlled-composition-ab` | `MB-100` | `medtner.composition.ab_cli` | Requires single-factor (`AB-01`–`06`) & multi-factor (`MF-AB`) counterfactual generator with deadpan-vs-expressive separation. |
| `originality-audit` | `MB-110` | `medtner.evaluation.originality` | Requires exact note n-gram, interval-contour, rhythmic-fingerprint, and phrase-alignment corpus checks + 6-tier evaluation harness. |
