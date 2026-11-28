# Medtner Beyond — Agent Skills Architecture & Promotion Roadmap

Per Architectural Invariant #5, **only Skills backed by implemented and runnable Python CLI modules are placed in `.agents/skills/`**. Skill statuses are synchronized with `docs/project_status_ledger.yaml`.

## 1. Active Skills — Core Infrastructure & Prototype (`Implemented & Tested`)

| Skill Name | Ticket | Status | Location | Python CLI Module | Primary Test Suite |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `corpus-ingestion` | `MB-001` | `Implemented & Tested` | `.agents/skills/corpus-ingestion/SKILL.md` | `medtner.registry.cli` | `tests/test_raw_immutability.py` |
| `medtner-technique-audit` | `MB-001` | `Implemented & Tested` | `.agents/skills/medtner-technique-audit/SKILL.md` | `medtner.knowledge.cli`, `medtner.evidence.cli` | `tests/test_knowledge_ssot_and_sqlite.py`, `tests/test_evidence_and_coverage.py` |
| `score-rendering` | `MB-001` | `Implemented & Tested` | `.agents/skills/score-rendering/SKILL.md` | `medtner.rendering.cli` | `tests/test_musescore_smoke.py` |
| `regression-evaluation` | `MB-001` / `MB-035B` | `Implemented & Tested` | `.agents/skills/regression-evaluation/SKILL.md` | `medtner.evaluation.cli` | `tests/test_skills_and_platform_independence.py`, `tests/test_mb035_holistic_analysis.py` |
| `score-normalization` | `MB-002.1` | `Implemented & Tested` | `.agents/skills/score-normalization/SKILL.md` | `medtner.corpus.cli` | `tests/test_complex_roundtrip_elements.py`, `tests/test_mb002_1_hardening.py` |
| `motif-lineage-analysis` | `MB-003` | `Implemented & Tested (Single-Work Scope)` | `.agents/skills/motif-lineage-analysis/SKILL.md` | `medtner.motif.cli`, `medtner.motif.lineage` | `tests/test_motif_lineage_mb003.py` |

## 2. Active Skills — Bounded Analysis Prototype (`MB-035A/B`)

| Skill Name | Ticket | Status | Location | Python CLI Module | Verified vs. Deferred Scope |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `holistic-work-analysis` | `MB-035A/B` | `Implemented (Bounded Prototype)` | `.agents/skills/holistic-work-analysis/SKILL.md` | `medtner.analysis.cli` | Verified: bijective event/notehead/span audit, unconditioned seedless discovery, symmetric null models, `WorkMemoryStore` queries, multi-part/movement annotated MusicXML. Deferred: `MB-040`–`MB-090` domain engines & `MB-035C`. |

## 3. Deferred Skills (Not Placed in `.agents/skills/` Until Target Engine & Gate Pass)

| Deferred Skill Name | Target Ticket | Future Python Module | Promotion Prerequisite |
| :--- | :---: | :--- | :--- |
| `harmony-counterpoint-validation` | `MB-040` / `MB-050` | `medtner.harmony.cli` / `medtner.counterpoint.cli` | Independent prototype-vs-accidental harmony timeline, pluralistic framework comparator, and multi-voice counterpoint/idiom solver. |
| `chamber-orchestral-dialogue` | `MB-055` / `MB-160` | `medtner.dialogue.cli` / `medtner.orchestration.cli` | Accompaniment-to-theme promotion detector, violin-piano & solo-orchestra `DialogueState` analyzer, and acoustic masking checks. |
| `form-planning` | `MB-070` | `medtner.form.cli` | `FormGraph` with `why_exists`, counterfactual `removal_cost`, and score-level `CompositionalChoiceStudy` comparator. |
| `expressive-phrasing` | `MB-080` | `medtner.expression.cli` | Continuous `PhraseGraph` / `ExpressionCurve`, joint parameter interaction model, and renderer-drift compensation. |
| `audio-critique` | `MB-090` | `medtner.evaluation.audio_critic` | Historical recording alignment, acoustic feature extractor, and verified multimodal score/audio comprehension probes. |
| `controlled-composition-ab` | `MB-100` | `medtner.composition.ab_cli` | Single-factor (`AB-01`–`06`) & multi-factor (`MF-AB`) counterfactual score/audio generator. |
| `originality-audit` | `MB-110` | `medtner.evaluation.originality` | Exact n-gram, interval-contour, rhythmic-fingerprint, and phrase-alignment corpus originality checks + 6-tier benchmark harness. |
