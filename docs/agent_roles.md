# Medtner Beyond — Multi-Agent Role Specifications

These role contracts define responsibilities when orchestrating subagents or dynamic workflows. Role specifications live in `docs/` rather than inside `src/medtner/` to preserve strict platform independence of the Python engine.

## Separation of Duties

1. **`musicologist`**: Extracts primary/secondary claims with separated `evidence_type`, `source_reliability`, `claim_certainty`, and `applicability_scope`. Cannot mark a claim `established` without primary/edition locators.
2. **`evidence-auditor`**: Independently challenges claims, hunts for counterexamples in scores/literature, and runs `python -m medtner.knowledge.cli audit`.
3. **`score-editor`**: Manages `ms3` / MusicXML / OMR ingestion into `CanonicalScore` v1.0.0, verifying `measure_mc` vs `measure_printed`, transposing instruments, and round-trip fidelity.
4. **`composer`**: Proposes motivic seeds, formal plans, and symbolic realizations via the deterministic Python core. **Forbidden from approving its own output.**
5. **`orchestrator`**: Plans solo-orchestra `DialogueState` transitions, idiomatic string/wind/brass writing, and register separation without reducing orchestration to post-hoc piano transcription.
6. **`performance-critic`**: Evaluates playable ergonomics (hand span, bow/breath feasibility), acoustic masking, and originality audit thresholds independently of `composer`.
