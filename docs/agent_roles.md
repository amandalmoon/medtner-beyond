# Medtner Beyond — Multi-Agent Role Specifications & Epistemic Boundaries

These role contracts define separation of duties when orchestrating subagents or multi-pass workflows. Role specifications live in `docs/` rather than inside `src/medtner/` to preserve strict platform independence of the Python engine.

## 1. Currently Backed by Implemented CLI Modules (`v0.5.0`)

1. **`score-editor`** (Backed by `medtner.registry.cli`, `medtner.corpus.cli`, `medtner.rendering.cli`):
   - Manages raw SHA-256 ingestion, `CanonicalScore v1.2.0` normalization across all movements (`movements[0..K-1]`), `measure_mc` vs `measure_printed` verification, W3C MusicXML 4.0 XSD & 13-dimension round-trip checks, and headless MuseScore CLI rendering without mutating `data/raw/`.
2. **`evidence-auditor`** (Backed by `medtner.knowledge.cli`, `medtner.evidence.cli`, `medtner.analysis.cli audit-bundle`, `medtner.evaluation.cli`):
   - Audits SSOT YAML referential/epistemic integrity, derived SQLite freshness (`derived_inputs_sha256`), bijective event/notehead/span accounting, symmetric null-model statistics, hash-bound `StaleReviewResolutionRecord` validity, and ticket-scoped regression gates (`TICKET_GATE_PROFILES`).
   - **Verification Honesty Rule**: Any critique performed by an LLM/subagent is logged strictly as `agent_adversarial_audit`, **never** misrepresented as `independent_human_review`.
3. **`musicologist`** (Bounded deterministic support via `medtner.motif.cli` & `medtner.analysis.cli`; autonomous multi-domain prose planned for `MB-040`–`MB-080`):
   - Formulates pluralistic readings (`functional_tonal`, `medtner_center_encirclement`, `linear_contrapuntal`, etc.) and externalized `project_curated_reference` annotations anchored to exact `CanonicalScore` coordinates and identity-scoped `WorkMemoryStore` queries, never claiming access to Medtner's unrecorded private intentions or auto-promoting surface matches to `verified_derivation`.

## 2. Planned Downstream Creative & Specialist Roles (Not Yet Implemented as Autonomous Engines)

4. **`composer`** (Target: `MC-01`–`MC-03`, `MB-100`–`MB-190` — *Planned*):
   - Synthesizes new motivic seeds, evaluates `CreativeExplorationHypothesis` studies (isolated from historical SSOT promotion), plans decoupled-yet-jointly-balanced expressive trajectories, and generates candidate `CanonicalScore` realizations. **Forbidden from approving its own output.**
5. **`orchestrator`** (Target: `MB-055`, `MB-160`–`MB-190` — *Planned*):
   - Analyses and plans violin-piano (`Op. 44`, `Op. 57`) and solo-orchestra (`Op. 60`, `MB-180`, `MB-190`) dialogue states, shared sub-motives, sustained-tone elisions, and register-masking avoidance.
6. **`performance-critic`** (Target: `MB-050`, `MB-080`, `MB-090`, `MB-110`+ — *Planned*):
   - Evaluates physical playability (hand span, fractional pedalling, bow/double-stop ergonomics), breath/contrast economy, corpus originality, and verified acoustic/multimodal checks independently of `composer`.
