# Medtner Beyond — Masterplan WBS & Parallel Creative Composition Roadmap

## 1. Guiding Mission
`Medtner Beyond` is **not** a passive style-classification cataloguer or surface-pastiche generator. Its ultimate mission is to study Nikolai Medtner's musical philosophy, writings, performances, sketches, and accessible compositions with strict primary-source and score provenance, and to apply those principles to **generate original motives, evaluate their developmental capacity (`Motivic Generative Potential` $G(m)$), unfold developing variations, integrate melody/harmony/rhythm/counterpoint/breath/dialogue, and compose structurally inevitable, emotionally persuasive new works** — extending from *Skazka*-scale miniatures and cyclic sonatas to genres Medtner left unfinished or unwritten (Violin Concerto, Symphony). Technical exactness is a mandatory precondition, never the final artistic success criterion.

> Machine-readable ticket, schema, and capability status is synchronized in `docs/project_status_ledger.yaml`.

---

## 2. Core Research & Engineering WBS (`MB-001` – `MB-190`)

| Ticket | Title | Implemented / Planned Scope & Verified Boundaries | Status |
| :---: | :--- | :--- | :---: |
| `MB-001` | Bootstrap evidence-safe repository | Immutable `data/raw/`, YAML SSOT -> read-only SQLite, 5-axis orthogonal coverage, headless MuseScore CLI smoke | **Implemented & Verified** (`288c402`) |
| `MB-002` / `MB-002.1` | Symbolic vertical slice & targeted hardening | `CanonicalScore v1.2.0` on `Op. 26 No. 1` (`48` mc, `1,019` events, `1,052` noteheads, 4-way `Ottava` `26/26`, beams, stems, cross-staff, per-voice hairpins, XSD 4.0, `ms3` oracle) | **Implemented & Verified** (`e7d368c`) |
| `MB-003` | Motif lineage prototype (`Op. 26 No. 1`) | Curated-seed fingerprints, candidate DAG, false-positive ledger, 1-to-1 bipartite benchmark evaluation, explicit `repeat_verification_status` (single-work in-sample scope) | **Implemented & Verified** (`v0.5.0`) |
| `MB-010` / `MB-010.1` | Philosophy & performance evidence extraction | `17` sources, `21` claims (*The Muse and the Fashion* print scan + Russian *Muza i moda* + `[A.J.S.]` separation, Karpeyev 2014 & EIMC App. 2, RSL mediation); full quote verification requires local research checkout | **Implemented & Verified** (`1ccb5ee`) |
| `MB-020` | Complete work & edition registry | `105` catalogue entities (`82` primary completed works) & `16` edition records reconciled across 11 `WorkEntityType` classes (catalogue metadata only; `1` local score acquired so far) | **Implemented & Verified** (`bdaee0b`) |
| `MB-035A` | Multi-layer graph, memory, & multi-movement core | Non-tree `MultiLayerAnalysisGraph`, identity-scoped `WorkMemoryStore`, hash-bound `StaleReviewResolutionRecord`, SQLite derived-input freshness, `movements[0..K-1]` traversal + movement-2 intentional-error & negative tamper suites (`T-01`–`T-19`) | **Implemented & Verified** (`v0.5.0`) |
| `MB-035B` | Bounded real-score analysis slice (`Op. 26 No. 1`) | Bijective `1,019`-event / `1,052`-notehead audit, unconditioned seedless motif/motor discovery, symmetric IID/Markov + max-`k`-gram null models, multi-part/movement annotated MusicXML, and externalized `project_curated_reference` annotation (`MB-040`–`MB-090`, autonomous prose, and external human expert review remain pending) | **Implemented (Bounded Prototype)** (`v0.5.0`) |
| `MB-030` | Score ingestion & sub-opus unit expansion | Multi-work DCML *Tales*, Piano Sonatas (**Bitzan 2019** Ch. 3), Violin Sonatas (`Op. 21`, `Op. 44`, `Op. 57`), early `Op. 60` sample slices (**Hsu 2012** Ch. 3), `RepeatUnfoldMap` dual-view, and held-out split | Planned |
| `MB-040` | Harmony, tonality, & pluralistic perspective engine | `HarmonyTimeline` & `TonalPlan` (3/7/9th prototypes vs accidental formations, pedal-points, departure-return vs passing color modulation) separated from external DCML labels + harmonic `MC` study | Planned |
| `MB-050` | Counterpoint & piano/violin idiom engine | `VoiceRelation`, multi-voice inner-chord path decomposition, strict invertible counterpoint, `forte solo` vs `forte tous`, fractional pedalling, violin ergonomics + polyphonic `MC` study | Planned |
| `MB-055` | Melody, texture agency, & chamber dialogue engine | `MelodyProfile`, `TextureTimeline` (accompaniment-to-theme promotion), and `EnsembleInteractionTimeline` for Violin Sonatas `Op. 44` & `Op. 57` + early `Op. 60` dialogue sample + duo `MC` study | Planned |
| `MB-060` | Rhythm & metric displacement engine | `MetricGrid`, inverse rhythmic-complexity vs metric-simplicity law (`7/4`, `11/4`), cross-rhythm, hemiola, perceived vs notated meter + rhythmic `MC` study | Planned |
| `MB-070` | Form graph & choice reverse-analysis engine | `FormGraph` (`why_exists`, counterfactual `removal_cost`, vassal-theme hierarchy, cyclic recall) + score-generating `CompositionalChoiceStudy` | Planned |
| `MB-080` | Expression, musical breath, & integrated variable judgment | `PhraseGraph`, `ExpressionCurve`, `DramaturgyCurve`, `JointParameterInteractionSpec`, inward `ppp` high-register apices, and renderer-drift compensation | Planned |
| `MB-090` | Performance alignment & multimodal perception audit | Historical composer recording alignment (`1946–1950`), acoustic-vs-symbolic-vs-renderer separation, and empirical verification of multimodal score/audio comprehension | Planned |
| `MB-035C` | Whole-work integrated 8-Pass analysis verification | End-to-end Pass 1–8 execution across solo, cyclic sonata, and violin-piano works once `MB-040`–`MB-090` engines are implemented and reviewed | Planned (Blocked on `MB-040`–`MB-090`) |
| `MB-100` | Motivic Generative Potential, creative sandbox, & variation engine | Multi-axis profile $G(m)$, decoupled + joint parameter scoring, `CreativeExplorationHypothesis` sandbox, and single-factor (`AB-01`–`06`) + multi-factor (`MF-AB`) composition experiments | Planned |
| `MB-110` / `MB-120` | 8–16 bar phrase & 32–64 bar section generation | Symbolic synthesis + independent Structural/Motivic/Performance/Originality critics + revision loop + safe GUI candidate-diff bridge + 6-tier ablation benchmark | Planned |
| `MB-130` | Complete original *Skazka* miniature | 3–5 minute original solo piano work (`>= 3` transformation families, contrast & breath balance, long-range recall, blind human listening evaluation) | Planned |
| `MB-140` / `MB-150` | Single-movement & cyclic Sonata | Sonata-principle thematic synthesis, recapitulatory transformation, cross-movement cyclic recall (**Bitzan 2019** benchmarks) | Planned |
| `MB-160` / `MB-170` | Orchestral dialogue engine & Piano Concerto Op. 60 study | `DialogueState` machine, full-score vs two-piano collation (**Hsu 2012** Chs. 3–4), acoustic masking avoidance | Planned |
| `MB-180` | Original Violin Concerto | Synthesis of violin idiom (`Op. 44`, `Op. 57`) + concerto dramaturgy + full accessible-corpus gap audit + independent evaluation | Planned |
| `MB-190` | Original Symphony | Full symphonic organicism without piano-idiom transcription crutch, labeled strictly as an original work derived from studied principles | Planned |

---

## 3. Parallel Micro-Composition Track (`MC-01` – `MC-03`) & Governance

- **Current Creative Status**: **`Planned / Untested`** (`composition_engine_implementation = not_implemented`, `creative_transfer_validation = untested`). Existing `CompositionalChoiceStudy` and `CreativeExplorationHypothesis` records in `Op. 26 No. 1` are analytical/experimental plans, **not** executed composition proofs.
- **Planned Parallel Studies**:
  - `MC-01` (`MC-01A` register/dynamic return study, `MC-01B` reharmonization study, `MC-01C` accompaniment/melody role-exchange study): Original 1–2 bar seeds unfolded into 8–16 bar studies with rendered MusicXML/PDF/MIDI/WAV, corpus non-copy checks, and critic/human comparison.
  - `MC-02`: 16–32 bar polyphonic phrase study integrating cadential deferral, inner-voice agency, and breath shaping.
  - `MC-03`: Complete *Skazka*-scale prototype episode with counterfactual `removal_cost` ablation and independent listening evaluation.
- **Strict Governance**:
  1. Unimplemented engines are never masked with hardcoded work prose or unverified LLM filler (`FIX-03`, `PASS-01`).
  2. Statistical null-model rarity (`STAT-01`–`06`), note-level alignment, musicological derivation hypotheses, and compositional importance are tracked on independent axes without auto-promotion (`MOT-05`).
  3. Downstream 6-tier system evaluations keep self-critique and same-model `agent_adversarial_audit` strictly separated from blind human expert adjudication.
