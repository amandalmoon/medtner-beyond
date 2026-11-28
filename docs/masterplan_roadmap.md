# Medtner Beyond — Masterplan WBS & Parallel Creative Composition Roadmap

## 1. Guiding Mission
`Medtner Beyond` is **not** a passive style-classification cataloguer or surface-pastiche generator. Its ultimate mission is to study Nikolai Medtner's musical philosophy and compositional principles with strict primary-source and score provenance, and to apply those principles to **generate original motives, evaluate their developmental capacity (`Motivic Generative Potential` $G(m)$), unfold developing variations, and compose structurally inevitable, emotionally persuasive new works** — extending from *Skazka*-scale miniatures and cyclic sonatas to genres Medtner left unfinished or unwritten (Violin Concerto, Symphony).

---

## 2. Core Research & Engineering WBS (`MB-001` – `MB-190`)

| Ticket | Title | Primary Scope & Priority Literature Integration | Status |
| :---: | :--- | :--- | :---: |
| `MB-001` | Bootstrap evidence-safe repository | Immutable `data/raw/`, YAML SSOT -> read-only SQLite, 5-axis orthogonal coverage, MuseScore CLI smoke | **Done** (`288c402`) |
| `MB-002` / `MB-002.1` | Symbolic vertical slice & targeted hardening | `CanonicalScore v1.2.0` (4-way `Ottava` 26/26 noteheads, secondary beams, accidentals, stems, cross-staff, per-voice hairpins, XSD 4.0, 33-key inventory, `ms3` oracle) | **Done** (`5e3db27`, `e7d368c`) |
| `MB-003` | Motif lineage prototype (`Op. 26 No. 1`) | Voice-stream fingerprints, candidate transformation DAG, false-positive/counterexample ledger, 3-tier epistemic separation, structural/expressive hooks | **Done** (`c0e7119`, `e7d368c`) |
| `MB-010` | Philosophy & performance evidence extraction | *The Muse and the Fashion* (1951 Haverford print scan + Russian *Muza i moda* terms + `[A.J.S.]` separation), Karpeyev (2014) full thesis & EIMC Appendix 2, RSL *Daily Work* mediation critique, priority literature scoping (Bitzan 2019, Hsu 2012) | **Done** (`c2f9d1b`) |
| `MB-020` | Complete work & edition registry | Reconcile NMG/Flamm, `medtner.org.uk`, and EIMC across all 11 `WorkEntityType` classes (Opp. 1–61, 14 Sonatas, 3 Concertos, 3 Violin Sonatas, posthumous works, arrangements, transcriptions, revisions, fragments, unfinished works, lost 1907 Symphony, archival witnesses, and 1959–63 Collected Edition provenance) | **Done** |
| `MB-030` | Score ingestion expansion | Multi-work DCML *Tales*, Piano Sonatas (paired with **Bitzan 2019** Ch. 3 analyses), Violin Sonatas, and Piano Concertos including Op. 60 (paired with **Hsu 2012** Ch. 3 structural map once full text/score collated); work/cycle holdout split & repeat dual-view | **Next** |
| `MB-040` | Harmony & tonality engine | Project `HarmonyTimeline` & `TonalPlan` (chromatic encirclement, prototype vs accidental harmonic formations, pedal-points, departure-and-return vs passing modulation; **Bitzan 2019** Ch. 2.1) | Planned |
| `MB-050` | Counterpoint & piano/violin idiom engine | `VoiceRelation`, invertible counterpoint, polyphonic initial two-note entry projection, `forte solo` vs `forte tous`, fractional/vibrating pedalling (**Karpeyev 2014** Chs. 3 & 6; **Bitzan 2019** Ch. 2.3) + violin bow/double-stop feasibility | Planned |
| `MB-060` | Rhythm & metric displacement engine | `MetricGrid`, inverse rhythmic-complexity vs metric-simplicity law (`7/4`, `11/4`), cross-rhythm, hemiola, metric reinterpretation (**Bitzan 2019** Ch. 2.4) | Planned |
| `MB-070` | Form graph & counterfactual engine | `FormGraph` (`why_exists`, counterfactual `removal_cost`, sonata teleology & vassal-theme hierarchy; **Bitzan 2019** Ch. 3.1; **Hsu 2012** Ch. 3 on Op. 60 *Ballade* cyclic integration) | Planned |
| `MB-080` | Expression, musical breath, & dramatic state engine | `PhraseGraph`, `ExpressionCurve`, `DramaturgyCurve` (`fil rouge`, `al rigore` vs `flessibile`, `energetic` vs `rounded`, `points of rest`, comma gasps; **Karpeyev 2014** Chs. 5–6) + audio timing regression check `REG_AUDIO_TIMING_MS4_GRACE_BEFORE_TUPLET_OP26N01_MC37` | Planned |
| `MB-090` | Performance-recording alignment | Historical composer recording alignment (`1946–1950` Medtner recordings, **Karpeyev 2014** App. 4 discography) & acoustic-vs-symbolic timing drift verification (`REG_AUDIO_TIMING_MS4_GRACE_BEFORE_TUPLET_OP26N01_MC37`) | Planned |
| `MB-100` | Motivic Generative Potential & variation engine | Multi-axis vector $G(m) = (g_{\text{transform}}, g_{\text{counterpoint}}, g_{\text{harmonic}}, g_{\text{metric}}, g_{\text{dramatic}}, g_{\text{orchestral}}, g_{\text{memory}})$ + new motif seed synthesis & developing-variation generator | Planned |
| `MB-110` | 8–16 bar original phrase generation | Deterministic symbolic synthesis + independent Structural/Motivic/Performance/Originality critics + rollback revision loop | Planned |
| `MB-120` | 32–64 bar multi-phrase section generation | Long-range breath continuity, cadential deferral, immediate-repetition variation vs unembellished long-range return, false vs true climax shaping | Planned |
| `MB-130` | Complete original *Skazka* miniature | 3–5 minute solo piano work (`>= 3` transformation families, long-range recall, human blind listening gate) | Planned |
| `MB-140` / `MB-150` | Single-movement & cyclic Sonata | Sonata-principle thematic synthesis, recapitulatory transformation, cross-movement cyclic recall (**Bitzan 2019** analytical benchmarks) | Planned |
| `MB-160` / `MB-170` | Orchestral dialogue engine & Piano-Orchestra study | `DialogueState` state machine (`SOLO_LEADS`, `OVERLAP`, `INTERRUPTION`, `WITHDRAWAL`, `TUTTI_SYNTHESIS`), masking avoidance, and Concerto No. 3 Op. 60 case study (**Hsu 2012** Chs. 3–4) | Planned |
| `MB-180` | Original Violin Concerto | Synthesis of Medtner violin idiom + concerto dramaturgy + independent orchestration technique | Planned |
| `MB-190` | Original Symphony | Full symphonic organicism without piano crutch, labeled strictly as a new composition derived from studied principles | Planned |

---

## 3. Principle-to-Creation Translation & Closed-Loop `MC` Experiment Governance

1. **No Direct Literature-to-Deterministic-Rule Shortcut**:
   - Literature verification (`literature_verification: verified`) establishes philosophical/pedagogical intent, **never** an immediate hard-coded generative rule (`rule_translation_status: literature_only_no_rule`).
   - Before any technique slot activates a generator module (`generator_only` or `detector_and_generator`), it must connect: (a) composer philosophy, (b) empirical score observations across editions (`score_verification`), (c) musical function & applicability conditions, (d) documented counterexamples, and (e) creative validation in an `MC` experiment (`rule_translation_status: score_and_experiment_backed`).
2. **Parallel Micro-Composition Experiment Track (`MC-01` – `MC-03`) & Bidirectional Feedback**:
   - **`MC-01` (Motif Seed & Variation Study)**: Synthesize original 1–2 bar seeds, evaluate $G(m)$, and realize 4–8 bar developing-variation studies (MusicXML/PDF/MIDI/WAV) with strict `no_exact_corpus_copy` checks and independent critic review.
   - **`MC-02` (8–16 Bar Polyphonic Phrase Study)**: Test cadential deferral, inner-voice agency, `forte solo` voicing, comma/slur breath shaping, and pedalling feasibility.
   - **`MC-03` (32–64 Bar Formal Episode)**: Test `fil rouge` pacing, immediate-vs-long-range return handling, and counterfactual `removal_cost` ablation.
   - **Closed-Loop Feedback Mandate**: Every failure mode discovered during `MC-01`–`MC-03` (e.g., mechanical monotony, voice-leading stiffness, unplayable hand distribution, breathless phrasing, or surface pastiche) must be logged back into `knowledge/` (`avoid_when`, `candidate_subtechniques`, or `counterexamples`) to refine upstream analytical and compositional models before scaling to larger forms.
