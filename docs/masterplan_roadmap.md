# Medtner Beyond — Masterplan WBS & Parallel Creative Composition Roadmap

## 1. Guiding Mission
`Medtner Beyond` is **not** a passive style-classification cataloguer or surface-pastiche generator. Its ultimate mission is to study Nikolai Medtner's musical philosophy and compositional principles with strict primary-source and score provenance, and to apply those principles to **generate original motives, evaluate their developmental capacity (`Motivic Generative Potential` $G(m)$), unfold developing variations, and compose structurally inevitable, emotionally persuasive new works** — extending from *Skazka*-scale miniatures and cyclic sonatas to genres Medtner left unfinished or unwritten (Violin Concerto, Symphony).

---

## 2. Core Research & Engineering WBS (`MB-001` – `MB-190`)

| Ticket | Title | Primary Scope & Outputs | Status |
| :---: | :--- | :--- | :---: |
| `MB-001` | Bootstrap evidence-safe repository | Immutable `data/raw/`, YAML SSOT -> read-only SQLite, 5-axis orthogonal coverage, MuseScore CLI smoke | **Done** (`288c402`) |
| `MB-002` / `MB-002.1` | Symbolic vertical slice & targeted hardening | `CanonicalScore v1.2.0` (4-way `Ottava`, beams, accidentals, stems, cross-staff, per-voice hairpins, XSD 4.0, 33-key inventory, `ms3` oracle) | **Done** (`5e3db27`) |
| `MB-003` | Motif lineage prototype (`Op. 26 No. 1`) | Voice-stream fingerprints, candidate transformation DAG, false-positive/counterexample ledger, structural/expressive hooks | **Done** (`c0e7119`) |
| `MB-010` | Philosophy evidence extraction | Ingest & index primary author writings (*The Muse and the Fashion*) + scholarly critique of posthumous *Daily Work* + archive backlog | **Active** |
| `MB-020` | Complete work & edition registry | Reconcile NMG, `medtner.org.uk`, and IMSLP across all 11 `WorkEntityType` classes (including lost 1907 Symphony & fragments) | Planned |
| `MB-030` | Score ingestion expansion | Multi-work DCML *Tales*, Piano Sonatas, Violin Sonatas, and Piano Concertos (with work/cycle-level holdout split & repeat dual-view) | Planned |
| `MB-040` | Harmony & tonality engine | Project `HarmonyTimeline` & `TonalPlan` (chromatic voice-leading, enharmonic pivots, pedals, delayed cadences) | Planned |
| `MB-050` | Counterpoint & piano/violin idiom engine | `VoiceRelation`, invertible counterpoint, inner-voice agency, hand-span & bow/double-stop feasibility | Planned |
| `MB-060` | Rhythm & metric displacement engine | `MetricGrid`, cross-rhythm, hemiola, metric reinterpretation | Planned |
| `MB-070` | Form graph & counterfactual engine | `FormGraph` with `why_exists` and counterfactual `removal_cost` verification | Planned |
| `MB-080` | Expression, musical breath, & dramatic state engine | `PhraseGraph`, `ExpressionCurve`, `DramaturgyCurve` (separating `dynamic_energy`, `density`, and `dramatic_importance`) | Planned |
| `MB-090` | Performance-recording alignment | Historical composer recording alignment (`1946–1950` Medtner recordings) & rubato/voicing proxy extraction | Planned |
| `MB-100` | Motivic Generative Potential & variation engine | Multi-axis vector $G(m) = (g_{\text{transform}}, g_{\text{counterpoint}}, g_{\text{harmonic}}, g_{\text{metric}}, g_{\text{dramatic}}, g_{\text{orchestral}}, g_{\text{memory}})$ + new motif seed synthesis & developing-variation generator | Planned |
| `MB-110` | 8–16 bar original phrase generation | Deterministic symbolic synthesis + independent Structural/Motivic/Performance/Originality critics + rollback revision loop | Planned |
| `MB-120` | 32–64 bar multi-phrase section generation | Long-range breath continuity, harmonic arrival deferral, local vs true climax shaping | Planned |
| `MB-130` | Complete original *Skazka* miniature | 3–5 minute solo piano work (`>= 3` transformation families, long-range recall, human blind listening gate) | Planned |
| `MB-140` / `MB-150` | Single-movement & cyclic Sonata | Sonata-principle thematic synthesis, recapitulatory transformation, cross-movement cyclic recall | Planned |
| `MB-160` / `MB-170` | Orchestral dialogue engine & Piano-Orchestra study | `DialogueState` state machine (`SOLO_LEADS`, `OVERLAP`, `INTERRUPTION`, `WITHDRAWAL`, `TUTTI_SYNTHESIS`) & masking avoidance | Planned |
| `MB-180` | Original Violin Concerto | Synthesis of Medtner violin idiom + concerto dramaturgy + independent orchestration technique | Planned |
| `MB-190` | Original Symphony | Full symphonic organicism without piano crutch, labeled strictly as a new composition derived from studied principles | Planned |

---

## 3. Parallel Micro-Composition Experiment Track (`MC` Series — Mandatory from Motif Transformation Onward)

To verify continuously that musicological research translates into **real compositional capability** rather than remaining isolated analytical metadata, every generative/structural milestone from the motif transformation engine onward MUST run a paired, provenance-tracked micro-composition experiment in `experiments/`:

1. **`MC-01` (Paired with Motif Transformation & `MB-040`/`MB-100` Early Hook)**:
   - **Task**: Synthesize **original** 1–2 bar motif seeds (zero Medtner melodic copying), score their $G(m)$ transformation survival across transposition, inversion, augmentation/diminution, and inner-voice exchange, and realize 4–8 bar developing-variation studies rendered to MusicXML, PDF, MIDI, and WAV.
   - **Mandatory Gates**: `no_exact_corpus_copy` n-gram/interval originality check, `CanonicalScore v1.2.0` round-trip validity, and independent critic review (composer module never approves its own output).
2. **`MC-02` (Paired with `MB-050`–`MB-080` Counterpoint, Breath, & Phrase Engines)**:
   - **Task**: Expand high-$G(m)$ original seeds into 8–16 bar two-to-three-voice piano phrases exhibiting cadential deferral, inner-voice agency, slur/breath articulation, and dynamic shaping (`MB-110` precursor).
3. **`MC-03` (Paired with `MB-070`–`MB-120` Form & Dramaturgy)**:
   - **Task**: 32–64 bar contrasting A–B–A' episode with counterfactual `removal_cost` ablation (proving removing the bridge/retransition degrades formal coherence).
4. **Epistemic & Attribution Invariant for All `MC` Outputs**:
   - Every generated score and audio artifact is stored in `experiments/` / `artifacts/` with full provenance and labeled explicitly as **an original composition study derived from researched compositional principles**, never as a lost or hypothetical work by Nikolai Medtner.
