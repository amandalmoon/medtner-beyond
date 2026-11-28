---
trigger: always_on
description: Orthogonal evidence separation, epistemic promotion guards, and reference-vs-automated provenance rules.
---

# Evidence & Provenance Integrity Rule

1. Separate `evidence_type`, `source_reliability`, `claim_certainty`, and `applicability_scope` for every musicological or analytical claim. Do not collapse them into a single linear rank.
2. Posthumous student or editorial compilations not sanctioned by Medtner for publication (such as *The Daily Work of the Pianist and Composer*) must explicitly record editorial mediation in `reliability_rationale` rather than being conflated with Medtner's own sanctioned publications (*The Muse and the Fashion*).
3. Every `score_observation` claim and every counterexample must link to at least one `ScoreLocationRecord` carrying `work_id`, `edition_id`, `score_version_id`, `measure_mc_start/end`, and `measure_printed_start/end`.
4. Strictly separate automated surface alignment (`observed_exact_recurrence_candidate`), musicological derivation hypotheses (`plausible_derivation_hypothesis`), verbatim external corpus annotations (`external_corpus_annotation`, e.g. DCML harmony labels), `project_curated_reference` files, and `independent_human_review`. Never auto-promote recurring motifs to `verified_derivation` or `primary_thematic_nucleus` by count, seed name, or `p`-value alone, and never promote `literature_verification` or `score_verification` in `techniques.yaml` to `verified` without linked `supporting` non-hypothesis evidence passing `uv run --locked python -m medtner.knowledge.cli audit`.
