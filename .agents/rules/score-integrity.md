---
trigger: always_on
description: Multi-movement symbolic score representation, repeat verification status, transposing instruments, and annotation preservation invariants.
---

# Symbolic Score Integrity Rule

1. Never use MIDI as the canonical score representation; enharmonic spelling (`F#` vs `Gb`), voice assignment, tuplets, ties, slurs, dynamics, hairpins, ottavas, and pedaling must be preserved across all movements (`movements[0..K-1]`).
2. Every `CanonicalScore`, `ScoreLocationRecord`, and `ScoreCoordinateSpan` must carry `work_id`, `edition_id`, and `score_version_id`, distinguish monotonic `measure_mc` from human-visible `measure_printed`, and track `event_id` and `note_id` bijectively.
3. Explicitly record `repeat_verification_status` (`verified_repeat_free`, `contains_repeat`, `unknown`, `unfolded_verified`); never assume an unverified score is repeat-free (`0`) when interpreting long-range performance order.
4. Transposing orchestral parts must explicitly declare `chromatic_semitones` and `diatonic_steps` in `TranspositionSpec`, and annotated MusicXML exports (`[medtner-analysis]`) must target the exact `(part_id, staff_number, measure_mc)` while preserving 100% of underlying musical content upon annotation stripping.
