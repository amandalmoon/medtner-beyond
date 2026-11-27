---
trigger: always_on
description: Symbolic score representation, transposing instruments, and edition traceability invariants.
---

# Symbolic Score Integrity Rule

1. Never use MIDI as the canonical score representation; enharmonic spelling (`F#` vs `Gb`), voice assignment, tuplets, ties, slurs, dynamics, and pedaling must be preserved.
2. Every `CanonicalScore` and `ScoreLocationRecord` must carry `edition_id` and `score_version_id`, and distinguish monotonic `measure_mc` from human-visible `measure_printed`.
3. Transposing orchestral parts must explicitly declare `chromatic_semitones` and `diatonic_steps` in `TranspositionSpec`, keeping both `written_pitch` and `sounding_pitch` consistent.
4. All symbolic time offsets and durations in `CanonicalScore` must use exact rational quarter-note fractions (`RationalTime`), never floating-point approximations.
