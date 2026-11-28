---
name: score-rendering
description: >-
  Converts MusicXML, MSCX, or MSCZ scores into PDF, MIDI, or WAV artifacts via headless
  MuseScore Studio CLI without GUI automation, returning SHA-256 checksums.
---

# Headless Score Rendering Skill

## Notes & Boundaries
- Uses headless `MuseScore4` CLI (`-o`) auto-detected by `medtner.config.find_musescore_bin` (or `MUSESCORE_BIN` environment variable; skipped cleanly with explicit notice on CI runners lacking MuseScore).
- Separate raw/canonical reference renders, `[medtner-analysis]` annotated score renders, and future creative candidate renders; keep synthetic smoke outputs inside `artifacts/synthetic_smoke/`.
- Separate external renderer quirks (logged in `knowledge/evidence/rendering_regressions.yaml`, such as `REG_AUDIO_TIMING_MS4_GRACE_BEFORE_TUPLET_OP26N01_MC37`) from symbolic `CanonicalScore` coordinates and human performance interpretation.

## Commands

1. **Check detected MuseScore CLI version**:
   ```powershell
   uv run --locked python -m medtner.rendering.cli version
   ```

2. **Export a symbolic score (per movement) to PDF / MIDI / WAV**:
   ```powershell
   uv run --locked python -m medtner.rendering.cli export --input <INPUT_SCORE> --output <OUTPUT_ARTIFACT>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_musescore_smoke.py -q
```
