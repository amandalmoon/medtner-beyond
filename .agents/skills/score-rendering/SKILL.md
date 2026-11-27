---
name: score-rendering
description: >-
  Converts MusicXML, MSCX, or MSCZ scores into PDF, MIDI, or WAV artifacts via headless
  MuseScore Studio CLI without GUI automation, returning SHA-256 checksums. Use when rendering
  scores or running notation export checks.
---

# Headless Score Rendering Skill

## Notes
- Uses headless `MuseScore4.exe` CLI (`-o`) auto-detected by `medtner.config.find_musescore_bin` (or `MUSESCORE_BIN` environment variable).
- Keep synthetic smoke outputs inside `artifacts/synthetic_smoke/` and research score renders inside `artifacts/{pdf,midi,audio,musicxml}/`.

## Commands

1. **Check detected MuseScore CLI version**:
   ```powershell
   uv run --locked python -m medtner.rendering.cli version
   ```

2. **Export a symbolic score to PDF / MIDI / WAV**:
   ```powershell
   uv run --locked python -m medtner.rendering.cli export --input <INPUT_SCORE> --output <OUTPUT_ARTIFACT>
   ```

## Validation
```powershell
uv run --locked pytest tests/test_musescore_smoke.py -q
```
