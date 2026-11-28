"""Headless MuseScore CLI smoke test using strictly isolated synthetic fixture (Mod #9)."""

from __future__ import annotations

import pytest

from medtner.config import ProjectPaths, find_musescore_bin
from medtner.exceptions import ToolNotFoundError
from medtner.rendering.musescore import render_score


def test_musescore_cli_exports_isolated_synthetic_pdf_and_midi() -> None:
    try:
        find_musescore_bin()
    except ToolNotFoundError:
        pytest.skip("MuseScore CLI not installed in current runner environment")

    paths = ProjectPaths.from_root()
    fixture = paths.root / "tests/fixtures/synthetic/smoke_2bars.musicxml"
    assert fixture.is_file()

    pdf_out = paths.synthetic_smoke_dir / "smoke_2bars.pdf"
    midi_out = paths.synthetic_smoke_dir / "smoke_2bars.mid"

    pdf_res = render_score(input_path=fixture, output_path=pdf_out)
    midi_res = render_score(input_path=fixture, output_path=midi_out)

    assert pdf_res.output_path.read_bytes().startswith(b"%PDF-")
    assert midi_res.output_path.read_bytes().startswith(b"MThd")
    assert len(pdf_res.sha256) == 64
    assert len(midi_res.sha256) == 64

    # Verify research artifact directories remain completely clean of synthetic/smoke files
    for research_subdir in ("pdf", "midi", "musicxml", "mscx", "audio"):
        leaked_synthetic = [
            p
            for p in (paths.artifacts_dir / research_subdir).iterdir()
            if p.name != ".gitkeep"
            and ("smoke" in p.name.lower() or "synth" in p.name.lower())
        ]
        assert leaked_synthetic == [], (
            f"Synthetic artifact leaked into research directory {research_subdir}: {leaked_synthetic}"
        )
