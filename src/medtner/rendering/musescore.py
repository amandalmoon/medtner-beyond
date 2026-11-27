"""Headless MuseScore Studio CLI wrapper (no GUI automation assumptions)."""

from __future__ import annotations

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from medtner.config import find_musescore_bin
from medtner.exceptions import RenderingError
from medtner.registry.ingest import compute_file_sha256
from medtner.score.musicxml_io import convert_musicxml_to_musescore_voice_compat

SUPPORTED_EXPORT_SUFFIXES: frozenset[str] = frozenset(
    {".pdf", ".mid", ".midi", ".wav", ".mp3", ".musicxml", ".xml", ".mscz", ".png"}
)


@dataclass(frozen=True)
class RenderResult:
    """Metadata and cryptographic digest of a CLI-rendered score artifact."""

    input_path: Path
    output_path: Path
    sha256: str
    size_bytes: int
    musescore_bin: Path
    musescore_version: str


def query_musescore_version(musescore_bin: Path | None = None) -> str:
    """Return the version string reported by MuseScore CLI."""
    binary = find_musescore_bin(musescore_bin)
    proc = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0 and not output:
        raise RenderingError(
            f"MuseScore --version failed with exit code {proc.returncode}: {binary}"
        )
    return output.splitlines()[0].strip() if output else "unknown"


def render_score(
    *,
    input_path: Path,
    output_path: Path,
    musescore_bin: Path | None = None,
    timeout_seconds: int = 120,
) -> RenderResult:
    """Convert a MusicXML/MSCX/MSCZ score via MuseScore CLI (-o) and verify output."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input score does not exist: {input_path}")

    suffix = output_path.suffix.lower()
    if suffix not in SUPPORTED_EXPORT_SUFFIXES:
        raise RenderingError(
            f"Unsupported export extension {suffix!r}. Supported: {sorted(SUPPORTED_EXPORT_SUFFIXES)}"
        )

    binary = find_musescore_bin(musescore_bin)
    version = query_musescore_version(binary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    # Isolated MuseScore 4 C++ MusicXML exporter/importer compatibility layer:
    # Standard MusicXML allows arbitrary xs:string <voice> IDs, whereas MuseScore 4 requires
    # positive integer <voice> numbers. Convert in an ephemeral file only when needed for MuseScore CLI.
    effective_input = input_path
    temp_compat_file: Path | None = None
    if input_path.suffix.lower() in (".musicxml", ".xml"):
        raw_txt = input_path.read_text(encoding="utf-8")
        try:
            xml_r = ET.fromstring(raw_txt)
            has_non_int_voice = any(
                not (v_el.text or "1").strip().isdigit()
                for v_el in xml_r.findall(".//voice")
            )
        except ET.ParseError:
            has_non_int_voice = False

        if has_non_int_voice:
            compat_xml = convert_musicxml_to_musescore_voice_compat(raw_txt)
            fd_path = Path(tempfile.gettempdir()) / f"ms4_compat_{input_path.stem}_{id(raw_txt)}.musicxml"
            fd_path.write_text(compat_xml, encoding="utf-8", newline="\n")
            temp_compat_file = fd_path
            effective_input = fd_path

    try:
        proc = subprocess.run(
            [str(binary), "-o", str(output_path), str(effective_input)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    finally:
        if temp_compat_file is not None and temp_compat_file.exists():
            temp_compat_file.unlink(missing_ok=True)
    if proc.returncode != 0 or not output_path.is_file():
        stderr_snippet = (proc.stderr or proc.stdout or "").strip()
        raise RenderingError(
            f"MuseScore CLI export failed (code {proc.returncode}) for "
            f"{input_path} -> {output_path}: {stderr_snippet}"
        )

    sha256, size_bytes = compute_file_sha256(output_path)
    if size_bytes == 0:
        raise RenderingError(f"MuseScore CLI produced an empty 0-byte file: {output_path}")

    return RenderResult(
        input_path=input_path.resolve(),
        output_path=output_path.resolve(),
        sha256=sha256,
        size_bytes=size_bytes,
        musescore_bin=binary,
        musescore_version=version,
    )
