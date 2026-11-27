"""CLI entrypoint for headless MuseScore rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medtner.exceptions import MedtnerError
from medtner.rendering.musescore import query_musescore_version, render_score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medtner.rendering.cli",
        description="Render symbolic scores to PDF/MIDI/WAV via MuseScore CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print detected MuseScore binary path and version.")

    p_export = sub.add_parser("export", help="Export input score to output file.")
    p_export.add_argument("--input", type=Path, required=True)
    p_export.add_argument("--output", type=Path, required=True)
    p_export.add_argument("--musescore-bin", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            ver = query_musescore_version()
            print(json.dumps({"musescore_version": ver}, indent=2))
            return 0
        if args.command == "export":
            res = render_score(
                input_path=args.input,
                output_path=args.output,
                musescore_bin=args.musescore_bin,
            )
            print(
                json.dumps(
                    {
                        "input_path": str(res.input_path),
                        "output_path": str(res.output_path),
                        "sha256": res.sha256,
                        "size_bytes": res.size_bytes,
                        "musescore_bin": str(res.musescore_bin),
                        "musescore_version": res.musescore_version,
                    },
                    indent=2,
                )
            )
            return 0
    except (MedtnerError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
