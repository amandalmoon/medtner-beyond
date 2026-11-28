"""Platform-independent workspace paths and external binary discovery."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from medtner.exceptions import ToolNotFoundError

DEFAULT_WINDOWS_MUSESCORE_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"),
    Path(r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe"),
)

DEFAULT_WINDOWS_SOUNDFONT_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files\MuseScore 4\sound\MS Basic.sf3"),
    Path(r"C:\Program Files\MuseScore 3\sound\MuseScore_General.sf3"),
)


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved directory layout for a Medtner Beyond repository."""

    root: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> ProjectPaths:
        if root is not None:
            resolved = Path(root).resolve()
        elif env_root := os.environ.get("MEDTNER_PROJECT_ROOT"):
            resolved = Path(env_root).resolve()
        else:
            # Default: two levels above src/medtner/config.py
            resolved = Path(__file__).resolve().parents[2]
        return cls(root=resolved)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def raw_manifest_path(self) -> Path:
        return self.raw_dir / "manifest.json"

    @property
    def registry_dir(self) -> Path:
        return self.data_dir / "registry"

    @property
    def sqlite_index_path(self) -> Path:
        if override := os.environ.get("MEDTNER_INDEX_PATH"):
            p = Path(override)
            return p if p.is_absolute() else (self.root / p)
        return self.registry_dir / "medtner_index.sqlite"

    @property
    def canonical_scores_dir(self) -> Path:
        return self.data_dir / "canonical"

    @property
    def annotations_dir(self) -> Path:
        return self.data_dir / "annotations"

    @property
    def analyses_dir(self) -> Path:
        return self.data_dir / "analyses"

    @property
    def audio_data_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def splits_dir(self) -> Path:
        return self.data_dir / "splits"

    @property
    def knowledge_dir(self) -> Path:
        return self.root / "knowledge"

    @property
    def catalogue_dir(self) -> Path:
        return self.knowledge_dir / "catalogue"

    @property
    def evidence_dir(self) -> Path:
        return self.knowledge_dir / "evidence"

    @property
    def techniques_dir(self) -> Path:
        return self.knowledge_dir / "techniques"

    @property
    def counterexamples_dir(self) -> Path:
        return self.knowledge_dir / "counterexamples"

    @property
    def coverage_dir(self) -> Path:
        return self.knowledge_dir / "coverage"

    @property
    def schemas_dir(self) -> Path:
        return self.knowledge_dir / "schemas"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def synthetic_smoke_dir(self) -> Path:
        return self.artifacts_dir / "synthetic_smoke"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"


def find_musescore_bin(explicit_path: Path | str | None = None) -> Path:
    """Locate the MuseScore Studio CLI executable without GUI assumptions."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    if env_bin := os.environ.get("MUSESCORE_BIN"):
        candidates.append(Path(env_bin))
    for cmd_name in ("MuseScore4", "musescore4", "musescore", "mscore"):
        if which_hit := shutil.which(cmd_name):
            candidates.append(Path(which_hit))
    candidates.extend(DEFAULT_WINDOWS_MUSESCORE_PATHS)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise ToolNotFoundError(
        "MuseScore executable not found. Set MUSESCORE_BIN or install MuseScore Studio 4."
    )


def find_default_soundfont(explicit_path: Path | str | None = None) -> Path | None:
    """Locate the bundled reference SoundFont if available."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    if env_sf := os.environ.get("DEFAULT_SOUNDFONT"):
        candidates.append(Path(env_sf))
    candidates.extend(DEFAULT_WINDOWS_SOUNDFONT_PATHS)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def assert_safe_output_path(
    output_path: Path,
    paths: ProjectPaths,
    *,
    input_paths: Sequence[Path] = (),
    is_synthetic_fixture: bool = False,
) -> Path:
    """Enforce output write boundaries: forbid mutating data/raw/, derived SQLite, input files, or polluting research dirs with synthetic data."""
    resolved = output_path.resolve()
    raw_root = paths.raw_dir.resolve()
    if resolved == raw_root or raw_root in resolved.parents:
        raise ValueError(
            f"Refusing write inside immutable raw corpus directory ({raw_root}): {output_path}"
        )

    sqlite_target = paths.sqlite_index_path.resolve()
    reg_root = paths.registry_dir.resolve()
    if resolved == sqlite_target or (
        (resolved == reg_root or reg_root in resolved.parents)
        and resolved.suffix.lower() in (".sqlite", ".db", ".sqlite-wal", ".sqlite-shm")
    ):
        raise ValueError(
            f"Refusing direct write to derived SQLite index path: {output_path}"
        )

    for inp in input_paths:
        if inp is not None and resolved == inp.resolve():
            raise ValueError(
                f"Refusing in-place overwrite of input file {inp} as output path."
            )

    if is_synthetic_fixture:
        protected_research_roots = (
            paths.knowledge_dir.resolve(),
            paths.canonical_scores_dir.resolve(),
            paths.annotations_dir.resolve(),
            paths.analyses_dir.resolve(),
        )
        for p_root in protected_research_roots:
            if resolved == p_root or p_root in resolved.parents:
                raise ValueError(
                    f"Refusing to write synthetic fixture output into research directory {p_root}: {output_path}"
                )

    return resolved

