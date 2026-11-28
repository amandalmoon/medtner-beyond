"""Platform-independent workspace paths and external binary discovery."""

from __future__ import annotations

import os
import shutil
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
