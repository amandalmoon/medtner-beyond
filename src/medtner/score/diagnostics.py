"""Explicit diagnostics and loss accounting for symbolic score parsing, normalization, and export."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medtner.exceptions import MusicologicalLossError

DiagnosticSeverity = Literal[
    "musicological_critical",
    "analytical_warning",
    "engraving_only",
]

ConversionStage = Literal[
    "parse",
    "normalize",
    "export",
    "reconstruct",
]


class ConversionIssue(BaseModel):
    """Structured record of an unsupported element, structural assumption, or information loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    severity: DiagnosticSeverity
    stage: ConversionStage
    element_tag: str = Field(min_length=1)
    message: str = Field(min_length=1)
    part_id: str | None = None
    staff_number: int | None = None
    voice_id: str | None = None
    measure_mc: int | None = None
    measure_printed: str | None = None
    onset_in_measure_qn: str | None = None


class ConversionDiagnostics(BaseModel):
    """Complete ledger of warnings, critical losses, and stripped engraving tags for one conversion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_format: str = Field(min_length=1)
    source_file_sha256: str | None = None
    issues: list[ConversionIssue] = Field(default_factory=list)
    engraving_only_tag_counts: dict[str, int] = Field(default_factory=dict)

    @property
    def critical_issues(self) -> list[ConversionIssue]:
        return [i for i in self.issues if i.severity == "musicological_critical"]

    @property
    def analytical_warnings(self) -> list[ConversionIssue]:
        return [i for i in self.issues if i.severity == "analytical_warning"]

    @property
    def has_musicological_loss(self) -> bool:
        return len(self.critical_issues) > 0

    def assert_no_musicological_loss(self) -> None:
        """Fail closed if any musicologically critical information was lost or unsupported."""
        crit = self.critical_issues
        if crit:
            formatted = "; ".join(
                f"[{c.code} at mc={c.measure_mc}, part={c.part_id}, tag=<{c.element_tag}>] {c.message}"
                for c in crit
            )
            raise MusicologicalLossError(
                f"Refusing silent musicological information loss ({len(crit)} critical issue(s)): "
                f"{formatted}"
            )
