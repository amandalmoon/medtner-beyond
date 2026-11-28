"""Explicit functional loss taxonomy and diagnostics for symbolic score conversion."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medtner.exceptions import MusicologicalLossError

DiagnosticSeverity = Literal[
    "musicological_critical",
    "analytical_warning",
    "layout_pagination",
    "engraving_only",
]

LossClassification = Literal[
    "preserved_semantic",
    "musicological_critical_loss",
    "analytical_metadata_warning",
    "layout_pagination_stripped",
    "pure_graphical_engraving_stripped",
]

ConversionStage = Literal[
    "parse",
    "normalize",
    "export",
    "reconstruct",
]

# Functional classification table documenting how every non-note formatting/layout construct is treated
FUNCTIONAL_ELEMENT_CLASSIFICATION: dict[str, LossClassification] = {
    # Preserved in CanonicalScore v1.1.0 (NOT engraving-only!)
    "Ottava": "preserved_semantic",
    "octave-shift": "preserved_semantic",
    "Beam": "preserved_semantic",
    "BeamMode": "preserved_semantic",
    "beam": "preserved_semantic",
    "Accidental": "preserved_semantic",
    "accidental": "preserved_semantic",
    "StemDirection": "preserved_semantic",
    "stem": "preserved_semantic",
    "staffMove": "preserved_semantic",
    "Slur": "preserved_semantic",
    "Tie": "preserved_semantic",
    "HairPin": "preserved_semantic",
    "Pedal": "preserved_semantic",
    "Harmony": "preserved_semantic",
    "StaffText": "preserved_semantic",
    "SystemText": "preserved_semantic",
    # Fail-closed critical structures until unfolding/specialized support lands
    "startRepeat": "musicological_critical_loss",
    "endRepeat": "musicological_critical_loss",
    "Volta": "musicological_critical_loss",
    "Jump": "musicological_critical_loss",
    "Marker": "musicological_critical_loss",
    # Page/line pagination metadata (distinct from pixel offsets)
    "LayoutBreak": "layout_pagination_stripped",
    "MeasureNumber": "layout_pagination_stripped",
    # Pure graphical / pixel geometry (true engraving-only)
    "offset": "pure_graphical_engraving_stripped",
    "off2": "pure_graphical_engraving_stripped",
    "pos": "pure_graphical_engraving_stripped",
    "Segment": "pure_graphical_engraving_stripped",
    "minDistance": "pure_graphical_engraving_stripped",
    "userLen": "pure_graphical_engraving_stripped",
    "userLen2": "pure_graphical_engraving_stripped",
    "leadingSpace": "pure_graphical_engraving_stripped",
    "vspacerUp": "pure_graphical_engraving_stripped",
    "vspacerDown": "pure_graphical_engraving_stripped",
    "vspacerFixed": "pure_graphical_engraving_stripped",
    "visible": "pure_graphical_engraving_stripped",
    "print": "pure_graphical_engraving_stripped",
}


class ConversionIssue(BaseModel):
    """Structured record of an unsupported element, structural assumption, or information loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    severity: DiagnosticSeverity
    loss_classification: LossClassification = "analytical_metadata_warning"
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
    """Complete ledger of warnings, critical losses, pagination breaks, and pure graphical tags."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_format: str = Field(min_length=1)
    source_file_sha256: str | None = None
    repeat_inspection_completed: bool = False
    inspected_movement_ids: list[str] = Field(default_factory=list)
    active_repeat_volta_jump_count: int | None = Field(default=None, ge=0)
    issues: list[ConversionIssue] = Field(default_factory=list)
    layout_pagination_tag_counts: dict[str, int] = Field(default_factory=dict)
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
