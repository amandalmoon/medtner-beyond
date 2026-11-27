"""Domain exceptions for Medtner Beyond."""

from __future__ import annotations


class MedtnerError(Exception):
    """Base exception for all Medtner Beyond engine errors."""


class RawCorpusCollisionError(MedtnerError):
    """Raised when attempting to overwrite an existing raw corpus file with different bytes."""


class RawCorpusTamperError(MedtnerError):
    """Raised when a registered raw corpus file is missing, modified, or corrupted."""


class SchemaValidationError(MedtnerError):
    """Raised when canonical knowledge or score data violates structural or referential constraints."""


class UnverifiedClaimPromotionError(SchemaValidationError):
    """Raised when a technique or claim is marked verified without required supporting evidence."""


class EvidenceVerificationError(SchemaValidationError):
    """Raised when verbatim excerpts, source line locators, or posthumous mediation guards fail."""


class StaleIndexError(MedtnerError):
    """Raised when the derived SQLite index hash does not match the canonical knowledge SSOT tree."""


class ToolNotFoundError(MedtnerError):
    """Raised when a required external binary (e.g., MuseScore CLI) cannot be located."""


class RenderingError(MedtnerError):
    """Raised when score export/rendering via CLI fails or produces invalid output."""


class MusicologicalLossError(MedtnerError):
    """Raised when score conversion encounters unsupported or lossy musical structures."""


class RoundTripMismatchError(MedtnerError):
    """Raised when original and reconstructed CanonicalScore fail semantic equivalence."""

