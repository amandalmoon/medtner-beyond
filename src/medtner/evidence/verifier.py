"""Programmatic verifier for verbatim primary-source quotes, line locators, and mediation guards."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from medtner.exceptions import EvidenceVerificationError, RawCorpusTamperError
from medtner.knowledge.models import KnowledgeBundle, SourceRecord
from medtner.registry.ingest import compute_file_sha256

LINE_RANGE_PATTERN = re.compile(r"\blines\s+L(\d+)-L(\d+)\b")
TEXT_SOURCE_SUFFIXES = {".txt", ".md"}
MIN_EXCERPT_CHARS = 25


def extract_verbatim_excerpt(notes: str) -> str | None:
    """Extract the literal `verbatim_excerpt:` line from an EvidenceClaimRecord.notes field."""
    for raw_line in notes.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("verbatim_excerpt:"):
            excerpt = stripped[len("verbatim_excerpt:") :].strip()
            return excerpt if excerpt else None
    return None


def _build_linewrap_tolerant_regex(excerpt: str) -> re.Pattern[str]:
    """Build a strict regex matching verbatim text across soft typewriter line wraps.

    - Whitespace runs in `excerpt` match `\\s+` in the raw slice.
    - Explicit hyphens `-` in `excerpt` match `-(?:\\r?\\n\\s*)?` so compound words wrapped
      across lines (e.g. `pedal-\\npoints`) match `pedal-points` without losing the hyphen.
    - Adjacent ASCII letters inside a word allow an optional soft end-of-line hyphenation
      `(?:-\\r?\\n\\s*)?` (e.g. `coor-\\ndination` -> `coordination`), while rejecting any
      in-line word or character substitution.
    """
    collapsed = " ".join(excerpt.strip().split())
    parts: list[str] = []
    length = len(collapsed)
    for idx, ch in enumerate(collapsed):
        if ch == " ":
            parts.append(r"\s+")
        elif ch == "-":
            parts.append(r"-(?:\r?\n\s*)?")
        else:
            parts.append(re.escape(ch))
            if (
                idx + 1 < length
                and ch.isascii()
                and ch.isalpha()
                and collapsed[idx + 1].isascii()
                and collapsed[idx + 1].isalpha()
            ):
                parts.append(r"(?:-\r?\n\s*)?")
    return re.compile("".join(parts))


def _verify_posthumous_mediation(
    bundle: KnowledgeBundle, sources_by_id: dict[str, SourceRecord]
) -> int:
    mediated_count = 0
    for src in bundle.sources:
        if src.source_type == "posthumous_memoir_or_notes":
            mediated_count += 1
            if src.source_reliability == "high":
                raise EvidenceVerificationError(
                    f"Posthumous source {src.source_id!r} cannot be rated 'high' reliability."
                )
            rationale_lower = src.reliability_rationale.lower()
            if "posthumous" not in rationale_lower or not any(
                kw in rationale_lower
                for kw in ("editorial", "compiled", "never sanctioned", "mediated")
            ):
                raise EvidenceVerificationError(
                    f"Posthumous source {src.source_id!r} lacks explicit editorial mediation "
                    "rationale in reliability_rationale."
                )

    for claim in bundle.claims:
        src = sources_by_id[claim.source_id]
        if (
            src.source_type == "posthumous_memoir_or_notes"
            and claim.claim_certainty == "established"
        ):
            raise EvidenceVerificationError(
                f"Claim {claim.claim_id!r} cites posthumous mediated source {src.source_id!r} "
                "and cannot claim 'established' certainty."
            )
    return mediated_count


def verify_knowledge_evidence_integrity(
    bundle: KnowledgeBundle,
    raw_dir: Path,
) -> dict[str, Any]:
    """Verify local source SHA-256 hashes, verbatim text excerpts, line spans, and mediation rules."""
    bundle.validate_referential_and_epistemic_integrity()
    sources_by_id: dict[str, SourceRecord] = {s.source_id: s for s in bundle.sources}

    mediated_sources_count = _verify_posthumous_mediation(bundle, sources_by_id)

    raw_text_cache: dict[str, list[str]] = {}
    local_sources_verified: list[str] = []
    archival_backlog_sources: list[dict[str, Any]] = []

    for src in sorted(bundle.sources, key=lambda s: s.source_id):
        if src.local_relpath is not None:
            raw_path = raw_dir / src.local_relpath
            if not raw_path.is_file():
                raise RawCorpusTamperError(
                    f"Registered source {src.source_id!r} missing raw file at {raw_path}."
                )
            actual_sha256, _ = compute_file_sha256(raw_path)
            if actual_sha256 != src.sha256:
                raise RawCorpusTamperError(
                    f"SHA-256 mismatch on source {src.source_id!r} ({raw_path}): "
                    f"expected {src.sha256}, got {actual_sha256}."
                )
            local_sources_verified.append(src.source_id)
            if raw_path.suffix.lower() in TEXT_SOURCE_SUFFIXES:
                raw_text_cache[src.source_id] = raw_path.read_text(encoding="utf-8").splitlines()
        elif src.source_type in ("autograph_manuscript", "catalogue_or_archive_register"):
            archival_backlog_sources.append(
                {
                    "source_id": src.source_id,
                    "title": src.title,
                    "archive": src.url_or_archive,
                    "copyright_jurisdiction": src.copyright_jurisdiction,
                }
            )

    verified_quote_records: list[dict[str, Any]] = []
    evidence_type_counts: Counter[str] = Counter()
    certainty_counts: Counter[str] = Counter()

    for claim in sorted(bundle.claims, key=lambda c: c.claim_id):
        evidence_type_counts[claim.evidence_type] += 1
        certainty_counts[claim.claim_certainty] += 1
        src = sources_by_id[claim.source_id]

        if (
            src.source_id in raw_text_cache
            and claim.evidence_type
            in ("author_statement", "scholarly_analysis", "performance_observation")
        ):
            match = LINE_RANGE_PATTERN.search(claim.source_locator)
            if match is None:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} backed by local text source {src.source_id!r} "
                    "must declare an exact 'lines L<start>-L<end>' range in source_locator."
                )
            line_start = int(match.group(1))
            line_end = int(match.group(2))
            lines = raw_text_cache[src.source_id]
            total_lines = len(lines)
            if line_start < 1 or line_end < line_start or line_end > total_lines:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} line range L{line_start}-L{line_end} out of bounds "
                    f"for {src.local_relpath!r} (1..{total_lines})."
                )

            excerpt = extract_verbatim_excerpt(claim.notes)
            if excerpt is None or len(excerpt) < MIN_EXCERPT_CHARS:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} backed by local text source {src.source_id!r} "
                    f"must provide a 'verbatim_excerpt:' of at least {MIN_EXCERPT_CHARS} characters in notes."
                )

            slice_text = "\n".join(lines[line_start - 1 : line_end])
            pattern = _build_linewrap_tolerant_regex(excerpt)
            if pattern.search(slice_text) is None:
                raise EvidenceVerificationError(
                    f"Verbatim excerpt verification failed for claim {claim.claim_id!r} against "
                    f"{src.local_relpath!r} lines L{line_start}-L{line_end}."
                )

            verified_quote_records.append(
                {
                    "claim_id": claim.claim_id,
                    "source_id": src.source_id,
                    "line_start": line_start,
                    "line_end": line_end,
                    "excerpt_char_len": len(excerpt),
                    "evidence_type": claim.evidence_type,
                    "claim_certainty": claim.claim_certainty,
                }
            )

    lit_axis_counts: Counter[str] = Counter()
    score_axis_counts: Counter[str] = Counter()
    for tech in bundle.techniques:
        lit_axis_counts[tech.coverage.literature_verification] += 1
        score_axis_counts[tech.coverage.score_verification] += 1

    return {
        "passed": True,
        "sources_registered": len(bundle.sources),
        "local_sources_sha256_verified": local_sources_verified,
        "posthumous_mediated_sources_count": mediated_sources_count,
        "archival_backlog_sources": archival_backlog_sources,
        "claims_registered": len(bundle.claims),
        "verbatim_text_quotes_verified": len(verified_quote_records),
        "verified_quotes": verified_quote_records,
        "claims_by_evidence_type": dict(sorted(evidence_type_counts.items())),
        "claims_by_certainty": dict(sorted(certainty_counts.items())),
        "literature_verification_axis": dict(sorted(lit_axis_counts.items())),
        "score_verification_axis": dict(sorted(score_axis_counts.items())),
    }


def query_technique_evidence_profile(
    bundle: KnowledgeBundle,
    technique_id: str,
) -> dict[str, Any]:
    """Return structured philosophy/evidence claims and constraints for a technique ID."""
    techniques_by_id = {t.technique_id: t for t in bundle.techniques}
    if technique_id not in techniques_by_id:
        raise KeyError(f"Unknown technique_id: {technique_id!r}")
    tech = techniques_by_id[technique_id]
    claims_by_id = {c.claim_id: c for c in bundle.claims}
    sources_by_id = {s.source_id: s for s in bundle.sources}

    linked_claims: list[dict[str, Any]] = []
    for link in tech.evidence_links:
        claim = claims_by_id[link.claim_id]
        src = sources_by_id[claim.source_id]
        linked_claims.append(
            {
                "claim_id": claim.claim_id,
                "role": link.role,
                "scope_note": link.scope_note,
                "evidence_type": claim.evidence_type,
                "claim_certainty": claim.claim_certainty,
                "source_id": src.source_id,
                "source_type": src.source_type,
                "source_reliability": src.source_reliability,
                "source_locator": claim.source_locator,
                "statement": claim.statement,
                "verbatim_excerpt": extract_verbatim_excerpt(claim.notes),
            }
        )

    return {
        "technique_id": tech.technique_id,
        "name": tech.name,
        "category": tech.category,
        "is_engineering_construct": tech.is_engineering_construct,
        "coverage": tech.coverage.model_dump(mode="json"),
        "applicability_scope": tech.applicability_scope.model_dump(mode="json"),
        "preconditions": list(tech.preconditions),
        "possible_functions": list(tech.possible_functions),
        "avoid_when": list(tech.avoid_when),
        "evidence_links": linked_claims,
        "counterexample_ids": list(tech.counterexample_ids),
    }
