"""Programmatic verifier for verbatim quotes, scan/Russian collation, mediation, and rights guards."""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from medtner.exceptions import EvidenceVerificationError, RawCorpusTamperError
from medtner.knowledge.models import KnowledgeBundle, SourceRecord
from medtner.registry.ingest import compute_file_sha256

LINE_RANGE_PATTERN = re.compile(r"\blines\s+L(\d+)-L(\d+)\b")
FOOTNOTE_START_PATTERN = re.compile(r"^\s*\*?\d+\)\s+")
AJS_TAG_PATTERN = re.compile(r"\[A\.J\.S\.?\]")
SCAN_LEAF_PATTERN = re.compile(r"\bleaf\s+(\d+)\b", flags=re.IGNORECASE)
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
    """Build a strict regex matching verbatim text across soft typewriter/PDF line wraps."""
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


def _build_russian_term_regex(ru_term: str) -> re.Pattern[str]:
    """Build a strict Cyrillic matcher accounting for PrimoPDF glyph-space/hyphen artifacts."""
    collapsed = " ".join(ru_term.strip().split())
    parts: list[str] = []
    for ch in collapsed:
        if ch == " ":
            parts.append(r"[\sпцG]+")
        elif ch == "-":
            parts.append(r"[-З\sп]+")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts), flags=re.IGNORECASE)


def _find_ajs_translator_footnote_spans(lines: list[str]) -> list[tuple[int, int, str]]:
    """Locate 1-indexed line ranges of Alfred J. Swan's signed [A.J.S.] footnotes."""
    spans: list[tuple[int, int, str]] = []
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        if FOOTNOTE_START_PATTERN.match(line):
            start_1 = idx + 1
            block_lines = [line]
            end_idx = idx
            while end_idx + 1 < total and lines[end_idx + 1].strip() != "":
                end_idx += 1
                block_lines.append(lines[end_idx])
            joined = "\n".join(block_lines)
            if AJS_TAG_PATTERN.search(joined):
                spans.append((start_1, end_idx + 1, joined))
            idx = end_idx + 1
        else:
            idx += 1
    return spans


def _verify_posthumous_and_unacquired_mediation(
    bundle: KnowledgeBundle, sources_by_id: dict[str, SourceRecord]
) -> dict[str, int]:
    mediated_count = 0
    unacquired_count = 0
    for src in bundle.sources:
        if src.access_status in ("metadata_only", "restricted_archive", "not_acquired"):
            unacquired_count += 1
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
        if src.access_status in ("metadata_only", "restricted_archive", "not_acquired"):
            if claim.claim_certainty == "established":
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} cites unacquired/metadata-only source "
                    f"{src.source_id!r} (access_status={src.access_status!r}) and cannot "
                    "claim 'established' certainty."
                )
            if claim.cited_via_source_id is None:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} cites unacquired/metadata-only source "
                    f"{src.source_id!r} without an acquired cited_via_source_id witness."
                )
            via_src = sources_by_id[claim.cited_via_source_id]
            if via_src.access_status != "acquired_local":
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} cited_via_source_id={via_src.source_id!r} "
                    "must itself have access_status='acquired_local'."
                )
        if src.material_form == "metadata_record" and claim.evidence_type in (
            "author_statement",
            "scholarly_analysis",
            "performance_observation",
        ):
            raise EvidenceVerificationError(
                f"Claim {claim.claim_id!r} anchors substantive {claim.evidence_type!r} "
                f"evidence to metadata_record {src.source_id!r} instead of full text."
            )

    return {
        "posthumous_mediated_sources_count": mediated_count,
        "unacquired_or_metadata_sources_count": unacquired_count,
    }


def verify_knowledge_evidence_integrity(
    bundle: KnowledgeBundle,
    raw_dir: Path,
    *,
    allow_missing_non_redistributable: bool | None = None,
) -> dict[str, Any]:
    """Verify source SHA-256, verbatim quotes, scan/Russian collation, mediation, and rights."""
    bundle.validate_referential_and_epistemic_integrity()
    sources_by_id: dict[str, SourceRecord] = {s.source_id: s for s in bundle.sources}
    allow_public_omission = (
        allow_missing_non_redistributable
        if allow_missing_non_redistributable is not None
        else (os.environ.get("MEDTNER_PUBLIC_CHECKOUT") == "1")
    )

    med_stats = _verify_posthumous_and_unacquired_mediation(bundle, sources_by_id)

    raw_text_cache: dict[str, list[str]] = {}
    raw_fulltext_cache: dict[str, str] = {}
    local_sources_verified: list[str] = []
    omitted_in_public_checkout_sources: list[str] = []
    non_redistributable_local_sources: list[dict[str, Any]] = []
    archival_and_backlog_sources: list[dict[str, Any]] = []

    for src in sorted(bundle.sources, key=lambda s: s.source_id):
        if src.access_status == "unknown" or src.material_form is None:
            raise EvidenceVerificationError(
                f"Canonical source {src.source_id!r} must declare explicit access_status and material_form."
            )
        if not src.rights_note.strip():
            raise EvidenceVerificationError(
                f"Canonical source {src.source_id!r} must record multi-layer rights_note."
            )
        if src.local_relpath is not None:
            raw_path = raw_dir / src.local_relpath
            if not raw_path.is_file():
                if allow_public_omission and src.redistribution_allowed is not True:
                    omitted_in_public_checkout_sources.append(src.source_id)
                    non_redistributable_local_sources.append(
                        {
                            "source_id": src.source_id,
                            "local_relpath": src.local_relpath,
                            "material_form": src.material_form,
                            "license": src.license,
                            "redistribution_allowed": src.redistribution_allowed,
                            "present_in_checkout": False,
                        }
                    )
                    continue
                raise RawCorpusTamperError(
                    f"Registered source {src.source_id!r} missing raw file at {raw_path}."
                )
            actual_sha256, size_bytes = compute_file_sha256(raw_path)
            if actual_sha256 != src.sha256:
                raise RawCorpusTamperError(
                    f"SHA-256 mismatch on source {src.source_id!r} ({raw_path}): "
                    f"expected {src.sha256}, got {actual_sha256}."
                )
            local_sources_verified.append(src.source_id)
            if src.redistribution_allowed is not True:
                non_redistributable_local_sources.append(
                    {
                        "source_id": src.source_id,
                        "local_relpath": src.local_relpath,
                        "material_form": src.material_form,
                        "license": src.license,
                        "redistribution_allowed": src.redistribution_allowed,
                        "size_bytes": size_bytes,
                        "present_in_checkout": True,
                    }
                )
            if raw_path.suffix.lower() in TEXT_SOURCE_SUFFIXES:
                full_text = raw_path.read_text(encoding="utf-8")
                raw_fulltext_cache[src.source_id] = full_text
                raw_text_cache[src.source_id] = full_text.splitlines()
        else:
            archival_and_backlog_sources.append(
                {
                    "source_id": src.source_id,
                    "title": src.title,
                    "access_status": src.access_status,
                    "material_form": src.material_form,
                    "archive_or_url": src.url_or_archive,
                    "copyright_jurisdiction": src.copyright_jurisdiction,
                }
            )

    ajs_footnote_spans: dict[str, list[tuple[int, int, str]]] = {}
    if "SRC_MEDTNER_MUSE_FASHION_1951_SWAN" in raw_text_cache:
        ajs_footnote_spans["SRC_MEDTNER_MUSE_FASHION_1951_SWAN"] = (
            _find_ajs_translator_footnote_spans(
                raw_text_cache["SRC_MEDTNER_MUSE_FASHION_1951_SWAN"]
            )
        )

    scan_ocr_leaves: set[int] = set()
    if "SRC_MUSE_1951_PRINT_SCAN_OCR_PAGES" in raw_fulltext_cache:
        for m_leaf in re.finditer(
            r"=====SCANLEAF\s+(\d+)=====",
            raw_fulltext_cache["SRC_MUSE_1951_PRINT_SCAN_OCR_PAGES"],
        ):
            scan_ocr_leaves.add(int(m_leaf.group(1)))

    verified_quote_records: list[dict[str, Any]] = []
    russian_terms_verified_total = 0
    print_scan_collated_claims_count = 0
    evidence_type_counts: Counter[str] = Counter()
    certainty_counts: Counter[str] = Counter()
    validity_counts: Counter[str] = Counter()

    for claim in sorted(bundle.claims, key=lambda c: c.claim_id):
        evidence_type_counts[claim.evidence_type] += 1
        certainty_counts[claim.claim_certainty] += 1

        if claim.review is None:
            raise EvidenceVerificationError(
                f"Canonical claim {claim.claim_id!r} must include a ClaimReview separating "
                "quote string match from interpretive validity."
            )
        validity_counts[claim.review.interpretation_validity] += 1

        # Determine text witness (direct source or acquired cited_via_source_id)
        witness_source_id = claim.cited_via_source_id or claim.source_id
        witness_src = sources_by_id[witness_source_id]

        if (
            witness_source_id in raw_text_cache
            and claim.evidence_type
            in ("author_statement", "scholarly_analysis", "performance_observation")
        ):
            match = LINE_RANGE_PATTERN.search(claim.source_locator)
            if match is None:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} backed by local text witness {witness_source_id!r} "
                    "must declare an exact 'lines L<start>-L<end>' range in source_locator."
                )
            line_start = int(match.group(1))
            line_end = int(match.group(2))
            lines = raw_text_cache[witness_source_id]
            total_lines = len(lines)
            if line_start < 1 or line_end < line_start or line_end > total_lines:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} line range L{line_start}-L{line_end} out of bounds "
                    f"for {witness_src.local_relpath!r} (1..{total_lines})."
                )

            excerpt = extract_verbatim_excerpt(claim.notes)
            if excerpt is None or len(excerpt) < MIN_EXCERPT_CHARS:
                raise EvidenceVerificationError(
                    f"Claim {claim.claim_id!r} backed by local text witness {witness_source_id!r} "
                    f"must provide a 'verbatim_excerpt:' of at least {MIN_EXCERPT_CHARS} characters in notes."
                )

            slice_text = "\n".join(lines[line_start - 1 : line_end])
            pattern = _build_linewrap_tolerant_regex(excerpt)
            if pattern.search(slice_text) is None:
                raise EvidenceVerificationError(
                    f"Verbatim excerpt verification failed for claim {claim.claim_id!r} against "
                    f"{witness_src.local_relpath!r} lines L{line_start}-L{line_end}."
                )

            # Guard against conflating Alfred J. Swan [A.J.S.] translator notes with Medtner's words
            if (
                claim.source_id == "SRC_MEDTNER_MUSE_FASHION_1951_SWAN"
                and claim.evidence_type == "author_statement"
            ):
                if AJS_TAG_PATTERN.search(excerpt):
                    raise EvidenceVerificationError(
                        f"Claim {claim.claim_id!r} includes translator marker [A.J.S.] in an author_statement."
                    )
                for fn_start, fn_end, fn_text in ajs_footnote_spans.get(
                    "SRC_MEDTNER_MUSE_FASHION_1951_SWAN", []
                ):
                    if not (line_end < fn_start or line_start > fn_end):
                        if pattern.search(fn_text) is not None:
                            raise EvidenceVerificationError(
                                f"Claim {claim.claim_id!r} matches Alfred J. Swan's translator "
                                f"footnote (L{fn_start}-L{fn_end}) rather than Medtner's authorial text."
                            )

                if not claim.review.print_scan_pages:
                    raise EvidenceVerificationError(
                        f"Claim {claim.claim_id!r} from The Muse and the Fashion must record "
                        "1951 Haverford print_scan_pages in review."
                    )
                for pg_entry in claim.review.print_scan_pages:
                    m_lf = SCAN_LEAF_PATTERN.search(pg_entry)
                    if m_lf is not None and scan_ocr_leaves:
                        leaf_no = int(m_lf.group(1))
                        if leaf_no not in scan_ocr_leaves:
                            raise EvidenceVerificationError(
                                f"Claim {claim.claim_id!r} references nonexistent scan leaf {leaf_no}."
                            )
                print_scan_collated_claims_count += 1

            # Verify Russian original terms against ingested Russian text
            if claim.review.russian_original_status == "terms_checked_in_ru_text":
                ru_src_id = claim.review.russian_source_id
                if ru_src_id is None or ru_src_id not in raw_fulltext_cache:
                    raise EvidenceVerificationError(
                        f"Claim {claim.claim_id!r} russian_source_id={ru_src_id!r} is not "
                        "loaded in local raw text cache."
                    )
                ru_full = raw_fulltext_cache[ru_src_id]
                for term_chk in claim.review.russian_terms:
                    ru_pat = _build_russian_term_regex(term_chk.ru)
                    if ru_pat.search(ru_full) is None:
                        raise EvidenceVerificationError(
                            f"Russian original term {term_chk.ru!r} on claim {claim.claim_id!r} "
                            f"not found in {ru_src_id!r}."
                        )
                    russian_terms_verified_total += 1

            verified_quote_records.append(
                {
                    "claim_id": claim.claim_id,
                    "source_id": claim.source_id,
                    "witness_source_id": witness_source_id,
                    "line_start": line_start,
                    "line_end": line_end,
                    "excerpt_char_len": len(excerpt),
                    "evidence_type": claim.evidence_type,
                    "claim_certainty": claim.claim_certainty,
                    "quote_check": claim.review.quote_check,
                    "interpretation_validity": claim.review.interpretation_validity,
                }
            )

    lit_axis_counts: Counter[str] = Counter()
    score_axis_counts: Counter[str] = Counter()
    rule_status_counts: Counter[str] = Counter()
    for tech in bundle.techniques:
        lit_axis_counts[tech.coverage.literature_verification] += 1
        score_axis_counts[tech.coverage.score_verification] += 1
        rule_status_counts[tech.rule_translation_status] += 1

    return {
        "passed": True,
        "verification_mode": (
            "public_checkout_omitted_non_redistributable"
            if omitted_in_public_checkout_sources
            else "full_local_corpus_verified"
        ),
        "verbatim_quotes_fully_verified": len(omitted_in_public_checkout_sources) == 0,
        "sources_registered": len(bundle.sources),
        "local_sources_sha256_verified": local_sources_verified,
        "omitted_in_public_checkout_sources": omitted_in_public_checkout_sources,
        "posthumous_mediated_sources_count": med_stats["posthumous_mediated_sources_count"],
        "unacquired_or_metadata_sources_count": med_stats["unacquired_or_metadata_sources_count"],
        "non_redistributable_local_sources": non_redistributable_local_sources,
        "archival_backlog_sources": archival_and_backlog_sources,
        "claims_registered": len(bundle.claims),
        "verbatim_text_quotes_verified": len(verified_quote_records),
        "print_scan_collated_claims_count": print_scan_collated_claims_count,
        "russian_terms_verified_count": russian_terms_verified_total,
        "ajs_translator_footnotes_indexed": len(
            ajs_footnote_spans.get("SRC_MEDTNER_MUSE_FASHION_1951_SWAN", [])
        ),
        "rendering_regressions_registered": len(bundle.rendering_regressions),
        "verified_quotes": verified_quote_records,
        "claims_by_evidence_type": dict(sorted(evidence_type_counts.items())),
        "claims_by_certainty": dict(sorted(certainty_counts.items())),
        "claims_by_interpretation_validity": dict(sorted(validity_counts.items())),
        "literature_verification_axis": dict(sorted(lit_axis_counts.items())),
        "score_verification_axis": dict(sorted(score_axis_counts.items())),
        "rule_translation_status_counts": dict(sorted(rule_status_counts.items())),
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
                "cited_via_source_id": claim.cited_via_source_id,
                "source_type": src.source_type,
                "source_reliability": src.source_reliability,
                "access_status": src.access_status,
                "source_locator": claim.source_locator,
                "statement": claim.statement,
                "verbatim_excerpt": extract_verbatim_excerpt(claim.notes),
                "review": claim.review.model_dump(mode="json") if claim.review else None,
            }
        )

    return {
        "technique_id": tech.technique_id,
        "name": tech.name,
        "category": tech.category,
        "is_engineering_construct": tech.is_engineering_construct,
        "ontology_status": tech.ontology_status,
        "candidate_subtechniques": list(tech.candidate_subtechniques),
        "rule_translation_status": tech.rule_translation_status,
        "coverage": tech.coverage.model_dump(mode="json"),
        "applicability_scope": tech.applicability_scope.model_dump(mode="json"),
        "preconditions": list(tech.preconditions),
        "possible_functions": list(tech.possible_functions),
        "avoid_when": list(tech.avoid_when),
        "evidence_links": linked_claims,
        "counterexample_ids": list(tech.counterexample_ids),
    }
