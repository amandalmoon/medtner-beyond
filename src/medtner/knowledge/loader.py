"""Canonical YAML SSOT loader, tree hashing, coverage summary, and JSON Schema export."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from medtner import (
    CANONICAL_SCORE_SCHEMA_VERSION,
    KNOWLEDGE_LEDGER_SCHEMA_VERSION,
    MOTIF_LINEAGE_SCHEMA_VERSION,
    WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION,
)
from medtner.exceptions import SchemaValidationError
from medtner.knowledge.models import (
    CounterexampleRecord,
    EditionRecord,
    EvidenceClaimRecord,
    KnowledgeBundle,
    RenderingRegressionRecord,
    ScoreLocationRecord,
    SourceRecord,
    TechniqueRecord,
    WorkRecord,
)
from medtner.score.models import CanonicalScore

CANONICAL_YAML_RELPATHS: tuple[tuple[str, str], ...] = (
    ("works", "catalogue/works.yaml"),
    ("sources", "catalogue/sources.yaml"),
    ("editions", "catalogue/editions.yaml"),
    ("score_locations", "evidence/score_locations.yaml"),
    ("claims", "evidence/claims.yaml"),
    ("counterexamples", "counterexamples/counterexamples.yaml"),
    ("techniques", "techniques/techniques.yaml"),
)
OPTIONAL_YAML_RELPATHS: tuple[tuple[str, str], ...] = (
    ("rendering_regressions", "evidence/rendering_regressions.yaml"),
)


def _read_yaml_list(path: Path, top_key: str, *, allow_missing: bool = False) -> list[dict[str, Any]]:
    if not path.is_file():
        if allow_missing:
            return []
        raise SchemaValidationError(f"Missing canonical SSOT YAML file: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if not isinstance(raw, dict) or top_key not in raw:
        raise SchemaValidationError(
            f"Canonical file {path} must be a YAML mapping containing top-level key {top_key!r}."
        )
    items = raw[top_key]
    if items is None:
        return []
    if not isinstance(items, list):
        raise SchemaValidationError(
            f"Key {top_key!r} in {path} must map to a YAML list, got {type(items).__name__}."
        )
    return items


def compute_knowledge_tree_sha256(knowledge_dir: Path) -> str:
    """Compute a deterministic cross-platform SHA-256 digest over canonical YAML SSOT files."""
    hasher = hashlib.sha256()
    for _, relpath in CANONICAL_YAML_RELPATHS:
        full_path = knowledge_dir / relpath
        if not full_path.is_file():
            raise SchemaValidationError(f"Missing canonical SSOT YAML file: {full_path}")
        normalized_text = (
            full_path.read_text(encoding="utf-8")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        hasher.update(f"FILE:{relpath}\n".encode("utf-8"))
        hasher.update(normalized_text.encode("utf-8"))
        hasher.update(b"\n---END---\n")
    for _, relpath in OPTIONAL_YAML_RELPATHS:
        full_path = knowledge_dir / relpath
        if full_path.is_file():
            normalized_text = (
                full_path.read_text(encoding="utf-8")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
            )
            hasher.update(f"FILE:{relpath}\n".encode("utf-8"))
            hasher.update(normalized_text.encode("utf-8"))
            hasher.update(b"\n---END---\n")
    return hasher.hexdigest()


def load_knowledge_bundle(knowledge_dir: Path) -> KnowledgeBundle:
    """Load and validate all canonical YAML files into a verified KnowledgeBundle."""
    try:
        bundle = KnowledgeBundle(
            works=[
                WorkRecord.model_validate(x)
                for x in _read_yaml_list(knowledge_dir / "catalogue/works.yaml", "works")
            ],
            sources=[
                SourceRecord.model_validate(x)
                for x in _read_yaml_list(knowledge_dir / "catalogue/sources.yaml", "sources")
            ],
            editions=[
                EditionRecord.model_validate(x)
                for x in _read_yaml_list(knowledge_dir / "catalogue/editions.yaml", "editions")
            ],
            score_locations=[
                ScoreLocationRecord.model_validate(x)
                for x in _read_yaml_list(
                    knowledge_dir / "evidence/score_locations.yaml", "score_locations"
                )
            ],
            claims=[
                EvidenceClaimRecord.model_validate(x)
                for x in _read_yaml_list(knowledge_dir / "evidence/claims.yaml", "claims")
            ],
            counterexamples=[
                CounterexampleRecord.model_validate(x)
                for x in _read_yaml_list(
                    knowledge_dir / "counterexamples/counterexamples.yaml",
                    "counterexamples",
                )
            ],
            rendering_regressions=[
                RenderingRegressionRecord.model_validate(x)
                for x in _read_yaml_list(
                    knowledge_dir / "evidence/rendering_regressions.yaml",
                    "rendering_regressions",
                    allow_missing=True,
                )
            ],
            techniques=[
                TechniqueRecord.model_validate(x)
                for x in _read_yaml_list(
                    knowledge_dir / "techniques/techniques.yaml", "techniques"
                )
            ],
        )
    except ValidationError as exc:
        raise SchemaValidationError(f"Pydantic schema validation failed:\n{exc}") from exc

    bundle.validate_referential_and_epistemic_integrity()
    return bundle


def build_coverage_summary(bundle: KnowledgeBundle, knowledge_tree_sha256: str) -> dict[str, Any]:
    """Build deterministic multi-dimensional coverage manifest from KnowledgeBundle."""
    axis_counts: dict[str, Counter[str]] = {
        "source_accessibility": Counter(),
        "literature_verification": Counter(),
        "score_verification": Counter(),
        "code_implementation": Counter(),
        "regression_verification": Counter(),
    }
    technique_entries: list[dict[str, Any]] = []

    for tech in sorted(bundle.techniques, key=lambda t: t.technique_id):
        cov = tech.coverage
        axis_counts["source_accessibility"][cov.source_accessibility] += 1
        axis_counts["literature_verification"][cov.literature_verification] += 1
        axis_counts["score_verification"][cov.score_verification] += 1
        axis_counts["code_implementation"][cov.code_implementation] += 1
        axis_counts["regression_verification"][cov.regression_verification] += 1

        supporting_count = sum(1 for l in tech.evidence_links if l.role == "supporting")
        qualifying_count = sum(1 for l in tech.evidence_links if l.role == "qualifying_scope")
        counter_link_count = sum(1 for l in tech.evidence_links if l.role == "counterexample")

        technique_entries.append(
            {
                "technique_id": tech.technique_id,
                "name": tech.name,
                "category": tech.category,
                "is_engineering_construct": tech.is_engineering_construct,
                "ontology_status": tech.ontology_status,
                "candidate_subtechniques_count": len(tech.candidate_subtechniques),
                "rule_translation_status": tech.rule_translation_status,
                "coverage": cov.model_dump(mode="json"),
                "supporting_evidence_count": supporting_count,
                "qualifying_evidence_count": qualifying_count,
                "counterexample_count": len(tech.counterexample_ids) + counter_link_count,
                "detector_count": len(tech.detector_modules),
                "generator_count": len(tech.generator_modules),
                "test_count": len(tech.test_paths),
            }
        )

    PRIMARY_CORPUS_ENTITY_TYPES = {
        "published_original_composition",
        "posthumous_edition_work",
        "unpublished_complete_composition",
    }
    work_entity_counts: Counter[str] = Counter(w.entity_type for w in bundle.works)
    primary_corpus_count = sum(
        1 for w in bundle.works if w.entity_type in PRIMARY_CORPUS_ENTITY_TYPES
    )
    non_corpus_witness_count = len(bundle.works) - primary_corpus_count

    return {
        "schema_name": "medtner.technique_coverage_summary",
        "schema_version": KNOWLEDGE_LEDGER_SCHEMA_VERSION,
        "derived_from_knowledge_tree_sha256": knowledge_tree_sha256,
        "project_completion_claim_permitted": False,
        "technique_ontology_closed": False,
        "totals": {
            "works_registered": len(bundle.works),
            "completed_primary_corpus_denominator": primary_corpus_count,
            "non_corpus_process_and_witness_entities": non_corpus_witness_count,
            "works_by_entity_type": dict(sorted(work_entity_counts.items())),
            "sources_registered": len(bundle.sources),
            "editions_registered": len(bundle.editions),
            "claims_registered": len(bundle.claims),
            "counterexamples_registered": len(bundle.counterexamples),
            "rendering_regressions_registered": len(bundle.rendering_regressions),
            "techniques_registered": len(bundle.techniques),
        },
        "orthogonal_axis_counts": {
            axis: dict(sorted(counts.items())) for axis, counts in axis_counts.items()
        },
        "techniques": technique_entries,
    }


def generate_json_schemas() -> dict[str, dict[str, Any]]:
    """Generate deterministic JSON Schemas for CanonicalScore and KnowledgeBundle."""
    score_schema = CanonicalScore.model_json_schema()
    score_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    score_schema["$id"] = (
        f"https://medtner-beyond.local/schemas/canonical_score/{CANONICAL_SCORE_SCHEMA_VERSION}"
    )

    ledger_schema = KnowledgeBundle.model_json_schema()
    ledger_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    ledger_schema["$id"] = (
        f"https://medtner-beyond.local/schemas/knowledge_ledger/{KNOWLEDGE_LEDGER_SCHEMA_VERSION}"
    )

    from medtner.analysis.models import WorkAnalysisBundle
    from medtner.motif.models import MotifLineageArtifact

    motif_schema = MotifLineageArtifact.model_json_schema()
    motif_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    motif_schema["$id"] = (
        f"https://medtner-beyond.local/schemas/motif_lineage/{MOTIF_LINEAGE_SCHEMA_VERSION}"
    )

    analysis_schema = WorkAnalysisBundle.model_json_schema()
    analysis_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    analysis_schema["$id"] = (
        f"https://medtner-beyond.local/schemas/work_analysis_bundle/{WORK_ANALYSIS_BUNDLE_SCHEMA_VERSION}"
    )

    return {
        "canonical_score.schema.json": score_schema,
        "knowledge_ledger.schema.json": ledger_schema,
        "motif_lineage.schema.json": motif_schema,
        "work_analysis_bundle.schema.json": analysis_schema,
    }


def serialize_canonical_json(payload: dict[str, Any]) -> str:
    """Deterministic UTF-8 JSON formatting with trailing newline."""
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
