"""Platform-independent motif fingerprinting, candidate detection, and NetworkX lineage graph engine."""

from medtner import MOTIF_LINEAGE_SCHEMA_VERSION
from medtner.motif.fingerprints import StreamNoteToken, compute_motif_context, extract_voice_note_streams
from medtner.motif.lineage import (
    build_networkx_lineage_graph,
    detect_motif_lineage,
    evaluate_against_benchmark,
    render_motif_lineage_markdown_report,
    verify_motif_four_way_sample_collation,
)
from medtner.motif.models import (
    BenchmarkEvaluationMetrics,
    IndependentReviewRecord,
    MotifBenchmarkCase,
    MotifBenchmarkSet,
    MotifContext,
    MotifFalsePositiveRecord,
    MotifLineageArtifact,
    MotifOccurrence,
    MotifSeedSpec,
    MotifStructuralExpressiveLinks,
    MusicologicalInterpretationNote,
    TransformationEdge,
    TransformationType,
)

__all__ = [
    "MOTIF_LINEAGE_SCHEMA_VERSION",
    "BenchmarkEvaluationMetrics",
    "IndependentReviewRecord",
    "MotifBenchmarkCase",
    "MotifBenchmarkSet",
    "MotifContext",
    "MotifFalsePositiveRecord",
    "MotifLineageArtifact",
    "MotifOccurrence",
    "MotifSeedSpec",
    "MotifStructuralExpressiveLinks",
    "MusicologicalInterpretationNote",
    "StreamNoteToken",
    "TransformationEdge",
    "TransformationType",
    "build_networkx_lineage_graph",
    "compute_motif_context",
    "detect_motif_lineage",
    "evaluate_against_benchmark",
    "extract_voice_note_streams",
    "render_motif_lineage_markdown_report",
    "verify_motif_four_way_sample_collation",
]
