"""Span detector (g_m), PRISM baseline probe, rollout collector, and Stage 3 gate."""

from .gate import (
    ExtractedRolloutFeatures,
    GateTrainConfig,
    evaluate_probes_on_features,
    extract_rollout_features,
    run_detector_gate,
    train_span_and_prism_probes,
)
from .head import (
    PRISMTokenProbe,
    SpanDetectorConfig,
    SpanDetectorHead,
    draft_error_probability,
    load_prism_probe,
    load_span_detector,
    span_bce_loss,
)
from .metrics import compute_auroc, compute_span_hit_at_1, evaluate_detector_scores
from .rollouts import (
    RolloutConfig,
    RolloutRecord,
    collect_rollouts,
    map_bug_to_token_labels,
    read_rollouts,
    write_rollouts,
)

__all__ = [
    "ExtractedRolloutFeatures",
    "GateTrainConfig",
    "PRISMTokenProbe",
    "RolloutConfig",
    "RolloutRecord",
    "SpanDetectorConfig",
    "SpanDetectorHead",
    "collect_rollouts",
    "compute_auroc",
    "compute_span_hit_at_1",
    "draft_error_probability",
    "evaluate_detector_scores",
    "evaluate_probes_on_features",
    "extract_rollout_features",
    "load_prism_probe",
    "load_span_detector",
    "map_bug_to_token_labels",
    "read_rollouts",
    "run_detector_gate",
    "span_bce_loss",
    "train_span_and_prism_probes",
    "write_rollouts",
]
