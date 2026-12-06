"""Span-Verified Mask-and-Regenerate (SV-T2M) for diffusion LM self-correction."""

from .meter import BudgetExhaustedError, ForwardMeter, PhaseStats
from .models.contract import MDMAdapter, MDMBackbone, MDMBatch, TokenSpec
from .models.llada import LLaDABackbone, build_llada_adapter
from .models.tiny_mdm import TINY_TOKENS, TinyMDM, TinyMDMConfig, build_tiny_adapter
from .sampling import (
    OrdinaryConfig,
    OrdinarySampler,
    ReMDMConfSampler,
    ReMDMConfig,
    SamplerResult,
    Span,
    SpanScorer,
    SpanT2MConfig,
    SpanT2MSampler,
    TokenConfidenceSpanScorer,
)

__version__ = "0.1.0"

__all__ = [
    "BudgetExhaustedError",
    "ForwardMeter",
    "LLaDABackbone",
    "MDMAdapter",
    "MDMBackbone",
    "MDMBatch",
    "OrdinaryConfig",
    "OrdinarySampler",
    "PhaseStats",
    "ReMDMConfSampler",
    "ReMDMConfig",
    "SamplerResult",
    "Span",
    "SpanScorer",
    "SpanT2MConfig",
    "SpanT2MSampler",
    "TINY_TOKENS",
    "TinyMDM",
    "TinyMDMConfig",
    "TokenConfidenceSpanScorer",
    "TokenSpec",
    "__version__",
    "build_llada_adapter",
    "build_tiny_adapter",
]
