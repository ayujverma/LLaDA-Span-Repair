"""Span-Verified Mask-and-Regenerate (SV-T2M) for diffusion LM self-correction."""

from .meter import BudgetExhaustedError, ForwardMeter, PhaseStats
from .models.contract import MDMAdapter, MDMBackbone, MDMBatch, TokenSpec
from .models.tiny_mdm import TINY_TOKENS, TinyMDM, TinyMDMConfig, build_tiny_adapter

__version__ = "0.1.0"

__all__ = [
    "BudgetExhaustedError",
    "ForwardMeter",
    "MDMAdapter",
    "MDMBackbone",
    "MDMBatch",
    "PhaseStats",
    "TINY_TOKENS",
    "TinyMDM",
    "TinyMDMConfig",
    "TokenSpec",
    "__version__",
    "build_tiny_adapter",
]
