"""Model contracts and lightweight test backbones for SV-T2M."""

from .contract import MDMAdapter, MDMBackbone, MDMBatch, TokenSpec
from .tiny_mdm import TINY_TOKENS, TinyMDM, TinyMDMConfig, build_tiny_adapter

__all__ = [
    "MDMAdapter",
    "MDMBackbone",
    "MDMBatch",
    "TINY_TOKENS",
    "TinyMDM",
    "TinyMDMConfig",
    "TokenSpec",
    "build_tiny_adapter",
]
