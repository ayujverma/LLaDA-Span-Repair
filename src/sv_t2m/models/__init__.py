"""Model contracts and lightweight test backbones for SV-T2M."""

from .contract import MDMAdapter, MDMBackbone, MDMBatch, TokenSpec
from .llada import (
    LLaDABackbone,
    build_llada_adapter,
    detect_lora_targets,
    enable_llada_activation_checkpointing,
    get_llada_lm_head,
    load_llada_raw_model,
    patch_llada_for_transformers_v5,
    resolve_llada_tokens,
)
from .tiny_mdm import TINY_TOKENS, TinyMDM, TinyMDMConfig, build_tiny_adapter

__all__ = [
    "LLaDABackbone",
    "MDMAdapter",
    "MDMBackbone",
    "MDMBatch",
    "TINY_TOKENS",
    "TinyMDM",
    "TinyMDMConfig",
    "TokenSpec",
    "build_llada_adapter",
    "build_tiny_adapter",
    "detect_lora_targets",
    "enable_llada_activation_checkpointing",
    "get_llada_lm_head",
    "load_llada_raw_model",
    "patch_llada_for_transformers_v5",
    "resolve_llada_tokens",
]
