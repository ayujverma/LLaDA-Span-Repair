"""LLaDA-8B-Instruct adapter implementing the unshifted MDMBackbone contract.

Uses the verified transformers 5.x compatibility shim, native LLaDA
``whole_layer`` activation checkpointing, PEFT LoRA targeting block projections
only (excluding ``model.transformer.ff_out``), and a ``forward_pre_hook`` on
``ff_out`` so full ``[B, L, V]`` logits are never allocated during training or
hidden-state extraction.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from .contract import MDMAdapter, TokenSpec

LORA_TARGET_CANDIDATES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "attn_out",
        "gate_proj",
        "up_proj",
        "down_proj",
        "ff_proj",
        "ff_out",
    }
)


def patch_llada_for_transformers_v5(model_cls: type) -> None:
    """Apply in-memory compatibility fixes for pre-v5 LLaDA remote code on transformers 5.x."""
    if not hasattr(model_cls, "all_tied_weights_keys"):
        model_cls.all_tied_weights_keys = {}  # type: ignore[attr-defined]

    if not getattr(model_cls, "_sv_t2m_init_patched", False):
        orig_init = model_cls.__init__

        def _patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if not hasattr(self, "all_tied_weights_keys"):
                if hasattr(self, "get_expanded_tied_weights_keys"):
                    try:
                        self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(all_submodels=False)
                    except Exception:
                        self.all_tied_weights_keys = {}
                else:
                    self.all_tied_weights_keys = {}

        model_cls.__init__ = _patched_init  # type: ignore[method-assign]
        model_cls._sv_t2m_init_patched = True  # type: ignore[attr-defined]

    if hasattr(model_cls, "tie_weights") and not getattr(model_cls, "_sv_t2m_tie_patched", False):
        sig = inspect.signature(model_cls.tie_weights)
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not accepts_kwargs and "missing_keys" not in sig.parameters:
            orig_tie = model_cls.tie_weights

            def _patched_tie_weights(self, missing_keys=None, recompute_mapping=True, **kwargs):
                return orig_tie(self)

            model_cls.tie_weights = _patched_tie_weights  # type: ignore[method-assign]
        model_cls._sv_t2m_tie_patched = True  # type: ignore[attr-defined]


def get_llada_lm_head(model: nn.Module) -> nn.Module:
    """Locate the vocabulary projection head on LLaDAModelLM (base or PEFT-wrapped)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base.model, "transformer") and hasattr(base.model.transformer, "ff_out"):
        return base.model.transformer.ff_out
    if hasattr(base, "transformer") and hasattr(base.transformer, "ff_out"):
        return base.transformer.ff_out
    if hasattr(base, "lm_head"):
        return base.lm_head
    if hasattr(base, "get_output_embeddings") and base.get_output_embeddings() is not None:
        return base.get_output_embeddings()
    raise RuntimeError("Could not locate output lm_head / ff_out on LLaDA model")


def detect_lora_targets(model: nn.Module, lm_head: nn.Module) -> tuple[list[str], list[str]]:
    """Infer block attention/MLP linear projection names while excluding the output vocab head."""
    found: set[str] = set()
    exclude: list[str] = []
    for name, mod in model.named_modules():
        if mod is lm_head:
            exclude.append(name)
            continue
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in LORA_TARGET_CANDIDATES:
                found.add(leaf)
    if not found:
        raise RuntimeError("Could not detect any LLaDA attention/MLP Linear target modules for LoRA")
    return sorted(found), exclude


def enable_llada_activation_checkpointing(model: nn.Module, enabled: bool = True) -> str:
    """Toggle LLaDA native activation checkpointing and input-embedding grad hook."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    strategy = "whole_layer" if enabled else None

    if hasattr(inner, "set_activation_checkpointing"):
        inner.set_activation_checkpointing(strategy)
        mode = f"llada:{strategy}"
    elif getattr(base, "supports_gradient_checkpointing", False):
        if enabled:
            base.gradient_checkpointing_enable()
        else:
            base.gradient_checkpointing_disable()
        mode = f"hf:{'enabled' if enabled else 'disabled'}"
    else:
        raise RuntimeError(
            f"Model {type(base).__name__} supports neither set_activation_checkpointing nor HF checkpointing"
        )

    if enabled:
        ensure_input_require_grads(base, inner)
    return mode


def ensure_input_require_grads(base: nn.Module, inner: nn.Module | None = None) -> None:
    """Ensure embedding outputs require_grad=True for frozen-base activation checkpointing."""
    if hasattr(base, "enable_input_require_grads"):
        try:
            base.enable_input_require_grads()
            return
        except Exception:
            pass
    inner = inner or getattr(base, "model", base)
    wte = None
    if hasattr(inner, "transformer") and hasattr(inner.transformer, "wte"):
        wte = inner.transformer.wte
    elif hasattr(base, "get_input_embeddings"):
        wte = base.get_input_embeddings()
    if wte is None:
        raise RuntimeError("Could not locate input embedding layer to enable input grads")
    if getattr(wte, "_sv_t2m_grad_hook", False):
        return

    def _make_inputs_require_grad(_module, _args, output):
        if isinstance(output, torch.Tensor) and output.is_floating_point():
            output.requires_grad_(True)

    wte.register_forward_hook(_make_inputs_require_grad)
    wte._sv_t2m_grad_hook = True  # type: ignore[attr-defined]


def load_llada_raw_model(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = True,
) -> nn.Module:
    """Load GSAI-ML/LLaDA-8B-Instruct with transformers 5.x runtime compatibility patches."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_path = str(model_dir)
    config = AutoConfig.from_pretrained(model_path, local_files_only=local_files_only, trust_remote_code=True)
    auto_map = getattr(config, "auto_map", {}) or {}
    class_ref = auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel")
    if class_ref is not None:
        model_cls = get_class_from_dynamic_module(class_ref, model_path, local_files_only=local_files_only)
        patch_llada_for_transformers_v5(model_cls)
        model = model_cls.from_pretrained(
            model_path,
            config=config,
            local_files_only=local_files_only,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            local_files_only=local_files_only,
            trust_remote_code=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    return model.to(device)


def resolve_llada_tokens(
    config: object,
    tokenizer: object,
    *,
    mask_token_id: int | None = None,
) -> TokenSpec:
    """Build TokenSpec dynamically from LLaDA config and tokenizer."""
    vocab_size = int(getattr(config, "vocab_size"))
    unk_id = getattr(tokenizer, "unk_token_id", None)

    resolved_mask = mask_token_id
    if resolved_mask is None:
        resolved_mask = getattr(config, "mask_token_id", None)
    if resolved_mask is None:
        resolved_mask = getattr(tokenizer, "mask_token_id", None)
    if resolved_mask is None and hasattr(tokenizer, "convert_tokens_to_ids"):
        for candidate in ("<|mdm_mask|>", "<mask>", "[MASK]"):
            tid = tokenizer.convert_tokens_to_ids(candidate)
            if tid is not None and tid != unk_id and 0 <= int(tid) < vocab_size:
                resolved_mask = int(tid)
                break
    if resolved_mask is None:
        raise ValueError("Could not resolve mask_token_id from LLaDA config or tokenizer")

    raw_eos = getattr(config, "eos_token_id", None)
    if isinstance(raw_eos, Sequence) and not isinstance(raw_eos, (str, bytes)):
        raw_eos = raw_eos[0] if raw_eos else None
    if raw_eos is None:
        raw_eos = getattr(tokenizer, "eos_token_id", None)
    if raw_eos is None:
        raise ValueError("Could not resolve eos_token_id from LLaDA config or tokenizer")
    eos_id = int(raw_eos)

    raw_pad = getattr(config, "pad_token_id", None)
    if raw_pad is None:
        raw_pad = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(raw_pad) if raw_pad is not None else eos_id

    forbidden = [int(resolved_mask)]
    # Only forbid pad_id as an output token when it is distinct from eos_id.
    if pad_id != eos_id and pad_id not in forbidden:
        forbidden.append(pad_id)

    return TokenSpec(
        mask_token_id=int(resolved_mask),
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        vocab_size=vocab_size,
        forbidden_output_ids=tuple(forbidden),
    )


class LLaDABackbone(nn.Module):
    """Wraps LLaDAModelLM (base or PEFT) to satisfy the MDMBackbone protocol."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.lm_head = get_llada_lm_head(model)
        cfg = getattr(model, "config")
        self.hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "d_model")))
        self.vocab_size = int(cfg.vocab_size)
        self.activation_checkpointing_mode = "none"

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.activation_checkpointing_mode = enable_llada_activation_checkpointing(self.model, enabled=enabled)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run transformer trunk WITHOUT materializing full ``[B, L, V]`` logits."""
        captured: dict[str, torch.Tensor] = {}

        def _capture_and_skip(_module: nn.Module, args: tuple[torch.Tensor, ...]):
            hidden = args[0]
            captured["hidden"] = hidden
            return (hidden[:, :0, :], *args[1:])

        handle = self.lm_head.register_forward_pre_hook(_capture_and_skip)
        try:
            attn = attention_mask.to(dtype=torch.bool) if attention_mask is not None else None
            _ = self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        finally:
            handle.remove()

        if "hidden" not in captured:
            raise RuntimeError("forward_pre_hook on LLaDA output head did not capture hidden states")
        return captured["hidden"]

    def project_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


def build_llada_adapter(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    use_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.0,
    lora_adapter_dir: str | Path | None = None,
    gradient_checkpointing: bool = True,
    local_files_only: bool = True,
    mask_token_id: int | None = None,
):
    """Load LLaDA-8B-Instruct + tokenizer and wrap in ``MDMAdapter``.

    If ``lora_adapter_dir`` is provided, loads saved PEFT LoRA weights from disk
    (using ``is_trainable=use_lora``) instead of initializing a fresh LoRA adapter.
    """
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoTokenizer

    model_path = str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    model = load_llada_raw_model(
        model_path,
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    tokens = resolve_llada_tokens(model.config, tokenizer, mask_token_id=mask_token_id)

    if gradient_checkpointing:
        ckpt_mode = enable_llada_activation_checkpointing(model, enabled=True)
    else:
        ckpt_mode = "none"

    lora_targets: list[str] = []
    lora_excluded: list[str] = []
    loaded_adapter_dir = str(lora_adapter_dir) if lora_adapter_dir is not None else None
    if loaded_adapter_dir is not None:
        model = PeftModel.from_pretrained(
            model,
            loaded_adapter_dir,
            is_trainable=use_lora,
            local_files_only=local_files_only,
        )
    elif use_lora:
        base_head = get_llada_lm_head(model)
        lora_targets, lora_excluded = detect_lora_targets(model, base_head)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha if lora_alpha is not None else lora_r * 2,
            target_modules=lora_targets,
            exclude_modules=lora_excluded or None,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_cfg)

    backbone = LLaDABackbone(model)
    backbone.activation_checkpointing_mode = ckpt_mode
    adapter = MDMAdapter(
        model=backbone,
        tokens=tokens,
        provenance={
            "backbone": "llada-8b-instruct",
            "model_dir": model_path,
            "dtype": str(dtype),
            "use_lora": bool(use_lora or loaded_adapter_dir is not None),
            "lora_adapter_dir": loaded_adapter_dir,
            "lora_r": lora_r if use_lora else 0,
            "lora_targets": lora_targets,
            "lora_excluded": lora_excluded,
            "activation_checkpointing": ckpt_mode,
        },
    )
    return adapter, tokenizer
