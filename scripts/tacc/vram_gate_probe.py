"""5-minute 40 GB A100 VRAM gate for LLaDA-8B-Instruct (bf16 + LoRA r=16 + sliced lm_head).

Verifies the mandatory 40 GB A100 memory budget rules before Stage 1+ runs:
1. bf16 base weights + LoRA (r=16) + fp32 2-layer MLP span detector head
2. Activation/gradient checkpointing enabled
3. Sliced lm_head (only masked loss positions projected, never full [B, L, V])
4. no_grad Pass 1 + sequential .backward() with target peak VRAM < 28 GiB at L <= 512
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _patch_llada_for_transformers_v5(model_cls: type) -> None:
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


def _load_llada_model(model_dir: Path, device: torch.device) -> nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    auto_map = getattr(config, "auto_map", {}) or {}
    class_ref = auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel")
    if class_ref is not None:
        model_cls = get_class_from_dynamic_module(class_ref, str(model_dir), local_files_only=True)
        _patch_llada_for_transformers_v5(model_cls)
        model = model_cls.from_pretrained(
            str(model_dir),
            config=config,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            config=config,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
    return model.to(device)


def _enable_llada_activation_checkpointing(model: nn.Module) -> str:
    """Enable activation checkpointing and input grads on LLaDA or standard HF models."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", base)
    mode = "none"
    if hasattr(inner, "set_activation_checkpointing"):
        inner.set_activation_checkpointing("whole_layer")
        mode = "llada:whole_layer"
    elif getattr(base, "supports_gradient_checkpointing", False):
        base.gradient_checkpointing_enable()
        mode = "hf:gradient_checkpointing"
    else:
        raise RuntimeError(f"Model {type(base).__name__} has neither set_activation_checkpointing nor HF checkpointing")

    # Ensure inputs into the first checkpointed block require grad when base weights are frozen.
    if hasattr(base, "enable_input_require_grads"):
        try:
            base.enable_input_require_grads()
            return mode
        except Exception:
            pass
    wte = None
    if hasattr(inner, "transformer") and hasattr(inner.transformer, "wte"):
        wte = inner.transformer.wte
    elif hasattr(base, "get_input_embeddings"):
        wte = base.get_input_embeddings()
    if wte is None:
        raise RuntimeError("Could not locate input embedding layer to enable input grads")

    def _make_inputs_require_grad(_module, _args, output):
        if isinstance(output, torch.Tensor) and output.is_floating_point():
            output.requires_grad_(True)

    wte.register_forward_hook(_make_inputs_require_grad)
    return mode


def _get_lm_head(model: nn.Module) -> nn.Module:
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


def _detect_lora_targets(model: nn.Module, lm_head: nn.Module) -> tuple[list[str], list[str]]:
    """Infer attention/MLP linear projection leaf names and exclude the output vocab head."""
    candidate_names = {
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
    found: set[str] = set()
    exclude: list[str] = []
    for name, mod in model.named_modules():
        if mod is lm_head:
            exclude.append(name)
            continue
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in candidate_names:
                found.add(leaf)
    if not found:
        raise RuntimeError("Could not detect any LLaDA attention/MLP Linear target modules for LoRA")
    return sorted(found), exclude


def _extract_backbone_hidden(
    model: nn.Module,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run transformer trunk WITHOUT materializing full [B, L, V] logits on lm_head."""
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_skip(_module: nn.Module, args: tuple[torch.Tensor, ...]):
        hidden = args[0]
        captured["hidden"] = hidden
        return (hidden[:, :0, :], *args[1:])

    handle = lm_head.register_forward_pre_hook(_capture_and_skip)
    try:
        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        handle.remove()

    if "hidden" not in captured:
        raise RuntimeError("forward_pre_hook on output head did not capture hidden states")
    return captured["hidden"]


def run_vram_gate(
    *,
    model_dir: Path,
    seq_len: int,
    micro_batch: int,
    lora_r: int,
    max_peak_gib: float,
    out_json: Path | None,
) -> dict:
    from peft import LoraConfig, TaskType, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("vram_gate_probe requires a CUDA GPU")

    torch.cuda.init()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    _ = torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    model = _load_llada_model(model_dir, device)
    ckpt_mode = _enable_llada_activation_checkpointing(model)

    base_lm_head = _get_lm_head(model)
    targets, exclude = _detect_lora_targets(model, base_lm_head)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=targets,
        exclude_modules=exclude or None,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    lm_head = _get_lm_head(model)
    hidden_size = int(getattr(model.config, "hidden_size", getattr(model.config, "d_model")))
    vocab_size = int(model.config.vocab_size)
    span_head = nn.Sequential(
        nn.Linear(hidden_size, 256),
        nn.GELU(),
        nn.Linear(256, 1),
    ).to(device=device, dtype=torch.float32)

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(span_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)

    input_ids = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
    targets_ids = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
    attn_mask = torch.ones((micro_batch, seq_len), dtype=torch.bool, device=device)
    loss_mask = torch.zeros((micro_batch, seq_len), dtype=torch.bool, device=device)
    loss_mask[:, seq_len // 2 :] = True

    # Pass 1: no_grad rollout + span head pooling check (zero autograd graph held).
    with torch.no_grad():
        h_draft = _extract_backbone_hidden(model, lm_head, input_ids, attn_mask)
        span_pooled = h_draft.view(micro_batch, seq_len // 16, 16, hidden_size).mean(dim=2).float()
        span_logits = span_head(span_pooled).squeeze(-1)
        _ = torch.sigmoid(span_logits)
    del h_draft, span_pooled, span_logits

    # Pass 2: sequential repair backward with sliced lm_head on masked positions ONLY.
    optimizer.zero_grad(set_to_none=True)
    h_rep = _extract_backbone_hidden(model, lm_head, input_ids, attn_mask)
    sel_hidden = h_rep[loss_mask]
    sel_logits = lm_head(sel_hidden)
    loss_rep = F.cross_entropy(sel_logits.float(), targets_ids[loss_mask])
    loss_rep.backward()
    lora_grad_nonzero = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for n, p in model.named_parameters()
        if "lora_" in n and p.requires_grad
    )
    if not lora_grad_nonzero:
        raise RuntimeError("LoRA parameters received zero gradients after Pass 2 backward")

    # Pass 3: decoupled detector backward after graph 2 is freed.
    h_det = _extract_backbone_hidden(model, lm_head, input_ids, attn_mask)
    det_pooled = h_det.view(micro_batch, seq_len // 16, 16, hidden_size).mean(dim=2).float()
    det_logits = span_head(det_pooled).squeeze(-1)
    det_targets = torch.zeros_like(det_logits)
    loss_det = F.binary_cross_entropy_with_logits(det_logits, det_targets)
    loss_det.backward()

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)

    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    passed = peak_alloc_gib < max_peak_gib

    report = {
        "passed": passed,
        "model_dir": str(model_dir),
        "seq_len": seq_len,
        "micro_batch": micro_batch,
        "lora_r": lora_r,
        "lora_targets": targets,
        "lora_excluded": exclude,
        "activation_checkpointing": ckpt_mode,
        "lora_grad_nonzero": lora_grad_nonzero,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "trainable_param_count": sum(p.numel() for p in trainable_params),
        "peak_allocated_gib": round(peak_alloc_gib, 3),
        "peak_reserved_gib": round(peak_res_gib, 3),
        "max_peak_gib_gate": max_peak_gib,
        "gpu_total_gib": round(total_gib, 3),
        "loss_rep": float(loss_rep.detach().item()),
        "loss_det": float(loss_det.detach().item()),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="LLaDA-8B 40GB A100 VRAM gate")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-peak-gib", type=float, default=28.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_vram_gate(
        model_dir=args.model_dir,
        seq_len=args.seq_len,
        micro_batch=args.micro_batch,
        lora_r=args.lora_r,
        max_peak_gib=args.max_peak_gib,
        out_json=args.out,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
