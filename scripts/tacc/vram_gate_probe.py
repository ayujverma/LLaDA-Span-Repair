"""5-minute 40 GB A100 VRAM gate for LLaDA-8B-Instruct (bf16 + LoRA r=16 + sliced lm_head).

Verifies the mandatory 40 GB A100 memory budget rules before Stage 1+ runs:
1. bf16 base weights + LoRA (r=16) + fp32 2-layer MLP span detector head
2. Gradient checkpointing enabled
3. Sliced lm_head (only masked loss positions projected, never full [B, L, V])
4. no_grad Pass 1 + sequential .backward() with target peak VRAM < 28 GiB at L <= 512
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _detect_lora_targets(model: nn.Module) -> list[str]:
    """Infer attention/MLP linear projection leaf names without touching lm_head/embeddings."""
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
    found = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in candidate_names:
                found.add(leaf)
    if not found:
        raise RuntimeError("Could not detect any LLaDA attention/MLP Linear target modules for LoRA")
    return sorted(found)


def _extract_backbone_hidden(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Run transformer trunk WITHOUT invoking lm_head on all [B, L] positions."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    # LLaDA / LLaMA style: base.model is the transformer trunk returning last_hidden_state.
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        out = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return out[0] if isinstance(out, tuple) else out.last_hidden_state
    # Fallback: ask forward for hidden_states without projecting if supported.
    out = base(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1]


def _get_lm_head(model: nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "lm_head"):
        return base.lm_head
    if hasattr(base, "get_output_embeddings") and base.get_output_embeddings() is not None:
        return base.get_output_embeddings()
    raise RuntimeError("Could not locate lm_head on LLaDA model")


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
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("vram_gate_probe requires a CUDA GPU")

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    targets = _detect_lora_targets(model)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=targets,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    hidden_size = int(model.config.hidden_size)
    vocab_size = int(model.config.vocab_size)
    span_head = nn.Sequential(
        nn.Linear(hidden_size, 256),
        nn.GELU(),
        nn.Linear(256, 1),
    ).to(device=device, dtype=torch.float32)

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(span_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)

    lm_head = _get_lm_head(model)
    input_ids = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
    targets_ids = torch.randint(0, vocab_size, (micro_batch, seq_len), device=device)
    attn_mask = torch.ones((micro_batch, seq_len), dtype=torch.bool, device=device)
    loss_mask = torch.zeros((micro_batch, seq_len), dtype=torch.bool, device=device)
    loss_mask[:, seq_len // 2 :] = True

    # Pass 1: no_grad rollout + span head pooling check (zero autograd graph held).
    with torch.no_grad():
        h_draft = _extract_backbone_hidden(model, input_ids, attn_mask)
        span_pooled = h_draft.view(micro_batch, seq_len // 16, 16, hidden_size).mean(dim=2).float()
        span_logits = span_head(span_pooled).squeeze(-1)
        _ = torch.sigmoid(span_logits)
    del h_draft, span_pooled, span_logits

    # Pass 2: sequential repair backward with sliced lm_head on masked positions ONLY.
    optimizer.zero_grad(set_to_none=True)
    h_rep = _extract_backbone_hidden(model, input_ids, attn_mask)
    sel_hidden = h_rep[loss_mask]
    sel_logits = lm_head(sel_hidden)
    loss_rep = F.cross_entropy(sel_logits.float(), targets_ids[loss_mask])
    loss_rep.backward()

    # Pass 3 (optional decoupled detector backward after graph 2 is freed).
    h_det = _extract_backbone_hidden(model, input_ids, attn_mask)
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
