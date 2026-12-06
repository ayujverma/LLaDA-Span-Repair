"""CLI entrypoint for SV-T2M checks, sampling smoke tests, and diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import torch

from .env import DTYPES, environment_report, memory_snapshot, resolve_device, synchronize
from .meter import ForwardMeter
from .models.contract import MDMBatch
from .models.llada import build_llada_adapter
from .models.tiny_mdm import build_tiny_adapter
from .sampling import (
    OrdinaryConfig,
    OrdinarySampler,
    ReMDMConfSampler,
    ReMDMConfig,
    SpanT2MConfig,
    SpanT2MSampler,
)


def _cmd_env_report(args: argparse.Namespace) -> int:
    device = resolve_device(args.device, strict_fp32=args.strict_fp32)
    print(json.dumps(environment_report(device), indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    device = resolve_device(args.device, strict_fp32=args.strict_fp32)
    dtype = DTYPES[args.dtype]
    adapter = build_tiny_adapter(
        seed=args.seed,
        dtype=dtype,
        device=device,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    adapter.model.train()  # type: ignore[attr-defined]
    meter = ForwardMeter(budget=4, record_events=True)

    bsz, seq_len = 2, 32
    gen = torch.Generator().manual_seed(args.seed + 1)
    targets = torch.randint(0, adapter.tokens.vocab_size - 4, (bsz, seq_len), generator=gen).to(device)
    input_ids = targets.clone()
    mask_positions = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    mask_positions[:, 16:] = True
    input_ids[mask_positions] = adapter.tokens.mask_token_id
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

    hidden = adapter.forward_hidden(input_ids, attention_mask=attention_mask, meter=meter, tag="doctor")
    loss = adapter.sliced_masked_ce(hidden, targets, mask_positions)
    opt = torch.optim.AdamW([p for p in adapter.model.parameters() if p.requires_grad], lr=1e-3)  # type: ignore[attr-defined]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_sq = sum(
        float(p.grad.detach().float().pow(2).sum().item())
        for p in adapter.model.parameters()  # type: ignore[attr-defined]
        if p.grad is not None
    )
    opt.step()
    synchronize(device)

    payload = {
        "ok": bool(torch.isfinite(loss).item() and grad_sq > 0.0),
        "device": str(device),
        "dtype": args.dtype,
        "gradient_checkpointing": args.gradient_checkpointing,
        "total_params": adapter.total_parameter_count(),
        "trainable_params": adapter.trainable_parameter_count(),
        "loss": float(loss.detach().item()),
        "grad_norm": grad_sq**0.5,
        "meter": meter.summary(),
        "memory": memory_snapshot(device),
    }
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


def _build_smoke_batch(
    *,
    prompt_ids: list[int],
    max_new_tokens: int,
    mask_token_id: int,
    device: torch.device,
) -> MDMBatch:
    prompt_len = len(prompt_ids)
    total_len = prompt_len + max_new_tokens
    input_ids = torch.full((1, total_len), mask_token_id, dtype=torch.long, device=device)
    input_ids[0, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    attn = torch.ones((1, total_len), dtype=torch.bool, device=device)
    prompt_mask = torch.zeros((1, total_len), dtype=torch.bool, device=device)
    prompt_mask[0, :prompt_len] = True
    response_mask = torch.zeros((1, total_len), dtype=torch.bool, device=device)
    response_mask[0, prompt_len:] = True
    return MDMBatch(
        input_ids=input_ids,
        attention_mask=attn,
        prompt_mask=prompt_mask,
        response_mask=response_mask,
    )


def _cmd_sample_smoke(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    device = resolve_device(args.device, strict_fp32=args.strict_fp32)
    dtype = DTYPES[args.dtype]

    tokenizer = None
    if args.backbone == "tiny":
        adapter = build_tiny_adapter(seed=args.seed, dtype=dtype, device=device)
        prompt_ids = [10, 20, 30, 40, 50, 60, 70, 80]
    else:
        if args.model_dir is None:
            raise ValueError("--model-dir is required when --backbone llada")
        print(f"[sample-smoke] loading {args.model_dir} onto {device} ({args.dtype})...", file=sys.stderr, flush=True)
        adapter, tokenizer = build_llada_adapter(
            args.model_dir,
            device=device,
            dtype=dtype,
            use_lora=False,
            gradient_checkpointing=False,
            local_files_only=True,
        )
        print(f"[sample-smoke] loaded model in {time.perf_counter() - t0:.2f}s", file=sys.stderr, flush=True)
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                templated = tokenizer.apply_chat_template(
                    [{"role": "user", "content": args.prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                prompt_ids = tokenizer(templated, add_special_tokens=False)["input_ids"]
            except Exception:
                prompt_ids = tokenizer(args.prompt, add_special_tokens=True)["input_ids"]
        else:
            prompt_ids = tokenizer(args.prompt, add_special_tokens=True)["input_ids"]

    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _build_smoke_batch(
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        mask_token_id=adapter.tokens.mask_token_id,
        device=device,
    )

    budget = args.budget
    draft_remdm = max(1, budget // 2)
    draft_span = max(1, budget - max(1, budget // 4))
    span_len = min(args.span_len, args.max_new_tokens)

    samplers = {
        "ordinary": OrdinarySampler(OrdinaryConfig(steps=budget, block_length=args.block_length)),
        "remdm_conf": ReMDMConfSampler(
            ReMDMConfig(total_budget=budget, draft_nfes=draft_remdm, remask_k=min(4, args.max_new_tokens))
        ),
        "span_t2m": SpanT2MSampler(
            SpanT2MConfig(
                total_budget=budget,
                draft_nfes=draft_span,
                span_len=span_len,
                top_k_spans=1,
                regen_steps_per_round=max(1, budget - draft_span),
            )
        ),
    }

    outputs: dict = {}
    all_ok = True
    for name, sampler in samplers.items():
        ts = time.perf_counter()
        print(f"[sample-smoke] running {name} (budget={budget})...", file=sys.stderr, flush=True)
        meter = ForwardMeter(budget=budget)
        res = sampler.sample(adapter, batch, meter=meter)
        synchronize(device)
        elapsed_s = time.perf_counter() - ts
        print(
            f"[sample-smoke] finished {name} in {elapsed_s:.2f}s (nfes={res.realized_nfes})",
            file=sys.stderr,
            flush=True,
        )
        resp_ids = res.output_ids[0, len(prompt_ids) :]
        n_masks_left = int((resp_ids == adapter.tokens.mask_token_id).sum().item())
        prompt_preserved = bool(torch.equal(res.output_ids[0, : len(prompt_ids)], batch.input_ids[0, : len(prompt_ids)]))
        ok = n_masks_left == 0 and prompt_preserved and res.realized_nfes <= budget
        all_ok = all_ok and ok
        entry = {
            "ok": ok,
            "elapsed_s": round(elapsed_s, 3),
            "realized_nfes": res.realized_nfes,
            "draft_nfes": res.draft_nfes,
            "repair_nfes": res.repair_nfes,
            "remasked_tokens": res.remasked_tokens,
            "remasked_spans": res.remasked_spans,
            "masks_remaining": n_masks_left,
            "prompt_preserved": prompt_preserved,
            "meter": meter.summary(),
        }
        if tokenizer is not None:
            entry["text_preview"] = tokenizer.decode(resp_ids.tolist(), skip_special_tokens=True)[:200]
        outputs[name] = entry

    synchronize(device)
    payload = {
        "ok": all_ok,
        "backbone": args.backbone,
        "device": str(device),
        "dtype": args.dtype,
        "budget": budget,
        "prompt_tokens": len(prompt_ids),
        "response_tokens": args.max_new_tokens,
        "samplers": outputs,
        "memory": memory_snapshot(device),
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sv-t2m", description="SV-T2M CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env-report", help="Print JSON environment and device report")
    p_env.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_env.add_argument("--strict-fp32", action="store_true")
    p_env.set_defaults(func=_cmd_env_report)

    p_doc = sub.add_parser("doctor", help="Run tiny-MDM forward/sliced-CE/backward sanity check")
    p_doc.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_doc.add_argument("--dtype", default="float32", choices=sorted(DTYPES.keys()))
    p_doc.add_argument("--seed", type=int, default=0)
    p_doc.add_argument("--gradient-checkpointing", action="store_true")
    p_doc.add_argument("--strict-fp32", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_smp = sub.add_parser("sample-smoke", help="Run Ordinary, ReMDM-conf, and Span-T2M at matched NFEs")
    p_smp.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_smp.add_argument("--model-dir", type=Path, default=None)
    p_smp.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_smp.add_argument("--dtype", default="float32", choices=sorted(DTYPES.keys()))
    p_smp.add_argument("--seed", type=int, default=0)
    p_smp.add_argument("--budget", type=int, default=16)
    p_smp.add_argument("--max-new-tokens", type=int, default=32)
    p_smp.add_argument("--span-len", type=int, default=16)
    p_smp.add_argument("--block-length", type=int, default=None)
    p_smp.add_argument("--prompt", default="Write a Python function is_prime(n) returning True if n is prime.")
    p_smp.add_argument("--strict-fp32", action="store_true")
    p_smp.set_defaults(func=_cmd_sample_smoke)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
