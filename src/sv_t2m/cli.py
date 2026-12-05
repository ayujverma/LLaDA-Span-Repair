"""CLI entrypoint for SV-T2M Stage 0 checks and environment diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import torch

from .env import DTYPES, environment_report, memory_snapshot, resolve_device, synchronize
from .meter import ForwardMeter
from .models.tiny_mdm import build_tiny_adapter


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
