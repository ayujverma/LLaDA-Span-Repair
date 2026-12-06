"""CLI entrypoint for SV-T2M checks, data preparation, sampling, and baseline evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence


def _cmd_env_report(args: argparse.Namespace) -> int:
    from .env import environment_report, resolve_device

    device = resolve_device(args.device, strict_fp32=args.strict_fp32)
    print(json.dumps(environment_report(device), indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import torch

    from .env import DTYPES, memory_snapshot, resolve_device, synchronize
    from .meter import ForwardMeter
    from .models.tiny_mdm import build_tiny_adapter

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
    device,
):
    import torch

    from .models.contract import MDMBatch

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
    import torch

    from .env import DTYPES, memory_snapshot, resolve_device, synchronize
    from .meter import ForwardMeter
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


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    from .data.prepare import prepare_all_datasets

    prepare_all_datasets(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        crb_max_per_source=args.crb_max_per_source,
        countdown_train=args.countdown_train,
        countdown_val=args.countdown_val,
        countdown_test=args.countdown_test,
    )
    return 0


class _TinyCharTokenizer:
    """Minimal byte-level tokenizer used only with --backbone tiny for local tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 1000 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i % 128 for i in ids).decode("ascii", errors="replace")


def _load_adapter_and_tok(
    args: argparse.Namespace,
    *,
    use_lora: bool = False,
    lora_r: int = 16,
    gradient_checkpointing: bool = False,
    checkpoint_dir: Path | None = None,
):
    import torch

    from .env import DTYPES, resolve_device
    from .models.llada import build_llada_adapter
    from .models.tiny_mdm import build_tiny_adapter

    t0 = time.perf_counter()
    device = resolve_device(args.device, strict_fp32=args.strict_fp32)
    dtype = DTYPES[args.dtype]
    if args.backbone == "tiny":
        adapter = build_tiny_adapter(
            seed=args.seed,
            dtype=dtype,
            device=device,
            gradient_checkpointing=gradient_checkpointing,
        )
        if checkpoint_dir is not None and (checkpoint_dir / "tiny_model.pt").is_file():
            state = torch.load(checkpoint_dir / "tiny_model.pt", map_location=device, weights_only=True)
            adapter.model.load_state_dict(state)  # type: ignore[attr-defined]
        return adapter, _TinyCharTokenizer()

    if args.model_dir is None:
        raise ValueError("--model-dir is required when --backbone llada")
    lora_dir: Path | None = None
    if checkpoint_dir is not None and (checkpoint_dir / "adapter").is_dir():
        lora_dir = checkpoint_dir / "adapter"
    print(f"[sv-t2m] loading {args.model_dir} onto {device} ({args.dtype})...", file=sys.stderr, flush=True)
    adapter, tokenizer = build_llada_adapter(
        args.model_dir,
        device=device,
        dtype=dtype,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_adapter_dir=lora_dir,
        gradient_checkpointing=gradient_checkpointing,
        local_files_only=True,
    )
    print(f"[sv-t2m] loaded model in {time.perf_counter() - t0:.2f}s", file=sys.stderr, flush=True)
    return adapter, tokenizer


def _cmd_eval_baselines(args: argparse.Namespace) -> int:
    from .data.schema import read_jsonl
    from .detector import load_prism_probe, load_span_detector
    from .eval import EvalConfig, evaluate_benchmark

    ckpt_dir: Path | None = getattr(args, "checkpoint_dir", None)
    adapter, tokenizer = _load_adapter_and_tok(
        args,
        use_lora=False,
        gradient_checkpointing=False,
        checkpoint_dir=ckpt_dir,
    )

    span_head_path: Path | None = getattr(args, "span_head_path", None)
    if span_head_path is None and ckpt_dir is not None and (ckpt_dir / "span_detector.pt").is_file():
        span_head_path = ckpt_dir / "span_detector.pt"
    span_scorer = load_span_detector(span_head_path, device=adapter.device) if span_head_path is not None else None

    prism_path: Path | None = getattr(args, "prism_probe_path", None)
    prism_probe = load_prism_probe(prism_path, device=adapter.device) if prism_path is not None else None

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    samplers = [s.strip() for s in args.samplers.split(",") if s.strip()]
    budgets = [int(b.strip()) for b in args.budgets.split(",") if b.strip()]
    eval_cfg = EvalConfig(
        batch_size=args.batch_size,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        max_draft_tokens=args.max_draft_tokens,
        span_len=args.span_len,
        block_length=args.block_length,
        temperature=args.temperature,
        remask_k=args.remask_k,
        det_threshold=None if args.det_threshold < 0.0 else args.det_threshold,
        divr_candidates=args.divr_candidates,
        max_repair_rounds=args.max_repair_rounds if args.max_repair_rounds > 0 else None,
        timeout_s=args.timeout_s,
        seed=args.seed,
    )

    summaries: list[dict] = []
    for task in tasks:
        data_file = args.data_dir / task / f"{args.split}.jsonl"
        if not data_file.is_file():
            raise FileNotFoundError(f"Missing dataset split: {data_file}")
        examples = read_jsonl(data_file, limit=args.max_examples)
        for sampler_name in samplers:
            for budget in budgets:
                run_dir = args.out_dir / task / sampler_name / f"B{budget}"
                summary = evaluate_benchmark(
                    adapter,
                    tokenizer,
                    examples,
                    sampler_name=sampler_name,
                    budget=budget,
                    config=eval_cfg,
                    span_scorer=span_scorer,
                    prism_probe=prism_probe,
                    out_dir=run_dir,
                    progress_fn=lambda msg: print(msg, file=sys.stderr, flush=True),
                )
                summaries.append(summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    agg_path = args.out_dir / "summaries.json"
    agg_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .training import TrainConfig, build_training_corpus, train_model

    adapter, tokenizer = _load_adapter_and_tok(
        args,
        use_lora=True,
        lora_r=args.lora_r,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    corpus = build_training_corpus(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        rollouts_path=args.rollouts_path,
        tasks=tasks,
        max_prompt_tokens=args.max_prompt_tokens,
        max_target_tokens=args.max_target_tokens,
        max_draft_tokens=args.max_draft_tokens,
        span_len=args.span_len,
        max_per_task=args.max_per_task,
    )
    cfg = TrainConfig(
        method=args.method,
        max_updates=args.max_updates,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        w_rep=args.w_rep,
        w_mask=args.w_mask,
        w_det=args.w_det,
        mil_bag_weight=args.mil_bag_weight,
        ce_chunk_size=args.ce_chunk_size,
        span_len=args.span_len,
        mlp_hidden=args.mlp_hidden,
        pooling=args.pooling,
        det_dropout=args.dropout,
        pass1_temperature=args.pass1_temperature,
        log_every=args.log_every,
        seed=args.seed,
    )
    summary = train_model(
        adapter,
        corpus,
        config=cfg,
        out_dir=args.out_dir,
        init_span_head_path=args.init_span_head,
        progress_fn=lambda msg: print(msg, file=sys.stderr, flush=True),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_collect_rollouts(args: argparse.Namespace) -> int:
    from .data.schema import read_jsonl
    from .detector import RolloutConfig, collect_rollouts, write_rollouts

    adapter, tokenizer = _load_adapter_and_tok(args)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    cfg = RolloutConfig(
        batch_size=args.batch_size,
        draft_nfes=args.draft_nfes,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        max_draft_tokens=args.max_draft_tokens,
        span_len=args.span_len,
        block_length=args.block_length,
        temperature=args.temperature,
        run_counterfactual=not args.no_counterfactual,
        counterfactual_regen_steps=args.cf_steps,
        timeout_s=args.timeout_s,
        seed=args.seed,
    )

    counts: dict[str, dict[str, int]] = {}
    for split in splits:
        split_records = []
        for task in tasks:
            path = args.data_dir / task / f"{split}.jsonl"
            if not path.is_file():
                continue
            limit = args.max_train if split == "train" else args.max_val
            examples = read_jsonl(path, limit=limit)
            recs = collect_rollouts(
                adapter,
                tokenizer,
                examples,
                config=cfg,
                progress_fn=lambda msg: print(msg, file=sys.stderr, flush=True),
            )
            split_records.extend(recs)
        out_path = args.out_dir / f"{split}.jsonl"
        write_rollouts(out_path, split_records)
        counts[split] = {
            "total": len(split_records),
            "clean": sum(1 for r in split_records if r.label_source == "clean"),
            "counterfactual": sum(1 for r in split_records if r.label_source == "counterfactual"),
            "crb_ast": sum(1 for r in split_records if r.label_source == "crb_ast"),
            "ambiguous_fail": sum(1 for r in split_records if r.label_source == "ambiguous_fail"),
        }

    print(json.dumps({"out_dir": str(args.out_dir), "counts": counts}, indent=2))
    return 0


def _cmd_detector_gate(args: argparse.Namespace) -> int:
    from .detector import GateTrainConfig, read_rollouts, run_detector_gate

    adapter, _ = _load_adapter_and_tok(args)
    train_records = read_rollouts(args.rollouts_dir / "train.jsonl", limit=args.max_train)
    val_records = read_rollouts(args.rollouts_dir / "val.jsonl", limit=args.max_val)

    cfg = GateTrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        mlp_hidden=args.mlp_hidden,
        pooling=args.pooling,
        dropout=args.dropout,
        seed=args.seed,
    )
    report = run_detector_gate(
        adapter,
        train_records,
        val_records,
        cfg=cfg,
        out_dir=args.out_dir,
    )
    print(json.dumps(report, indent=2))
    if args.strict_gate and not report["gate_passed"]:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sv-t2m", description="SV-T2M CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env-report", help="Print JSON environment and device report")
    p_env.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_env.add_argument("--strict-fp32", action="store_true")
    p_env.set_defaults(func=_cmd_env_report)

    p_doc = sub.add_parser("doctor", help="Run tiny-MDM forward/sliced-CE/backward sanity check")
    p_doc.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_doc.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_doc.add_argument("--seed", type=int, default=0)
    p_doc.add_argument("--gradient-checkpointing", action="store_true")
    p_doc.add_argument("--strict-fp32", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_smp = sub.add_parser("sample-smoke", help="Run Ordinary, ReMDM-conf, and Span-T2M at matched NFEs")
    p_smp.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_smp.add_argument("--model-dir", type=Path, default=None)
    p_smp.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_smp.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_smp.add_argument("--seed", type=int, default=0)
    p_smp.add_argument("--budget", type=int, default=16)
    p_smp.add_argument("--max-new-tokens", type=int, default=32)
    p_smp.add_argument("--span-len", type=int, default=16)
    p_smp.add_argument("--block-length", type=int, default=None)
    p_smp.add_argument("--prompt", default="Write a Python function is_prime(n) returning True if n is prime.")
    p_smp.add_argument("--strict-fp32", action="store_true")
    p_smp.set_defaults(func=_cmd_sample_smoke)

    p_prep = sub.add_parser("prepare-data", help="Build offline JSONL datasets and SHA256 manifest")
    p_prep.add_argument("--raw-dir", type=Path, required=True)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--seed", type=int, default=2026)
    p_prep.add_argument("--crb-max-per-source", type=int, default=1)
    p_prep.add_argument("--countdown-train", type=int, default=1000)
    p_prep.add_argument("--countdown-val", type=int, default=200)
    p_prep.add_argument("--countdown-test", type=int, default=300)
    p_prep.set_defaults(func=_cmd_prepare_data)

    p_eval = sub.add_parser("eval-baselines", help="Run NFE-matched baseline curves on benchmarks")
    p_eval.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_eval.add_argument("--model-dir", type=Path, default=None)
    p_eval.add_argument("--data-dir", type=Path, required=True)
    p_eval.add_argument("--tasks", default="crb,humaneval_plus,mbpp_plus,countdown,gsm8k")
    p_eval.add_argument("--split", default="test")
    p_eval.add_argument("--samplers", default="ordinary,remdm_conf,span_t2m")
    p_eval.add_argument("--budgets", default="16,32,64")
    p_eval.add_argument("--max-examples", type=int, default=None)
    p_eval.add_argument("--batch-size", type=int, default=4)
    p_eval.add_argument("--max-prompt-tokens", type=int, default=384)
    p_eval.add_argument("--max-new-tokens", type=int, default=128)
    p_eval.add_argument("--max-draft-tokens", type=int, default=384)
    p_eval.add_argument("--span-len", type=int, default=16)
    p_eval.add_argument("--block-length", type=int, default=32)
    p_eval.add_argument("--remask-k", type=int, default=8)
    p_eval.add_argument("--det-threshold", type=float, default=0.5, help="Threshold for g_m/PRISM (<0 disables)")
    p_eval.add_argument("--divr-candidates", type=int, default=2)
    p_eval.add_argument("--max-repair-rounds", type=int, default=1)
    p_eval.add_argument("--checkpoint-dir", type=Path, default=None)
    p_eval.add_argument("--span-head-path", type=Path, default=None)
    p_eval.add_argument("--prism-probe-path", type=Path, default=None)
    p_eval.add_argument("--temperature", type=float, default=0.0)
    p_eval.add_argument("--timeout-s", type=float, default=5.0)
    p_eval.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_eval.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--strict-fp32", action="store_true")
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.set_defaults(func=_cmd_eval_baselines)

    p_col = sub.add_parser("collect-rollouts", help="Collect on-policy rollouts with CRB & counterfactual labels")
    p_col.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_col.add_argument("--model-dir", type=Path, default=None)
    p_col.add_argument("--data-dir", type=Path, required=True)
    p_col.add_argument("--tasks", default="crb,countdown,gsm8k")
    p_col.add_argument("--splits", default="train,val")
    p_col.add_argument("--max-train", type=int, default=None)
    p_col.add_argument("--max-val", type=int, default=None)
    p_col.add_argument("--batch-size", type=int, default=4)
    p_col.add_argument("--draft-nfes", type=int, default=32)
    p_col.add_argument("--max-prompt-tokens", type=int, default=384)
    p_col.add_argument("--max-new-tokens", type=int, default=128)
    p_col.add_argument("--max-draft-tokens", type=int, default=384)
    p_col.add_argument("--span-len", type=int, default=16)
    p_col.add_argument("--block-length", type=int, default=32)
    p_col.add_argument("--temperature", type=float, default=0.0)
    p_col.add_argument("--cf-steps", type=int, default=8)
    p_col.add_argument("--no-counterfactual", action="store_true")
    p_col.add_argument("--timeout-s", type=float, default=5.0)
    p_col.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_col.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_col.add_argument("--seed", type=int, default=0)
    p_col.add_argument("--strict-fp32", action="store_true")
    p_col.add_argument("--out-dir", type=Path, required=True)
    p_col.set_defaults(func=_cmd_collect_rollouts)

    p_gate = sub.add_parser("detector-gate", help="Train g_m & PRISM on rollouts and run Stage 3 gate")
    p_gate.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_gate.add_argument("--model-dir", type=Path, default=None)
    p_gate.add_argument("--rollouts-dir", type=Path, required=True)
    p_gate.add_argument("--max-train", type=int, default=None)
    p_gate.add_argument("--max-val", type=int, default=None)
    p_gate.add_argument("--batch-size", type=int, default=4)
    p_gate.add_argument("--epochs", type=int, default=20)
    p_gate.add_argument("--lr", type=float, default=1e-3)
    p_gate.add_argument("--weight-decay", type=float, default=5e-2)
    p_gate.add_argument("--mlp-hidden", type=int, default=128)
    p_gate.add_argument("--pooling", default="mil", choices=["mil", "mean", "mean_max"])
    p_gate.add_argument("--dropout", type=float, default=0.2)
    p_gate.add_argument("--strict-gate", action="store_true")
    p_gate.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_gate.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_gate.add_argument("--seed", type=int, default=0)
    p_gate.add_argument("--strict-fp32", action="store_true")
    p_gate.add_argument("--out-dir", type=Path, required=True)
    p_gate.set_defaults(func=_cmd_detector_gate)

    p_tr = sub.add_parser("train", help="Train SV-T2M, CDLM, or SCOPE with LoRA + sequential backward")
    p_tr.add_argument("--method", required=True, choices=["sv_t2m", "cdlm", "scope"])
    p_tr.add_argument("--backbone", default="tiny", choices=["tiny", "llada"])
    p_tr.add_argument("--model-dir", type=Path, default=None)
    p_tr.add_argument("--data-dir", type=Path, required=True)
    p_tr.add_argument("--rollouts-path", type=Path, default=None)
    p_tr.add_argument("--init-span-head", type=Path, default=None)
    p_tr.add_argument("--tasks", default="crb,countdown,gsm8k")
    p_tr.add_argument("--max-per-task", type=int, default=None)
    p_tr.add_argument("--max-updates", type=int, default=400)
    p_tr.add_argument("--micro-batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum-steps", type=int, default=4)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--head-lr", type=float, default=5e-4)
    p_tr.add_argument("--weight-decay", type=float, default=1e-2)
    p_tr.add_argument("--warmup-steps", type=int, default=20)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--w-rep", type=float, default=1.0)
    p_tr.add_argument("--w-mask", type=float, default=0.25)
    p_tr.add_argument("--w-det", type=float, default=0.5)
    p_tr.add_argument("--mil-bag-weight", type=float, default=0.25)
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--no-gradient-checkpointing", action="store_true")
    p_tr.add_argument("--span-len", type=int, default=16)
    p_tr.add_argument("--mlp-hidden", type=int, default=128)
    p_tr.add_argument("--pooling", default="mil", choices=["mil", "mean", "mean_max"])
    p_tr.add_argument("--dropout", type=float, default=0.2)
    p_tr.add_argument("--max-prompt-tokens", type=int, default=384)
    p_tr.add_argument("--max-target-tokens", type=int, default=128)
    p_tr.add_argument("--max-draft-tokens", type=int, default=512)
    p_tr.add_argument("--ce-chunk-size", type=int, default=1024)
    p_tr.add_argument("--pass1-temperature", type=float, default=0.7)
    p_tr.add_argument("--log-every", type=int, default=10)
    p_tr.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p_tr.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16", "float16"])
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--strict-fp32", action="store_true")
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.set_defaults(func=_cmd_train)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
