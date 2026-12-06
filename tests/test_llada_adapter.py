"""Unit tests for LLaDA adapter, token resolution, and transformers v5 integration."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model

from sv_t2m.meter import ForwardMeter
from sv_t2m.models.contract import MDMAdapter
from sv_t2m.models.llada import (
    LLaDABackbone,
    detect_lora_targets,
    enable_llada_activation_checkpointing,
    get_llada_lm_head,
    resolve_llada_tokens,
)


class _MockLLaDABlock(nn.Module):
    def __init__(self, d_model: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_out = nn.Linear(d_model, d_model, bias=False)
        self.ff_proj = nn.Linear(d_model, d_model, bias=False)
        self.up_proj = nn.Linear(d_model, d_model, bias=False)
        self.ff_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_out(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return x + self.ff_out(F.silu(self.ff_proj(x)) * self.up_proj(x))


class _MockLLaDAModelLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="llada", d_model=d_model, vocab_size=vocab_size, mask_token_id=61, eos_token_id=62
        )
        self.model = nn.Module()
        self.model.activation_checkpointing_strategy = None
        self.model.set_activation_checkpointing = self._set_ckpt
        self.model.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(vocab_size, d_model),
                "blocks": nn.ModuleList([_MockLLaDABlock(d_model), _MockLLaDABlock(d_model)]),
                "ln_f": nn.LayerNorm(d_model),
                "ff_out": nn.Linear(d_model, vocab_size, bias=False),
            }
        )

    def _set_ckpt(self, strategy: str | None) -> None:
        self.model.activation_checkpointing_strategy = strategy

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
        return {"input_ids": input_ids}

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False, **kwargs
    ):
        x = self.model.transformer["wte"](input_ids)
        for blk in self.model.transformer["blocks"]:
            x = blk(x)
        x = self.model.transformer["ln_f"](x)
        logits = self.model.transformer["ff_out"](x)
        return SimpleNamespace(logits=logits)


def test_resolve_llada_tokens_allows_eos_when_shared_with_pad() -> None:
    cfg = SimpleNamespace(vocab_size=126464, eos_token_id=126081, pad_token_id=126081)
    tok = SimpleNamespace(
        unk_token_id=0,
        eos_token_id=126081,
        pad_token_id=126081,
        convert_tokens_to_ids=lambda s: 126336 if s == "<|mdm_mask|>" else 0,
    )
    spec = resolve_llada_tokens(cfg, tok)
    assert spec.mask_token_id == 126336
    assert spec.eos_token_id == 126081
    assert spec.pad_token_id == 126081
    assert spec.forbidden_output_ids == (126336,)
    assert spec.eos_token_id not in spec.forbidden_output_ids


def test_resolve_llada_tokens_forbids_distinct_pad() -> None:
    cfg = SimpleNamespace(vocab_size=100, mask_token_id=97, eos_token_id=98, pad_token_id=99)
    tok = SimpleNamespace(unk_token_id=0)
    spec = resolve_llada_tokens(cfg, tok)
    assert spec.forbidden_output_ids == (97, 99)


def test_llada_backbone_contract_with_peft_and_sliced_head() -> None:
    raw = _MockLLaDAModelLM(vocab_size=64, d_model=32)
    head = get_llada_lm_head(raw)
    targets, exclude = detect_lora_targets(raw, head)
    assert exclude == ["model.transformer.ff_out"]

    mode = enable_llada_activation_checkpointing(raw, enabled=True)
    assert mode == "llada:whole_layer"
    assert raw.model.activation_checkpointing_strategy == "whole_layer"

    peft_model = get_peft_model(
        raw,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=targets,
            exclude_modules=exclude,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    peft_model.train()

    backbone = LLaDABackbone(peft_model)
    tokens = resolve_llada_tokens(raw.config, SimpleNamespace())
    adapter = MDMAdapter(model=backbone, tokens=tokens)

    seen_shapes: list[tuple[int, ...]] = []
    orig_head = backbone.lm_head.forward

    def spy_head(inp: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(inp.shape))
        return orig_head(inp)

    backbone.lm_head.forward = spy_head  # type: ignore[method-assign]
    try:
        meter = ForwardMeter(budget=2)
        x = torch.randint(0, 50, (2, 12))
        loss_mask = torch.zeros((2, 12), dtype=torch.bool)
        loss_mask[:, 6:] = True
        inp = x.clone()
        inp[loss_mask] = tokens.mask_token_id

        hidden = adapter.forward_hidden(inp, meter=meter, tag="train")
        loss = adapter.sliced_masked_ce(hidden, x, loss_mask)
        loss.backward()
    finally:
        backbone.lm_head.forward = orig_head  # type: ignore[method-assign]

    assert seen_shapes == [(2, 0, 32), (12, 32)]
    assert meter.step_nfes == 1
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for n, p in peft_model.named_parameters()
        if "lora_B" in n
    )
