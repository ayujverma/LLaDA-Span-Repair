"""Local CPU tests for scripts/tacc/vram_gate_probe.py LoRA targeting and head-skip hook."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model

PROBE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "tacc" / "vram_gate_probe.py"
SPEC = importlib.util.spec_from_file_location("vram_gate_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
vram_gate_probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vram_gate_probe)


class _DummyLLaDABlock(nn.Module):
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
        h = self.attn_out(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        x = x + h
        return x + self.ff_out(F.silu(self.ff_proj(x)) * self.up_proj(x))


class _DummyLLaDAModelLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(d_model=d_model, vocab_size=vocab_size, model_type="llada")
        self.model = nn.Module()
        self.model.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(vocab_size, d_model),
                "blocks": nn.ModuleList([_DummyLLaDABlock(d_model)]),
                "ln_f": nn.LayerNorm(d_model),
                "ff_out": nn.Linear(d_model, vocab_size, bias=False),
            }
        )

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs):
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        x = self.model.transformer["wte"](input_ids)
        for block in self.model.transformer["blocks"]:
            x = block(x)
        x = self.model.transformer["ln_f"](x)
        logits = self.model.transformer["ff_out"](x)
        return SimpleNamespace(logits=logits)


def test_llada_lora_excludes_output_ff_out_and_hook_skips_full_logits() -> None:
    base = _DummyLLaDAModelLM(vocab_size=64, d_model=32)
    base_head = vram_gate_probe._get_lm_head(base)
    assert base_head is base.model.transformer["ff_out"]

    targets, exclude = vram_gate_probe._detect_lora_targets(base, base_head)
    assert "ff_out" in targets
    assert exclude == ["model.transformer.ff_out"]

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=targets,
        exclude_modules=exclude,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base, lora_cfg)
    peft_model.train()

    # Output head must remain unwrapped and frozen; block ff_out must have LoRA adapters.
    lm_head = vram_gate_probe._get_lm_head(peft_model)
    assert isinstance(lm_head, nn.Linear)
    assert not any(p.requires_grad for p in lm_head.parameters())
    block_ff_out = peft_model.get_base_model().model.transformer["blocks"][0].ff_out
    assert hasattr(block_ff_out, "lora_A")

    # Verify _extract_backbone_hidden passes [B, 0, D] to lm_head and supports backward.
    seen_head_shapes: list[tuple[int, ...]] = []
    orig_forward = lm_head.forward

    def spy(inp: torch.Tensor) -> torch.Tensor:
        seen_head_shapes.append(tuple(inp.shape))
        return orig_forward(inp)

    lm_head.forward = spy  # type: ignore[method-assign]
    try:
        x = torch.randint(0, 64, (2, 8))
        attn = torch.ones((2, 8), dtype=torch.bool)
        hidden = vram_gate_probe._extract_backbone_hidden(peft_model, lm_head, x, attn)
    finally:
        lm_head.forward = orig_forward  # type: ignore[method-assign]

    assert seen_head_shapes == [(2, 0, 32)]
    assert hidden.shape == (2, 8, 32)

    loss_mask = torch.zeros((2, 8), dtype=torch.bool)
    loss_mask[:, 4:] = True
    sel_logits = lm_head(hidden[loss_mask])
    loss = F.cross_entropy(sel_logits, x[loss_mask])
    loss.backward()

    lora_grads = [(n, p.grad) for n, p in peft_model.named_parameters() if "lora_" in n and p.requires_grad]
    assert lora_grads and all(g is not None for _, g in lora_grads)
    # lora_B is zero-initialized, so on step 1 lora_B gets non-zero grads while lora_A grads start at 0.
    lora_b_grads = [g for n, g in lora_grads if "lora_B" in n]
    assert lora_b_grads and all(g is not None and g.abs().sum().item() > 0 for g in lora_b_grads)


def test_transformers_v5_shim_fixes_legacy_pretrained_model(tmp_path: Path) -> None:
    from transformers import PretrainedConfig, PreTrainedModel

    class _LegacyConfig(PretrainedConfig):
        model_type = "legacy_llada_mock"

        def __init__(self, vocab_size: int = 32, hidden_size: int = 16, **kwargs):
            super().__init__(**kwargs)
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size

    class _LegacyPreTrained(PreTrainedModel):
        config_class = _LegacyConfig

        def __init__(self, config: _LegacyConfig):
            super().__init__(config)
            self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
            self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            # Intentionally omit self.post_init() like LLaDA's modeling_llada.py.

        def tie_weights(self):  # Legacy 0-arg signature
            return

    cfg = _LegacyConfig()
    model = _LegacyPreTrained(cfg)
    model.save_pretrained(tmp_path)

    # Without the shim on _LegacyPreTrained, transformers 5.x fails on all_tied_weights_keys.
    vram_gate_probe._patch_llada_for_transformers_v5(_LegacyPreTrained)
    reloaded = _LegacyPreTrained.from_pretrained(tmp_path, local_files_only=True, dtype=torch.float32)
    assert hasattr(reloaded, "all_tied_weights_keys")
    reloaded.tie_weights(missing_keys=set(), recompute_mapping=False)
