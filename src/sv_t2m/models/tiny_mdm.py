"""~1M-parameter bidirectional LLaMA-style MDM for fast local CPU/MPS tests.

Matches LLaDA-8B-Instruct's architectural contract:
- Bidirectional self-attention (``is_causal=False``) with RoPE and GQA
- Pre-norm RMSNorm + SwiGLU MLP + untied bias-free ``lm_head``
- Unshifted token alignment (position ``i`` predicts token ``i``)
- Gradient checkpointing support and sliced ``lm_head`` projection
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .contract import MDMAdapter, TokenSpec

TINY_VOCAB_SIZE = 1024
TINY_MASK_ID = 1021
TINY_PAD_ID = 1022
TINY_EOS_ID = 1023

TINY_TOKENS = TokenSpec(
    mask_token_id=TINY_MASK_ID,
    pad_token_id=TINY_PAD_ID,
    eos_token_id=TINY_EOS_ID,
    vocab_size=TINY_VOCAB_SIZE,
    forbidden_output_ids=(TINY_MASK_ID, TINY_PAD_ID),
)


@dataclass(frozen=True)
class TinyMDMConfig:
    """Default hyperparameters give 1,049,728 parameters (~1.05M)."""

    vocab_size: int = TINY_VOCAB_SIZE
    hidden_size: int = 128
    intermediate_size: int = 384
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if (self.hidden_size // self.num_attention_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + self.eps)
        return self.weight * normed.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh], cos/sin: [L, Dh]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return (x * c) + (_rotate_half(x) * s)


class BidirectionalAttention(nn.Module):
    def __init__(self, config: TinyMDMConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.hidden_size // self.num_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_position_embeddings, config.rope_theta)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary(seq_len, x.device, x.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and not attention_mask.all():
            # Guard against all-pad rows producing NaN in softmax.
            has_valid = attention_mask.any(dim=-1, keepdim=True)
            safe_keys = torch.where(has_valid, attention_mask, torch.ones_like(attention_mask))
            sdpa_mask = torch.zeros((bsz, 1, 1, seq_len), dtype=q.dtype, device=q.device)
            sdpa_mask = sdpa_mask.masked_fill(~safe_keys[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        out = self.o_proj(out)
        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).to(out.dtype)
        return out


class SwiGLUMLP(nn.Module):
    def __init__(self, config: TinyMDMConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyMDMBlock(nn.Module):
    def __init__(self, config: TinyMDMConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = BidirectionalAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TinyMDM(nn.Module):
    """~1M-parameter bidirectional masked diffusion language model."""

    def __init__(self, config: TinyMDMConfig | None = None) -> None:
        super().__init__()
        self.config = config or TinyMDMConfig()
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.layers = nn.ModuleList([TinyMDMBlock(self.config) for _ in range(self.config.num_hidden_layers)])
        self.norm = RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, attention_mask, use_reentrant=False)
            else:
                x = layer(x, attention_mask=attention_mask)
        x = self.norm(x)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        return x

    def project_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full-sequence logits convenience method (do not use inside memory-bounded training)."""
        return self.project_hidden(self.forward_hidden(input_ids, attention_mask=attention_mask))


def build_tiny_adapter(
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    gradient_checkpointing: bool = False,
    **cfg_overrides,
) -> MDMAdapter:
    """Build a deterministic ~1M-param TinyMDM wrapped in MDMAdapter."""
    config = TinyMDMConfig(**cfg_overrides)
    if config.vocab_size != TINY_TOKENS.vocab_size:
        tokens = TokenSpec(
            mask_token_id=config.vocab_size - 3,
            pad_token_id=config.vocab_size - 2,
            eos_token_id=config.vocab_size - 1,
            vocab_size=config.vocab_size,
            forbidden_output_ids=(config.vocab_size - 3, config.vocab_size - 2),
        )
    else:
        tokens = TINY_TOKENS

    gen = torch.Generator().manual_seed(seed)
    model = TinyMDM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                continue
            param.copy_(torch.randn(param.shape, generator=gen) * 0.02)
    model = model.to(device=device, dtype=dtype)
    model.enable_gradient_checkpointing(gradient_checkpointing)
    return MDMAdapter(
        model=model,
        tokens=tokens,
        provenance={
            "backbone": "tiny-mdm",
            "seed": seed,
            "dtype": str(dtype),
            "params": sum(p.numel() for p in model.parameters()),
        },
    )
