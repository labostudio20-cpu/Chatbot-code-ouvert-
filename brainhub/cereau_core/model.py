from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .config import CerveauConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(dtype=x.dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-right, left), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        positions = torch.arange(q.shape[-2], device=q.device, dtype=self.inv_freq.dtype)
        freq = torch.outer(positions, self.inv_freq)
        embedding = torch.cat((freq, freq), dim=-1)
        cos = embedding.cos().to(dtype=q.dtype)[None, None, :, :]
        sin = embedding.sin().to(dtype=q.dtype)[None, None, :, :]
        return (
            q * cos + _rotate_half(q) * sin,
            k * cos + _rotate_half(k) * sin,
        )


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: CerveauConfig):
        super().__init__()
        self.heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.rope_base)
        self.dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        result = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        result = result.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.resid_dropout(self.out(result))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.value = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.value(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: CerveauConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim, cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CerveauTransformer(nn.Module):
    """Transformer causal RoPE + RMSNorm + SwiGLU, initialisé localement."""
    def __init__(self, cfg: CerveauConfig | None = None):
        super().__init__()
        self.cfg = cfg or CerveauConfig()
        self.cfg.validate()
        self.token_embedding = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.embedding_dropout = nn.Dropout(self.cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)])
        self.final_norm = RMSNorm(self.cfg.d_model, self.cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        for block in self.blocks:
            nn.init.normal_(block.attn.out.weight, mean=0.0,
                            std=0.02 / math.sqrt(2 * self.cfg.n_layers))
            nn.init.normal_(block.ffn.down.weight, mean=0.0,
                            std=0.02 / math.sqrt(2 * self.cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids doit être de forme [batch, séquence].")
        if input_ids.shape[1] > self.cfg.context_length:
            raise ValueError("Séquence plus longue que le contexte du modèle.")
        x = self.embedding_dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels et input_ids doivent avoir la même forme.")
            if input_ids.shape[1] < 2:
                raise ValueError("Une séquence doit contenir au moins deux tokens.")
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.cfg.vocab_size),
                labels[:, 1:].reshape(-1),
            )
        return {"logits": logits, "loss": loss}

    def parameter_count(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def architecture_counts(self) -> dict:
        breakdown = {
            "token_embedding": self.token_embedding.weight.numel(),
            "qkv_matrices": sum(block.attn.qkv.weight.numel() for block in self.blocks),
            "attention_output_matrices": sum(block.attn.out.weight.numel() for block in self.blocks),
            "swiglu_gate_matrices": sum(block.ffn.gate.weight.numel() for block in self.blocks),
            "swiglu_value_matrices": sum(block.ffn.value.weight.numel() for block in self.blocks),
            "swiglu_down_matrices": sum(block.ffn.down.weight.numel() for block in self.blocks),
            "rmsnorm_scales": sum(param.numel() for name, param in self.named_parameters()
                                  if "norm.weight" in name or name == "final_norm.weight"),
        }
        breakdown["total"] = sum(breakdown.values())
        return {
            "architecture": "decoder-only Transformer Cerveau V2",
            "layers": self.cfg.n_layers,
            "attention_heads_total": self.cfg.n_layers * self.cfg.n_heads,
            "ffn_hidden_units_total": self.cfg.n_layers * self.cfg.ffn_dim,
            "trainable_parameters_exact": self.parameter_count(),
            "dense_linear_weights_exact": sum(value for key, value in breakdown.items()
                                               if key.endswith("_matrices")),
            "parameter_breakdown": breakdown,
            "tied_output_embedding": self.lm_head.weight.data_ptr() == self.token_embedding.weight.data_ptr(),
        }
