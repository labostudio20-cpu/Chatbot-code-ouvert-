from __future__ import annotations
from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class CerveauConfig:
    vocab_size: int = 259
    context_length: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 384
    dropout: float = 0.05
    rope_base: float = 10000.0
    rms_norm_eps: float = 1e-6

    def validate(self) -> None:
        if self.vocab_size != 259:
            raise ValueError("Le tokenizer UTF-8 réversible exige 259 identifiants.")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads:
            raise ValueError("d_model doit être positif et divisible par n_heads.")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("La dimension de chaque tête doit être paire pour RoPE.")
        if min(self.context_length, self.n_layers, self.ffn_dim) <= 0:
            raise ValueError("Les dimensions du modèle doivent être positives.")
        if self.context_length > 2048:
            raise ValueError("Le contexte compact est limité à 2 048 tokens.")
        if self.n_layers > 16 or self.d_model > 512 or self.ffn_dim > 2048:
            raise ValueError("Configuration trop volumineuse pour le runtime compact local.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout doit appartenir à [0, 1).")

    def as_dict(self) -> dict:
        return asdict(self)
