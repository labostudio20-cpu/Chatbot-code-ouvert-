from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class ByteTokenizer:
    """UTF-8 réversible, aucun vocabulaire ni poids préentraîné."""
    PAD: int = 256
    BOS: int = 257
    EOS: int = 258
    vocab_size: int = 259

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8", errors="strict"))
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids

    def decode(self, ids) -> str:
        raw = bytes(int(value) for value in ids if 0 <= int(value) <= 255)
        return raw.decode("utf-8", errors="replace")
