from __future__ import annotations

import json
import random
import numpy as np
from pathlib import Path

from .config import CerveauConfig
from .tokenizer import ByteTokenizer


SUPPORTED_TEXT = {".txt", ".md", ".jsonl", ".csv"}
MAX_TOTAL_BYTES = 16 * 1024 * 1024
DEFAULT_CHECKPOINT_NAME = "compact-byte-transformer.pt"


def _read_corpus(directory: Path) -> tuple[list[str], int]:
    if not directory.is_dir():
        raise ValueError("Le dossier du corpus est introuvable.")
    texts, total_bytes = [], 0
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in SUPPORTED_TEXT:
            continue
        if any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        size = path.stat().st_size
        total_bytes += size
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError("Corpus trop volumineux pour le profil compact (64 Mio max).")
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.casefold() == ".jsonl":
            for line in raw.splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    parts = [str(row[key]) for key in ("prompt", "question", "content", "response", "completion", "answer")
                             if isinstance(row.get(key), str) and row[key].strip()]
                    if parts:
                        texts.append("\n".join(parts))
        else:
            if raw.strip():
                texts.append(raw)
    return texts, total_bytes


def _windows(token_ids: list[int], context: int) -> list[int]:
    return list(range(0, max(0, len(token_ids) - context + 1), max(1, context // 2)))


def train_from_scratch(corpus_dir: str | Path,
                       checkpoint: str | Path | None = None,
                       epochs: int = 1, batch_size: int = 2,
                       max_steps: int = 200, learning_rate: float = 2e-4,
                       config: CerveauConfig | None = None) -> dict:
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset, DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch est requis pour entraîner le Transformer : "
            "python -m pip install -e '.[neural-training]'"
        ) from exc

    cfg = config or CerveauConfig()
    cfg.validate()
    if not 1 <= int(epochs) <= 20:
        raise ValueError("epochs doit être compris entre 1 et 20.")
    if not 1 <= int(batch_size) <= 32:
        raise ValueError("batch_size doit être compris entre 1 et 32.")
    if not 0 <= int(max_steps) <= 100_000:
        raise ValueError("max_steps doit être compris entre 0 et 100 000.")
    if not 1e-6 <= float(learning_rate) <= 0.01:
        raise ValueError("learning_rate hors limites.")

    texts, corpus_bytes = _read_corpus(Path(corpus_dir).expanduser().resolve())
    if len(texts) < 2:
        raise ValueError("Au moins deux documents ou exemples textuels sont nécessaires.")
    tokenizer = ByteTokenizer()
    rng = random.Random(1234)
    rng.shuffle(texts)
    split_index = max(1, min(len(texts) - 1, int(len(texts) * 0.9)))
    train_texts, val_texts = texts[:split_index], texts[split_index:]
    def pack_tokens(items: list[str]) -> np.ndarray:
        pieces = []
        for text in items:
            payload = np.frombuffer(text.encode("utf-8", errors="strict"), dtype=np.uint8)
            pieces.append(payload.astype(np.uint16, copy=False))
            pieces.append(np.asarray([tokenizer.EOS], dtype=np.uint16))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint16)

    train_tokens = pack_tokens(train_texts)
    val_tokens = pack_tokens(val_texts)
    if len(train_tokens) < cfg.context_length + 2 or len(val_tokens) < cfg.context_length + 2:
        raise ValueError(
            f"Chaque partition doit contenir au moins {cfg.context_length + 2} octets/token UTF-8."
        )

    class TokenWindows(Dataset):
        def __init__(self, values):
            self.values = torch.from_numpy(np.asarray(values, dtype=np.int32))
            self.starts = _windows(values, cfg.context_length)

        def __len__(self):
            return len(self.starts)

        def __getitem__(self, index):
            start = self.starts[index]
            return self.values[start:start + cfg.context_length].long()

    train_data, val_data = TokenWindows(train_tokens), TokenWindows(val_tokens)
    if not train_data or not val_data:
        raise ValueError("Impossible de créer des fenêtres d'entraînement et de validation.")
    torch.manual_seed(1234)
    model = None
    from .model import CerveauTransformer
    model = CerveauTransformer(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=0.05)
    train_loader = DataLoader(train_data, batch_size=int(batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=int(batch_size), shuffle=False, num_workers=0)
    history, total_steps = [], 0

    for epoch in range(int(epochs)):
        model.train()
        train_loss = 0.0
        train_batches = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch, labels=batch)
            loss = output["loss"]
            if loss is None:
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.item())
            train_batches += 1
            total_steps += 1
            if max_steps and total_steps >= max_steps:
                break
        model.eval()
        val_loss = 0.0
        val_batches = 0
        validation_windows_checked = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch, labels=batch)
                val_loss += float(output["loss"].item())
                val_batches += 1
                validation_windows_checked += int(batch.shape[0])
                if validation_windows_checked >= 512:
                    break
        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss / max(1, train_batches), 6),
            "validation_loss": round(val_loss / max(1, val_batches), 6),
            "optimizer_steps_total": total_steps,
            "validation_windows_checked": validation_windows_checked,
        })
        if max_steps and total_steps >= max_steps:
            break

    counts = model.architecture_counts()
    output_path = Path(checkpoint or
                       Path.home() / ".chatbot-code-ouvert" / "cereau_core" / DEFAULT_CHECKPOINT_NAME).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Le checkpoint {output_path} existe déjà ; il n'a pas été remplacé. "
            "Choisis un nouveau chemin avec --output."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "chatbot-code-ouvert-cereau-v2",
        "config": cfg.as_dict(),
        "model_state_dict": model.state_dict(),
        "tokenizer": {"type": "utf8-byte", "vocab_size": tokenizer.vocab_size},
        "training_report": {
            "initialized_from_random_weights": True,
            "pretrained_weights_used": False,
            "external_downloads": False,
            "corpus_directory": str(Path(corpus_dir).expanduser().resolve()),
            "corpus_bytes": corpus_bytes,
            "documents": len(texts),
            "train_documents": len(train_texts),
            "validation_documents": len(val_texts),
            "train_windows": len(train_data),
            "validation_windows": len(val_data),
            "optimizer_steps": total_steps,
            "history": history,
            "device": str(device),
        },
        "architecture_counts": counts,
    }
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output_path)
    return {
        "status": "trained_from_scratch",
        "checkpoint": str(output_path),
        "architecture_counts": counts,
        "training_report": payload["training_report"],
        "pretrained_weights_used": False,
    }
