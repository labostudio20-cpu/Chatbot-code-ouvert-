from __future__ import annotations

import os
from pathlib import Path

from .config import CerveauConfig
from .tokenizer import ByteTokenizer

DEFAULT_CHECKPOINT = (
    Path.home() / ".chatbot-code-ouvert" / "cereau_core" / "compact-byte-transformer.pt"
)

class CerveauRuntime:
    """Loads only a locally trained checkpoint; never downloads model weights."""
    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT,
                 enabled: bool | None = None):
        configured_checkpoint = os.environ.get("BRAINHUB_CEREAU_CHECKPOINT", str(checkpoint))
        self.checkpoint = Path(configured_checkpoint).expanduser()
        self.enabled = (os.environ.get("BRAINHUB_ENABLE_CEREAU_GENERATION", "0") == "1"
                        if enabled is None else bool(enabled))
        self.model = None
        self.tokenizer = ByteTokenizer()
        self.training_report = {}
        self.load_error = None
        if self.enabled and self.checkpoint.is_file():
            self._load()

    def _load(self) -> None:
        try:
            import torch
            from .model import CerveauTransformer
            payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if payload.get("format") != "chatbot-code-ouvert-cereau-v2":
                raise ValueError("Format de checkpoint Cerveau non reconnu.")
            cfg = CerveauConfig(**payload["config"])
            cfg.validate()
            model = CerveauTransformer(cfg)
            model.load_state_dict(payload["model_state_dict"])
            model.eval()
            self.model = model
            self.training_report = payload.get("training_report", {})
        except Exception as exc:
            self.load_error = type(exc).__name__
            self.model = None

    def status(self) -> dict:
        available = self.checkpoint.is_file()
        counts = self.model.architecture_counts() if self.model is not None else None
        return {
            "checkpoint_available": available,
            "loaded": self.model is not None,
            "enabled": self.enabled and self.model is not None,
            "checkpoint": str(self.checkpoint),
            "architecture_counts": counts,
            "training": self.training_report,
            "pretrained_weights_required": False,
            "pretrained_weights_downloaded": False,
            "load_error": self.load_error,
            "notice": "Modèle expérimental entraîné localement ; performances à évaluer sur un jeu indépendant.",
        }

    @staticmethod
    def _sample(logits, temperature: float, top_k: int):
        import torch
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        logits = logits / max(float(temperature), 1e-4)
        if top_k > 0:
            values, _ = torch.topk(logits, min(int(top_k), logits.numel()))
            logits[logits < values[-1]] = -float("inf")
        probabilities = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probabilities, num_samples=1).item())

    def generate(self, prompt: str, max_new_tokens: int = 96,
                 temperature: float = 0.7, top_k: int = 32) -> str:
        if not self.enabled or self.model is None:
            raise RuntimeError("La génération Cerveau est désactivée ou aucun checkpoint local n'est chargé.")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Le prompt est vide.")
        if not 1 <= max_new_tokens <= 256:
            raise ValueError("max_new_tokens doit être compris entre 1 et 256.")
        import torch
        ids = self.tokenizer.encode(prompt)
        for _ in range(max_new_tokens):
            context = ids[-self.model.cfg.context_length:]
            input_ids = torch.tensor([context], dtype=torch.long)
            with torch.no_grad():
                logits = self.model(input_ids)["logits"][0, -1].clone()
            next_id = self._sample(logits, temperature, top_k)
            if next_id == self.tokenizer.EOS:
                break
            if next_id < 256:
                ids.append(next_id)
        return self.tokenizer.decode(ids[len(self.tokenizer.encode(prompt)):]).strip()
