"""Small region classifier trained locally from random initialization.

Dataset layout: dataset/class_name/*.jpg. No pretrained backbone, checkpoint
download, model hub, or network call is used. A local checkpoint is created only
after the owner explicitly starts training.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import HOME

IMAGE_SIZE = 64
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_CHECKPOINT = Path(os.environ.get(
    "BRAINHUB_VISION_CHECKPOINT", str(HOME / "vision_models" / "regions_from_scratch.pt")
)).expanduser()


def _build_network(num_classes: int):
    import torch.nn as nn

    class RegionCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Linear(64, num_classes)

        def forward(self, value):
            return self.classifier(self.features(value).flatten(1))

    return RegionCNN()


def _image_tensor(image: Image.Image):
    import torch

    resized = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _dataset_index(dataset_dir: Path):
    classes = sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())
    if len(classes) < 2:
        raise ValueError("Le dataset doit contenir au moins deux dossiers de classes.")
    rows = []
    for class_index, class_name in enumerate(classes):
        paths = sorted(
            path for path in (dataset_dir / class_name).rglob("*")
            if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        )
        if len(paths) < 20:
            raise ValueError(f"La classe {class_name!r} doit contenir au moins 20 crops étiquetés.")
        rows.extend((path, class_index) for path in paths)
    return classes, rows


def train_region_classifier(dataset_dir: str | Path,
                            checkpoint: str | Path = DEFAULT_CHECKPOINT,
                            epochs: int = 8, batch_size: int = 16,
                            learning_rate: float = 0.001) -> dict:
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset, DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch est nécessaire uniquement pour l'entraînement : "
            "python -m pip install -e '.[vision-training]'"
        ) from exc

    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Dossier de dataset introuvable.")
    if isinstance(epochs, bool) or not 1 <= int(epochs) <= 100:
        raise ValueError("epochs doit être compris entre 1 et 100.")
    if isinstance(batch_size, bool) or not 1 <= int(batch_size) <= 128:
        raise ValueError("batch_size doit être compris entre 1 et 128.")
    if not 1e-5 <= float(learning_rate) <= 0.1:
        raise ValueError("learning_rate hors limites.")
    classes, rows = _dataset_index(root)

    rng = random.Random(731)
    grouped = {index: [] for index in range(len(classes))}
    for row in rows:
        grouped[row[1]].append(row)
    train_rows, validation_rows = [], []
    for examples in grouped.values():
        rng.shuffle(examples)
        split = max(1, int(len(examples) * 0.2))
        validation_rows.extend(examples[:split])
        train_rows.extend(examples[split:])
    if not train_rows or not validation_rows:
        raise ValueError("Le dataset ne permet pas de créer train et validation.")

    class ImageFolder(Dataset):
        def __init__(self, examples):
            self.examples = examples

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            path, label = self.examples[index]
            try:
                with Image.open(path) as img:
                    tensor = _image_tensor(img)
            except Exception as exc:
                raise ValueError(f"Image de dataset illisible : {path.name}") from exc
            return tensor, label

    torch.manual_seed(731)
    model = _build_network(len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate))
    loss_function = nn.CrossEntropyLoss()
    train_loader = DataLoader(ImageFolder(train_rows), batch_size=int(batch_size),
                              shuffle=True, num_workers=0)
    validation_loader = DataLoader(ImageFolder(validation_rows), batch_size=int(batch_size),
                                   shuffle=False, num_workers=0)
    history = []

    for epoch in range(int(epochs)):
        model.train()
        train_loss = 0.0
        train_correct = train_total = 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * labels.numel()
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_total += int(labels.numel())

        model.eval()
        val_loss = 0.0
        val_correct = val_total = 0
        with torch.no_grad():
            for images, labels in validation_loader:
                logits = model(images)
                loss = loss_function(logits, labels)
                val_loss += float(loss.item()) * labels.numel()
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_total += int(labels.numel())
        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss / max(1, train_total), 5),
            "train_accuracy": round(train_correct / max(1, train_total), 5),
            "validation_loss": round(val_loss / max(1, val_total), 5),
            "validation_accuracy": round(val_correct / max(1, val_total), 5),
        })

    output = Path(checkpoint).expanduser().resolve()
    if output.exists():
        raise FileExistsError(
            f"Le checkpoint {output} existe déjà ; aucun ancien modèle n'a été écrasé. "
            "Choisis un autre --output."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "chatbot-code-ouvert-region-cnn-v1",
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "model_state_dict": model.state_dict(),
        "training": {
            "initialization": "random",
            "pretrained_weights_used": False,
            "external_downloads": False,
            "train_images": len(train_rows),
            "validation_images": len(validation_rows),
            "epochs": int(epochs),
            "history": history,
        },
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {
        "status": "trained_from_scratch",
        "checkpoint": str(output),
        "classes": classes,
        "train_images": len(train_rows),
        "validation_images": len(validation_rows),
        "pretrained_weights_used": False,
        "training": payload["training"],
        "notice": "La qualité dépend de la diversité, de l'étiquetage et du volume du dataset local.",
    }


def classify_regions(image: Image.Image, regions: list[dict],
                     checkpoint: str | Path = DEFAULT_CHECKPOINT,
                     confidence_threshold: float = 0.55) -> dict:
    path = Path(checkpoint).expanduser()
    if not path.is_file():
        return {"status": "not_trained", "predictions": {},
                "notice": "Aucun classifieur entraîné localement ; seules les régions de pixels sont disponibles."}
    try:
        import torch
    except ImportError:
        return {"status": "pytorch_missing", "predictions": {},
                "notice": "Checkpoint présent mais PyTorch n'est pas installé."}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != "chatbot-code-ouvert-region-cnn-v1":
            raise ValueError("Format de checkpoint non reconnu.")
        classes = payload["classes"]
        model = _build_network(len(classes))
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
    except Exception as exc:
        return {"status": "checkpoint_invalid", "predictions": {},
                "notice": type(exc).__name__}

    predictions = {}
    with torch.no_grad():
        for region in regions:
            x0, y0, x1, y1 = region["bbox"]
            left = max(0, int(x0 * image.width))
            top = max(0, int(y0 * image.height))
            right = max(left + 1, int(x1 * image.width))
            bottom = max(top + 1, int(y1 * image.height))
            crop = image.crop((left, top, min(image.width, right), min(image.height, bottom)))
            logits = model(_image_tensor(crop).unsqueeze(0))
            probability = torch.softmax(logits, dim=1)[0]
            score, class_index = torch.max(probability, dim=0)
            confidence = float(score.item())
            if confidence >= confidence_threshold:
                predictions[region["region_id"]] = {
                    "label": classes[int(class_index.item())],
                    "confidence": round(confidence, 4),
                }
    return {
        "status": "trained_classifier",
        "predictions": predictions,
        "notice": "Labels produits par un petit CNN entraîné depuis zéro sur les images étiquetées locales.",
    }


def classifier_status(checkpoint: str | Path = DEFAULT_CHECKPOINT) -> dict:
    path = Path(checkpoint).expanduser()
    return {
        "available": path.is_file(),
        "checkpoint": str(path),
        "pretrained_weights_required": False,
        "training_required": True,
        "method": "CNN régional compact entraîné depuis une initialisation aléatoire",
    }
