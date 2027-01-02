"""Détecteur d'objets local entraîné depuis zéro ; aucun poids préentraîné."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_SIDE = 128
GRID_SIZE = 16
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
SUPPORTED = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_CHECKPOINT = Path(os.environ.get(
    "BRAINHUB_OBJECT_DETECTOR",
    Path.home() / ".chatbot-code-ouvert" / "vision_models" / "object_detector_from_scratch.pt",
)).expanduser()


def _safe_image_path(root: Path, file_name: str) -> Path:
    if not isinstance(file_name, str) or not file_name or len(file_name) > 500:
        raise ValueError("Nom d'image COCO invalide.")
    candidate = (root / file_name).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("Le chemin d'image sort du répertoire du dataset.")
    if candidate.suffix.casefold() not in SUPPORTED or not candidate.is_file():
        raise ValueError(f"Image du dataset absente ou non prise en charge : {Path(file_name).name}")
    return candidate


def load_coco_dataset(annotation_file: str | Path, image_root: str | Path) -> dict:
    """Valide un sous-ensemble COCO ; chemins absolus et traversées sont refusés."""
    annotation_path = Path(annotation_file).expanduser().resolve()
    root = Path(image_root).expanduser().resolve()
    if not annotation_path.is_file() or not root.is_dir():
        raise ValueError("Fichier d'annotations COCO ou dossier d'images introuvable.")
    try:
        document = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Fichier COCO JSON invalide ou illisible.") from exc
    if not isinstance(document, dict):
        raise ValueError("Le document COCO doit être un objet JSON.")
    categories, images, annotations = (
        document.get("categories"), document.get("images"), document.get("annotations")
    )
    if not all(isinstance(value, list) for value in (categories, images, annotations)):
        raise ValueError("Le COCO doit contenir les listes categories, images et annotations.")

    normalized_categories = []
    seen_category_ids = set()
    for item in categories:
        if not isinstance(item, dict):
            raise ValueError("Catégorie COCO invalide.")
        category_id, name = item.get("id"), item.get("name")
        if isinstance(category_id, bool) or not isinstance(category_id, int) or category_id < 0:
            raise ValueError("Identifiant de catégorie COCO invalide.")
        if category_id in seen_category_ids or not isinstance(name, str) or not name.strip():
            raise ValueError("Catégorie COCO dupliquée ou sans nom.")
        seen_category_ids.add(category_id)
        normalized_categories.append({"id": category_id, "name": name.strip()})
    normalized_categories.sort(key=lambda item: item["id"])
    if not normalized_categories:
        raise ValueError("Le dataset COCO doit déclarer au moins une catégorie.")
    category_to_index = {item["id"]: index for index, item in enumerate(normalized_categories)}

    image_map: dict[int, dict] = {}
    for item in images:
        if not isinstance(item, dict):
            raise ValueError("Entrée image COCO invalide.")
        image_id, file_name = item.get("id"), item.get("file_name")
        if isinstance(image_id, bool) or not isinstance(image_id, int) or image_id < 0:
            raise ValueError("Identifiant d'image COCO invalide.")
        if image_id in image_map:
            raise ValueError("Identifiant d'image COCO dupliqué.")
        path = _safe_image_path(root, file_name)
        image_map[image_id] = {"id": image_id, "file_name": file_name, "path": str(path), "boxes": []}
    if len(image_map) < 2:
        raise ValueError("Au moins deux images sont requises pour train et validation.")

    invalid_annotations = 0
    for item in annotations:
        if not isinstance(item, dict):
            invalid_annotations += 1
            continue
        image_id, category_id, bbox = item.get("image_id"), item.get("category_id"), item.get("bbox")
        if (isinstance(image_id, bool) or not isinstance(image_id, int)
                or isinstance(category_id, bool) or not isinstance(category_id, int)
                or image_id not in image_map or category_id not in category_to_index):
            invalid_annotations += 1
            continue
        if item.get("iscrowd", 0):
            continue
        if (not isinstance(bbox, list) or len(bbox) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox)):
            invalid_annotations += 1
            continue
        x, y, width, height = map(float, bbox)
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            invalid_annotations += 1
            continue
        image_map[image_id]["boxes"].append({
            "category_index": category_to_index[category_id], "bbox": [x, y, width, height],
        })
    rows = sorted(image_map.values(), key=lambda item: item["id"])
    return {
        "categories": normalized_categories,
        "category_to_index": category_to_index,
        "images": rows,
        "invalid_annotations_skipped": invalid_annotations,
        "annotation_count": sum(len(item["boxes"]) for item in rows),
        "image_root": str(root),
    }


def _letterbox(image: Image.Image) -> tuple[Image.Image, float, int, int]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = min(IMAGE_SIDE / image.width, IMAGE_SIDE / image.height)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), (114, 114, 114))
    pad_x, pad_y = (IMAGE_SIDE - width) // 2, (IMAGE_SIDE - height) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def _encode_targets(boxes: list[dict], original_size: tuple[int, int],
                    scale: float, pad_x: int, pad_y: int):
    import torch

    objectness = torch.zeros((GRID_SIZE, GRID_SIZE), dtype=torch.float32)
    classes = torch.full((GRID_SIZE, GRID_SIZE), -1, dtype=torch.long)
    targets = torch.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=torch.float32)
    original_width, original_height = original_size
    collisions = 0
    for item in boxes:
        x, y, width, height = item["bbox"]
        x0, y0 = max(0.0, min(float(original_width), x)), max(0.0, min(float(original_height), y))
        x1 = max(0.0, min(float(original_width), x + width))
        y1 = max(0.0, min(float(original_height), y + height))
        if x1 <= x0 or y1 <= y0:
            continue
        left, top = (x0 * scale + pad_x) / IMAGE_SIDE, (y0 * scale + pad_y) / IMAGE_SIDE
        right, bottom = (x1 * scale + pad_x) / IMAGE_SIDE, (y1 * scale + pad_y) / IMAGE_SIDE
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        cell_x = min(GRID_SIZE - 1, max(0, int(center_x * GRID_SIZE)))
        cell_y = min(GRID_SIZE - 1, max(0, int(center_y * GRID_SIZE)))
        if objectness[cell_y, cell_x] > 0:
            collisions += 1
            continue
        objectness[cell_y, cell_x] = 1.0
        classes[cell_y, cell_x] = int(item["category_index"])
        targets[cell_y, cell_x] = torch.tensor([
            center_x * GRID_SIZE - cell_x, center_y * GRID_SIZE - cell_y,
            max(0.001, min(1.0, right - left)),
            max(0.001, min(1.0, bottom - top)),
        ])
    return objectness, classes, targets, collisions


def _build_detector(num_classes: int):
    import torch.nn as nn

    class ConvBlock(nn.Sequential):
        def __init__(self, inputs: int, outputs: int):
            super().__init__(
                nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.SiLU(inplace=True),
            )

    class ObjectDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                ConvBlock(3, 24), ConvBlock(24, 48), ConvBlock(48, 96),
            )
            self.head = nn.Conv2d(96, 5 + num_classes, kernel_size=1)

        def forward(self, images):
            return self.head(self.features(images))

    return ObjectDetector()


def _image_tensor(image: Image.Image):
    import numpy as np
    import torch

    boxed, _, _, _ = _letterbox(image)
    return torch.from_numpy(np.asarray(boxed, dtype="float32") / 255.0).permute(2, 0, 1).contiguous()


def train_object_detector(annotation_file: str | Path, image_root: str | Path,
                          checkpoint: str | Path = DEFAULT_CHECKPOINT,
                          epochs: int = 20, batch_size: int = 8,
                          learning_rate: float = 0.001, seed: int = 731) -> dict:
    """Entraîne un petit détecteur supervisé sans télécharger de paramètres."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch est requis uniquement pour l'entraînement : "
            "python -m pip install -e '.[vision-training]'"
        ) from exc
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 200:
        raise ValueError("epochs doit être un entier compris entre 1 et 200.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 64:
        raise ValueError("batch_size doit être un entier compris entre 1 et 64.")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) \
            or not math.isfinite(float(learning_rate)) or not 1e-5 <= float(learning_rate) <= 0.05:
        raise ValueError("learning_rate doit être compris entre 0.00001 et 0.05.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed doit être un entier.")
    dataset_info = load_coco_dataset(annotation_file, image_root)
    rows = dataset_info["images"]
    if dataset_info["annotation_count"] < 1:
        raise ValueError("Le dataset ne contient aucune boîte valide.")
    output = Path(checkpoint).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Checkpoint existant : aucun modèle précédent ne sera écrasé.")

    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    validation_size = max(1, int(round(len(shuffled) * 0.2)))
    validation_rows, training_rows = shuffled[:validation_size], shuffled[validation_size:]
    if not training_rows:
        raise ValueError("Pas assez d'images pour créer les ensembles train et validation.")

    class CocoBoxes(Dataset):
        def __init__(self, examples):
            self.examples = examples
        def __len__(self):
            return len(self.examples)
        def __getitem__(self, index):
            row = self.examples[index]
            try:
                with Image.open(row["path"]) as source:
                    source.load()
                    original = ImageOps.exif_transpose(source).convert("RGB")
                original_size = original.size
                boxed, scale, pad_x, pad_y = _letterbox(original)
                image_tensor = _image_tensor(boxed)
                objectness, classes, targets, collisions = _encode_targets(
                    row["boxes"], original_size, scale, pad_x, pad_y
                )
            except Exception as exc:
                raise ValueError(f"Image COCO illisible : {Path(row['file_name']).name}") from exc
            return image_tensor, objectness, classes, targets, collisions

    torch.manual_seed(seed)
    model = _build_detector(len(dataset_info["categories"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate))
    objectness_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    class_loss_fn, box_loss_fn = nn.CrossEntropyLoss(), nn.SmoothL1Loss()
    train_loader = DataLoader(CocoBoxes(training_rows), batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(CocoBoxes(validation_rows), batch_size=batch_size, shuffle=False, num_workers=0)
    history, collisions_total = [], 0

    def batch_loss(logits, objectness, classes, boxes):
        obj_logits = logits[:, 0]
        class_logits = logits[:, 1:1 + len(dataset_info["categories"])]
        box_logits = logits[:, 1 + len(dataset_info["categories"]):].permute(0, 2, 3, 1)
        positive = objectness > 0
        obj_loss = objectness_loss_fn(obj_logits, objectness)
        if positive.any():
            cls_loss = class_loss_fn(class_logits.permute(0, 2, 3, 1)[positive], classes[positive])
            reg_loss = box_loss_fn(torch.sigmoid(box_logits[positive]), boxes[positive])
        else:
            cls_loss, reg_loss = obj_loss * 0.0, obj_loss * 0.0
        return obj_loss + cls_loss + 4.0 * reg_loss

    for epoch in range(epochs):
        model.train()
        train_total = train_batches = 0
        for images, objectness, classes, boxes, collisions in train_loader:
            collisions_total += int(collisions.sum().item())
            loss = batch_loss(model(images), objectness, classes, boxes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach().item())
            train_batches += 1
        model.eval()
        val_total = val_batches = 0
        with torch.no_grad():
            for images, objectness, classes, boxes, _ in validation_loader:
                val_total += float(batch_loss(model(images), objectness, classes, boxes).item())
                val_batches += 1
        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_total / max(1, train_batches), 6),
            "validation_loss": round(val_total / max(1, val_batches), 6),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "chatbot-code-ouvert-object-detector-v1",
        "image_side": IMAGE_SIDE, "grid_size": GRID_SIZE,
        "categories": dataset_info["categories"], "model_state_dict": model.state_dict(),
        "training": {
            "initialization": "random", "pretrained_weights_used": False,
            "external_downloads": False, "dataset_images": len(rows),
            "annotated_boxes": dataset_info["annotation_count"],
            "invalid_annotations_skipped": dataset_info["invalid_annotations_skipped"],
            "grid_collisions_skipped": collisions_total, "epochs": epochs,
            "history": history, "seed": seed,
        },
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return {
        "status": "trained_from_scratch", "checkpoint": str(output),
        "categories": [item["name"] for item in dataset_info["categories"]],
        "training": payload["training"], "pretrained_weights_used": False,
        "notice": "Détecteur à une boîte par cellule ; les pertes train/validation ne sont pas une mAP.",
    }


def _box_iou(left: list[float], right: list[float]) -> float:
    ix0, iy0, ix1, iy1 = max(left[0], right[0]), max(left[1], right[1]), min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(1e-9, area_left + area_right - intersection)


def _nms(detections: list[dict], threshold: float = 0.45, limit: int = 100) -> list[dict]:
    selected = []
    for class_id in sorted({item["class_id"] for item in detections}):
        candidates = sorted(
            (item for item in detections if item["class_id"] == class_id),
            key=lambda item: item["confidence"], reverse=True,
        )
        while candidates and len(selected) < limit:
            best = candidates.pop(0)
            selected.append(best)
            candidates = [item for item in candidates if _box_iou(best["bbox"], item["bbox"]) <= threshold]
    return sorted(selected, key=lambda item: item["confidence"], reverse=True)[:limit]


def object_detector_status(checkpoint: str | Path = DEFAULT_CHECKPOINT) -> dict:
    path = Path(checkpoint).expanduser()
    return {
        "available": path.is_file(), "checkpoint": str(path),
        "training_required": True, "pretrained_weights_required": False,
        "architecture": "CNN compact + tête de détection 16x16",
        "dataset_format": "COCO JSON", "image_side": IMAGE_SIDE, "grid_size": GRID_SIZE,
    }


def detect_objects(image_bytes: bytes, filename: str = "image",
                   checkpoint: str | Path = DEFAULT_CHECKPOINT,
                   confidence_threshold: float = 0.35) -> dict:
    """Retourne des boîtes/classes seulement si un checkpoint local valide existe."""
    if not isinstance(image_bytes, bytes) or not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image vide ou supérieure à la limite de 8 Mio.")
    if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, (int, float)) \
            or not 0.05 <= float(confidence_threshold) <= 0.95:
        raise ValueError("confidence_threshold doit être compris entre 0.05 et 0.95.")
    import io
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
            if original.width <= 0 or original.height <= 0 or original.width * original.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image trop grande après décodage.")
            original.load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Image invalide ou illisible.") from exc

    path = Path(checkpoint).expanduser()
    if not path.is_file():
        return {
            "status": "not_trained", "filename": str(filename)[:200],
            "width": original.width, "height": original.height, "detections": [],
            "content_safety": {"status": "not_classified"},
            "notice": "Aucun détecteur entraîné : aucun objet ni contenu sensible n'est inventé.",
            "pretrained_weights_used": False,
        }
    try:
        import numpy as np
        import torch
        original_width, original_height = original.size
        boxed, scale, pad_x, pad_y = _letterbox(original)
        tensor = torch.from_numpy(np.asarray(boxed, dtype="float32") / 255.0).permute(2, 0, 1).contiguous().unsqueeze(0)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != "chatbot-code-ouvert-object-detector-v1":
            raise ValueError("Format de checkpoint du détecteur non reconnu.")
        categories = payload["categories"]
        if payload.get("image_side") != IMAGE_SIDE or payload.get("grid_size") != GRID_SIZE or not isinstance(categories, list) or not categories:
            raise ValueError("Métadonnées du détecteur invalides.")
        model = _build_detector(len(categories))
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        with torch.no_grad():
            output = model(tensor)[0]
            objectness = torch.sigmoid(output[0])
            class_probs = torch.softmax(output[1:1 + len(categories)], dim=0)
            box_values = torch.sigmoid(output[1 + len(categories):])
        detections = []
        for cell_y in range(GRID_SIZE):
            for cell_x in range(GRID_SIZE):
                class_score, class_index = torch.max(class_probs[:, cell_y, cell_x], dim=0)
                score = float((objectness[cell_y, cell_x] * class_score).item())
                if score < float(confidence_threshold):
                    continue
                offset_x, offset_y, width, height = [float(value) for value in box_values[:, cell_y, cell_x]]
                center_x, center_y = (cell_x + offset_x) / GRID_SIZE, (cell_y + offset_y) / GRID_SIZE
                x0, y0 = max(0.0, center_x - width / 2), max(0.0, center_y - height / 2)
                x1, y1 = min(1.0, center_x + width / 2), min(1.0, center_y + height / 2)
                px0, py0 = (x0 * IMAGE_SIDE - pad_x) / scale, (y0 * IMAGE_SIDE - pad_y) / scale
                px1, py1 = (x1 * IMAGE_SIDE - pad_x) / scale, (y1 * IMAGE_SIDE - pad_y) / scale
                px0, py0 = max(0.0, px0), max(0.0, py0)
                px1, py1 = min(float(original_width), px1), min(float(original_height), py1)
                if px1 <= px0 or py1 <= py0:
                    continue
                index = int(class_index.item())
                if not 0 <= index < len(categories):
                    continue
                detections.append({
                    "class_id": index, "label": str(categories[index]["name"]),
                    "confidence": round(score, 4),
                    "bbox": [round(px0 / original_width, 5), round(py0 / original_height, 5),
                             round(px1 / original_width, 5), round(py1 / original_height, 5)],
                    "bbox_pixels": [round(px0), round(py0), round(px1), round(py1)],
                    "center": [round(((px0 + px1) / 2) / original_width, 5),
                               round(((py0 + py1) / 2) / original_height, 5)],
                })
        detections = _nms(detections)
        return {
            "status": "detected", "filename": str(filename)[:200],
            "width": original_width, "height": original_height, "detections": detections,
            "detector_status": "trained_from_scratch",
            "categories": [item["name"] for item in categories],
            "content_safety": {"status": "not_classified"},
            "pretrained_weights_used": False,
            "notice": "Reconnaissance limitée aux classes apprises sur le dataset local.",
        }
    except Exception as exc:
        return {
            "status": "checkpoint_invalid", "filename": str(filename)[:200],
            "detections": [], "content_safety": {"status": "not_classified"},
            "notice": f"Détecteur indisponible : {type(exc).__name__}.",
        }
