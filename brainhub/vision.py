from __future__ import annotations

import base64
import io
import re
import zipfile
from collections import deque
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageStat

from .config import MAX_IMAGE_BYTES

MAX_DECODED_PIXELS = 40_000_000
REGION_ANALYSIS_SIDE = 256
MAX_RETURNED_REGIONS = 32


def _dominant_colors(image: Image.Image, limit: int = 6) -> list[dict]:
    quantized = image.copy().quantize(colors=max(2, min(limit, 12)),
                                      method=Image.Quantize.FASTOCTREE)
    counts = quantized.getcolors(maxcolors=REGION_ANALYSIS_SIDE ** 2) or []
    palette = quantized.getpalette() or []
    counts.sort(reverse=True)
    total = max(1, sum(count for count, _ in counts))
    result = []
    for count, index in counts[:limit]:
        offset = index * 3
        rgb = palette[offset:offset + 3]
        if len(rgb) == 3:
            result.append({
                "rgb": rgb,
                "hex": "#{:02x}{:02x}{:02x}".format(*rgb),
                "fraction": round(count / total, 4),
            })
    return result


def _connected_color_regions(image: Image.Image,
                             max_regions: int = MAX_RETURNED_REGIONS) -> list[dict]:
    """Find connected regions of similar quantized color, not semantic objects."""
    small = ImageOps.contain(image, (REGION_ANALYSIS_SIDE, REGION_ANALYSIS_SIDE))
    small = small.filter(ImageFilter.MedianFilter(size=3))
    quantized = small.quantize(colors=8, method=Image.Quantize.FASTOCTREE)
    labels = np.asarray(quantized, dtype=np.uint8)
    height, width = labels.shape
    total = height * width
    visited = np.zeros((height, width), dtype=np.bool_)
    min_area = max(10, int(total * 0.0015))
    palette = quantized.getpalette() or []
    regions = []

    for start_y in range(height):
        for start_x in range(width):
            if visited[start_y, start_x]:
                continue
            color_index = int(labels[start_y, start_x])
            visited[start_y, start_x] = True
            queue = deque([(start_y, start_x)])
            area = 0
            sum_x = sum_y = 0
            min_x = max_x = start_x
            min_y = max_y = start_y

            while queue:
                y, x = queue.pop()
                area += 1
                sum_x += x
                sum_y += y
                if x < min_x: min_x = x
                if x > max_x: max_x = x
                if y < min_y: min_y = y
                if y > max_y: max_y = y

                if x > 0 and not visited[y, x - 1] and labels[y, x - 1] == color_index:
                    visited[y, x - 1] = True
                    queue.append((y, x - 1))
                if x + 1 < width and not visited[y, x + 1] and labels[y, x + 1] == color_index:
                    visited[y, x + 1] = True
                    queue.append((y, x + 1))
                if y > 0 and not visited[y - 1, x] and labels[y - 1, x] == color_index:
                    visited[y - 1, x] = True
                    queue.append((y - 1, x))
                if y + 1 < height and not visited[y + 1, x] and labels[y + 1, x] == color_index:
                    visited[y + 1, x] = True
                    queue.append((y + 1, x))

            if area < min_area:
                continue
            box_width = max_x - min_x + 1
            box_height = max_y - min_y + 1
            box_area = max(1, box_width * box_height)
            aspect = box_width / max(1, box_height)
            if aspect >= 2.2:
                geometry = "wide_region"
            elif aspect <= 0.45:
                geometry = "tall_region"
            elif area / box_area >= 0.72:
                geometry = "compact_region"
            else:
                geometry = "irregular_region"
            palette_offset = color_index * 3
            rgb = palette[palette_offset:palette_offset + 3]
            if len(rgb) != 3:
                rgb = [0, 0, 0]
            regions.append({
                "region_id": "",
                "label": None,
                "confidence": None,
                "geometry_hint": geometry,
                "bbox": [
                    round(min_x / width, 4),
                    round(min_y / height, 4),
                    round((max_x + 1) / width, 4),
                    round((max_y + 1) / height, 4),
                ],
                "bbox_pixels": [min_x, min_y, max_x + 1, max_y + 1],
                "centroid": [
                    round((sum_x / area) / width, 4),
                    round((sum_y / area) / height, 4),
                ],
                "area_fraction": round(area / total, 5),
                "dominant_rgb": rgb,
                "segmented_pixels": area,
            })

    regions.sort(key=lambda item: item["segmented_pixels"], reverse=True)
    regions = regions[:max(1, min(int(max_regions), MAX_RETURNED_REGIONS))]
    for index, region in enumerate(regions, start=1):
        region["region_id"] = f"region_{index:03d}"
        region.pop("segmented_pixels", None)
    return regions


def _ocr(image: Image.Image, languages: str) -> dict:
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError:
        return {"status": "pytesseract_missing", "text": "", "words": []}
    try:
        text = pytesseract.image_to_string(image, lang=languages).strip()
        data = pytesseract.image_to_data(image, lang=languages, output_type=Output.DICT)
        words = []
        for index, value in enumerate(data.get("text", [])):
            word = str(value).strip()
            if not word:
                continue
            try:
                confidence = float(data.get("conf", [])[index])
            except (ValueError, IndexError, TypeError):
                confidence = -1.0
            if confidence < 0:
                continue
            words.append({
                "text": word,
                "confidence": round(confidence / 100.0, 3),
                "bbox_pixels": [
                    int(data["left"][index]), int(data["top"][index]),
                    int(data["left"][index] + data["width"][index]),
                    int(data["top"][index] + data["height"][index]),
                ],
            })
        return {"status": "completed", "text": text, "words": words}
    except Exception as exc:
        # Do not echo local paths or process output to an API caller.
        return {"status": "tesseract_unavailable", "text": "", "words": [],
                "notice": type(exc).__name__}


def analyze_image(image_bytes: bytes, filename: str = "image",
                  ocr_languages: str = "fra+eng") -> dict:
    if not isinstance(image_bytes, bytes) or not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image vide ou supérieure à la limite de 8 Mio")
    if not isinstance(ocr_languages, str) or not 1 <= len(ocr_languages) <= 80:
        raise ValueError("Code de langues OCR invalide")
    try:
        with Image.open(io.BytesIO(image_bytes)) as original:
            image_format = original.format or "inconnu"
            original.verify()
        with Image.open(io.BytesIO(image_bytes)) as original:
            width, height = original.size
            if width <= 0 or height <= 0 or width * height > MAX_DECODED_PIXELS:
                raise ValueError("Image trop grande après décodage")
            # Respect display orientation while intentionally omitting EXIF/GPS from the response.
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.load()
            width, height = image.size
            stats = ImageStat.Stat(image)
            mean_rgb = [round(value, 2) for value in stats.mean]
            stddev_rgb = [round(value, 2) for value in stats.stddev]

            analysis_image = ImageOps.contain(image, (REGION_ANALYSIS_SIDE, REGION_ANALYSIS_SIDE))
            grey = ImageOps.grayscale(analysis_image)
            edge_map = grey.filter(ImageFilter.FIND_EDGES)
            edge_array = np.asarray(edge_map, dtype=np.uint8)
            edge_density = float(np.mean(edge_array >= 48))
            regions = _connected_color_regions(image)
            dominant_colors = _dominant_colors(analysis_image)
            ocr = _ocr(image, ocr_languages)

            # Separately inspectable low-resolution crops of segmented pixel regions.
            # These crops are not semantic object detections.
            for region in regions[:12]:
                x0, y0, x1, y1 = region["bbox"]
                left = max(0, int(x0 * width))
                top = max(0, int(y0 * height))
                right = min(width, max(left + 1, int(x1 * width)))
                bottom = min(height, max(top + 1, int(y1 * height)))
                crop = image.crop((left, top, right, bottom))
                crop.thumbnail((128, 128))
                preview = io.BytesIO()
                crop.save(preview, format="PNG", optimize=True)
                region["preview_png_base64"] = base64.b64encode(preview.getvalue()).decode("ascii")

            classifier_status = "not_trained"
            classifier_notice = (
                "Aucun checkpoint de vision local n'est installé : les régions sont localisées "
                "par couleur et connexité, mais leurs catégories sémantiques ne sont pas devinées."
            )
            try:
                from .vision_training import classify_regions
                classifier = classify_regions(image, regions)
                classifier_status = classifier["status"]
                classifier_notice = classifier.get("notice", classifier_notice)
                predictions = classifier.get("predictions", {})
                for region in regions:
                    prediction = predictions.get(region["region_id"])
                    if prediction:
                        region["label"] = prediction["label"]
                        region["confidence"] = prediction["confidence"]
            except ImportError:
                classifier_status = "training_module_missing"
            except Exception as exc:
                classifier_status = "classifier_error"
                classifier_notice = type(exc).__name__

            return {
                "status": "analyzed",
                "filename": str(filename)[:200],
                "format": image_format,
                "width": width,
                "height": height,
                "megapixels": round(width * height / 1_000_000, 3),
                "mean_rgb": mean_rgb,
                "stddev_rgb": stddev_rgb,
                "dominant_colors": dominant_colors,
                "edge_density": round(edge_density, 5),
                "region_count": len(regions),
                "regions": regions,
                "ocr_status": ocr["status"],
                "ocr_text": ocr["text"],
                "ocr_words": ocr["words"],
                "classifier_status": classifier_status,
                "classifier_notice": classifier_notice,
                "semantic_understanding": classifier_status == "trained_classifier",
                "content_safety": {
                    "status": "not_classified",
                    "notice": "Aucun classifieur de modération visuelle n'est entraîné ou configuré."
                },
                "analysis_method": "Pillow + NumPy, segmentation colorimétrique et composants connexes",
                "weights_required_for_pixel_analysis": False,
                "pretrained_weights_downloaded": False,
                "notice": (
                    "Les régions et leurs coordonnées sont des propositions de segmentation, "
                    "pas une détection garantie d'objets. La reconnaissance de catégories exige "
                    "un classifieur entraîné localement sur des exemples étiquetés."
                ),
            }
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("Format d'image invalide ou illisible") from exc


def list_images_in_zip(archive_bytes: bytes, limit: int = 100) -> list[dict]:
    if not archive_bytes or len(archive_bytes) > 20 * 1024 * 1024:
        raise ValueError("Archive vide ou supérieure à 20 Mio")
    found = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            for item in archive.infolist():
                path = PurePosixPath(item.filename)
                if path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
                    if item.file_size <= MAX_IMAGE_BYTES and not path.is_absolute() and ".." not in path.parts:
                        found.append({"name": item.filename, "bytes": item.file_size})
                        if len(found) >= max(1, min(limit, 100)):
                            break
    except zipfile.BadZipFile as exc:
        raise ValueError("Archive ZIP invalide") from exc
    return found


def export_region_crops(image_bytes: bytes, output_dir: str | Path,
                        filename: str = "image") -> dict:
    """Export low-resolution connected-colour regions; these are not semantic objects."""
    result = analyze_image(image_bytes, filename)
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem)[:48] or "image"
    written = []
    for region in result.get("regions", []):
        encoded = region.get("preview_png_base64")
        if not encoded:
            continue
        data = base64.b64decode(encoded, validate=True)
        base_name = f"{stem}_{region['region_id']}.png"
        path = target / base_name
        suffix = 1
        while path.exists():
            path = target / f"{stem}_{region['region_id']}_{suffix}.png"
            suffix += 1
        path.write_bytes(data)
        written.append({
            "region_id": region["region_id"],
            "path": str(path),
            "bbox": region["bbox"],
            "centroid": region["centroid"],
            "geometry_hint": region["geometry_hint"],
            "semantic_label": region.get("label"),
        })
    return {
        "status": "regions_exported",
        "image": str(filename)[:200],
        "region_count": result["region_count"],
        "exported_count": len(written),
        "regions": written,
        "notice": "Les crops sont des segments de pixels connexes, pas nécessairement des objets entiers.",
    }
