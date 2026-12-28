from __future__ import annotations

import io
import zipfile
from pathlib import PurePosixPath

from .config import MAX_IMAGE_BYTES


def analyze_image(image_bytes: bytes, filename: str = "image") -> dict:
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image vide ou supérieure à la limite de 8 Mio")
    try:
        from PIL import Image, ImageStat
    except ImportError:
        return {
            "status": "dependency_missing",
            "message": "Installe Pillow avec : python -m pip install -e '.[vision]'",
            "filename": filename,
            "bytes": len(image_bytes),
        }
    try:
        with Image.open(io.BytesIO(image_bytes)) as original:
            image_format = original.format or "inconnu"
            original.verify()
        with Image.open(io.BytesIO(image_bytes)) as original:
            width, height = original.size
            if width * height > 40_000_000:
                raise ValueError("Image trop grande après décodage")
            image = original.convert("RGB")
            stats = ImageStat.Stat(image)
            mean_rgb = [round(value, 2) for value in stats.mean]
            try:
                import pytesseract
                ocr_text = pytesseract.image_to_string(image, lang="fra+eng").strip()
                ocr_status = "completed"
            except ImportError:
                ocr_text, ocr_status = "", "pytesseract_missing"
            except Exception:
                ocr_text, ocr_status = "", "tesseract_unavailable"
            return {
                "status": "analyzed", "filename": filename, "format": image_format,
                "width": width, "height": height,
                "megapixels": round(width * height / 1_000_000, 3),
                "mean_rgb": mean_rgb, "ocr_status": ocr_status, "ocr_text": ocr_text,
                "semantic_understanding": False,
                "notice": "Les mesures et l'OCR ne reconnaissent pas les objets ou le sens général de la scène.",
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
