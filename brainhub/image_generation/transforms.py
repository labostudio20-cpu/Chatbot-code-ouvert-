from __future__ import annotations

"""Transforms d'images déterministes par Pillow, sans modèle ni poids neuronaux."""

import io
import unicodedata

from .procedural import normalize


MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_OUTPUT_SIDE = 4096


def _supported_style(prompt: str) -> str:
    text = normalize(prompt)
    styles = {
        "pencil": ("crayon", "croquis", "sketch", "pencil", "line art"),
        "watercolor": ("aquarelle", "watercolor", "watercolour", "peinture douce"),
        "pixel": ("pixel", "pixel art", "pixelise", "pixeliser", "8-bit"),
        "cartoon": ("dessin anime", "cartoon", "bande dessinee", "bd", "posterise"),
        "noir": ("noir et blanc", "noir blanc", "monochrome", "black and white", "grayscale", "niveaux de gris"),
        "sepia": ("sepia", "sepia", "vintage", "ancien", "vieille photo"),
        "neon": ("neon", "neon glow", "fluorescent"),
        "vivid": ("vif", "couleurs vives", "sature", "saturation", "vivid", "vibrant"),
        "soft": ("doux", "soft", "pastel", "adoucir"),
        "sharpen": ("net", "nettete", "sharp", "sharpen", "accentuer"),
        "blur": ("flou", "blur", "adoucir fortement"),
    }
    for style, aliases in styles.items():
        if any(alias in text for alias in aliases):
            return style
    raise ValueError(
        "Style non reconnu. Styles disponibles : crayon, aquarelle, pixel art, "
        "cartoon, noir et blanc, sépia, néon, couleurs vives, pastel, netteté ou flou."
    )


def transform_image(image_bytes: bytes, prompt: str, filename: str = "image") -> tuple[bytes, dict]:
    """Transforme une image existante avec un filtre local sans IA entraînée."""
    if not isinstance(image_bytes, bytes) or not image_bytes or len(image_bytes) > MAX_INPUT_BYTES:
        raise ValueError("Image vide ou supérieure à 8 Mio.")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 500:
        raise ValueError("L'instruction de transformation doit contenir 1 à 500 caractères.")

    try:
        from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps
    except ImportError as exc:
        raise RuntimeError(
            "Pillow est nécessaire pour transformer une image. "
            "Installe le projet avec : python -m pip install -e ."
        ) from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source_format = source.format or "unknown"
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            width, height = source.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image trop grande : limite de 20 mégapixels.")
            if max(width, height) > MAX_OUTPUT_SIDE:
                source.thumbnail((MAX_OUTPUT_SIDE, MAX_OUTPUT_SIDE), Image.Resampling.LANCZOS)
            image = source.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Format d'image invalide, corrompu ou trop volumineux.") from exc

    style = _supported_style(prompt)
    if style == "pencil":
        gray = ImageOps.grayscale(image)
        inverted = ImageOps.invert(gray)
        blurred = inverted.filter(ImageFilter.GaussianBlur(radius=max(5, min(image.size) / 40)))
        result = ImageChops.dodge(gray, blurred)
        result = ImageEnhance.Contrast(result).enhance(1.15).convert("RGB")
    elif style == "watercolor":
        result = image.filter(ImageFilter.SMOOTH_MORE)
        result = ImageEnhance.Color(result).enhance(1.25)
        result = ImageEnhance.Contrast(result).enhance(0.92)
    elif style == "pixel":
        small = image.resize((max(1, image.width // 12), max(1, image.height // 12)),
                             Image.Resampling.BOX)
        result = small.resize(image.size, Image.Resampling.NEAREST)
    elif style == "cartoon":
        result = ImageOps.posterize(image, 4).filter(ImageFilter.MedianFilter(size=5))
        edges = image.filter(ImageFilter.FIND_EDGES).convert("L")
        edges = ImageOps.invert(ImageOps.autocontrast(edges))
        result = Image.composite(result, Image.new("RGB", image.size, (25, 25, 30)), edges)
    elif style == "noir":
        result = ImageOps.grayscale(image)
        result = ImageEnhance.Contrast(result).enhance(1.35).convert("RGB")
    elif style == "sepia":
        gray = ImageOps.grayscale(image)
        result = ImageOps.colorize(gray, black="#38251b", white="#f4dfb3")
    elif style == "neon":
        edges = image.filter(ImageFilter.FIND_EDGES).convert("L")
        edges = ImageOps.autocontrast(edges)
        result = ImageOps.colorize(edges, black="#09051e", white="#55f4ff")
    elif style == "vivid":
        result = ImageEnhance.Color(image).enhance(1.65)
        result = ImageEnhance.Contrast(result).enhance(1.12)
    elif style == "soft":
        result = ImageEnhance.Color(image).enhance(0.75)
        result = ImageEnhance.Contrast(result).enhance(0.92)
        result = result.filter(ImageFilter.SMOOTH)
    elif style == "sharpen":
        result = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    else:  # blur
        result = image.filter(ImageFilter.GaussianBlur(radius=max(1, min(image.size) / 80)))

    output = io.BytesIO()
    result.save(output, format="PNG", optimize=True)
    return output.getvalue(), {
        "engine": "pillow-rule-based-transform",
        "weights_required": False,
        "external_model_required": False,
        "style": style,
        "source_format": source_format,
        "width": result.width,
        "height": result.height,
        "filename": str(filename)[:200],
        "quality_notice": (
            "Transformation de pixels et filtres classiques ; aucune compréhension "
            "sémantique de la scène, aucun modèle génératif et aucun poids."
        ),
    }
