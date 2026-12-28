"""Moteur d'images séparé du registre des treize agents."""
from __future__ import annotations

import hashlib
import io

from .config import GenerationConfig
from .offline_backend import OfflineArtBackend
from .fractal_backend import render_fractal
from .tree_backend import render_tree
from .material_backend import MATERIALS, generate_material
from .gallery import save_generation
from .prompt_weights import parse_prompt, flatten_tokens

AVAILABLE_ENGINES = ("auto", "scene", "bloom", "fractal", "tree", "material")

def _stable_seed(prompt: str) -> int:
    return int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "big")

def _select_engine(prompt: str) -> str:
    lowered = prompt.casefold()
    if any(word in lowered for word in ("mandelbrot", "fractale", "fractal", "julia")):
        return "fractal"
    if any(word in lowered for word in ("arbre", "arbres", "tree", "oak", "chêne", "chene", "birch",
                                       "cherry tree", "cerisier", "bouleau", "forêt", "forest")):
        return "tree"
    if any(word in lowered for word in ("texture", "matériau", "materiau", "metal",
                                       "métal", "bois", "wood", "papier", "paper",
                                       "plastique", "plastic", "marbre", "marble",
                                       "pierre", "stone", "acier", "steel")):
        return "material"
    if any(word in lowered for word in ("abstrait", "abstraite", "bloom", "néon abstrait",
                                       "nebuleuse", "nébuleuse", "particles", "particules")):
        return "bloom"
    return "scene"

def generate_image(prompt: str, width: int = 512, height: int = 512,
                   engine: str = "auto", seed: int | None = None) -> tuple[bytes, dict]:
    chosen_seed = _stable_seed(prompt) if seed is None else seed
    config = GenerationConfig(prompt, width, height, chosen_seed).validate()
    if engine not in AVAILABLE_ENGINES:
        raise ValueError(f"Moteur inconnu. Choix disponibles : {', '.join(AVAILABLE_ENGINES)}")
    selected = _select_engine(prompt) if engine == "auto" else engine
    if selected == "scene":
        if not 128 <= width <= 768 or not 128 <= height <= 768:
            raise ValueError("Le moteur scene accepte des dimensions comprises entre 128 et 768 pixels par côté.")
        from brainhub.image_generation.procedural import render_image
        raw, metadata = render_image(prompt, width, height, chosen_seed)
        metadata = {**metadata, "engine": "procedural-scene"}
    elif selected == "tree":
        raw, metadata = render_tree(prompt, width, height, chosen_seed)
    elif selected == "material":
        raw, metadata = generate_material(prompt, width, height, chosen_seed)
    elif selected == "bloom":
        image, metadata = OfflineArtBackend().generate(config)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        raw = buffer.getvalue()
    else:
        image, metadata = render_fractal(config)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        raw = buffer.getvalue()
    metadata = {
        **metadata,
        "seed": chosen_seed,
        "selected_engine": selected,
        "generation_folder": "generation_d_images_agent",
    }
    return raw, metadata

__all__ = [
    "AVAILABLE_ENGINES", "MATERIALS", "GenerationConfig", "generate_image",
    "save_generation", "parse_prompt", "flatten_tokens", "generate_material",
]
