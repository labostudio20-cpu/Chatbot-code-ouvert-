"""Moteur d'images séparé du registre des treize agents."""
from __future__ import annotations
import hashlib,io
from .config import GenerationConfig
from .offline_backend import OfflineArtBackend
from .fractal_backend import render_fractal
from .gallery import save_generation
from .prompt_weights import parse_prompt,flatten_tokens
AVAILABLE_ENGINES=("auto","scene","bloom","fractal")
def _stable_seed(prompt:str)->int:
    return int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4],"big")
def generate_image(prompt:str,width:int=512,height:int=512,engine:str="auto",seed:int|None=None)->tuple[bytes,dict]:
    chosen_seed=_stable_seed(prompt) if seed is None else seed
    config=GenerationConfig(prompt,width,height,chosen_seed).validate()
    if engine not in AVAILABLE_ENGINES:
        raise ValueError(f"Moteur inconnu. Choix disponibles : {', '.join(AVAILABLE_ENGINES)}")
    selected=engine
    lowered=prompt.lower()
    if selected=="auto":
        if any(word in lowered for word in ("mandelbrot","fractale","fractal","julia")): selected="fractal"
        elif any(word in lowered for word in ("abstrait","abstraite","bloom","néon abstrait","nebuleuse","nébuleuse")): selected="bloom"
        else: selected="scene"
    if selected=="scene":
        if not 128 <= width <= 768 or not 128 <= height <= 768:
            raise ValueError("Le moteur scene accepte des dimensions comprises entre 128 et 768 pixels par côté.")
        from brainhub.image_generation.procedural import render_image
        raw,metadata=render_image(prompt,width,height,chosen_seed)
        metadata={**metadata,"engine":"procedural-scene","seed":chosen_seed,"generation_folder":"generation_d_images_agent"}
    else:
        image,metadata=OfflineArtBackend().generate(config) if selected=="bloom" else render_fractal(config)
        buffer=io.BytesIO()
        image.save(buffer,format="PNG",optimize=True)
        raw=buffer.getvalue()
        metadata={**metadata,"generation_folder":"generation_d_images_agent"}
    return raw,metadata
__all__=["AVAILABLE_ENGINES","GenerationConfig","generate_image","save_generation","parse_prompt","flatten_tokens"]
