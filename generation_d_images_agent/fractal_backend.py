"""Mathematical image synthesis (Mandelbrot/Julia), no training or weights."""
from __future__ import annotations
import hashlib
import numpy as np
from PIL import Image
from .config import GenerationConfig
def render_fractal(config:GenerationConfig)->tuple[Image.Image,dict]:
    config.validate()
    width,height=config.width,config.height
    digest=hashlib.sha256(config.prompt.encode("utf-8")).digest()
    is_julia=any(word in config.prompt.lower() for word in ("julia","julia set","ensemble de julia"))
    x=np.linspace(-2.2,1.0,width,dtype=np.float64)
    y=np.linspace(-1.6,1.6,height,dtype=np.float64)
    xx,yy=np.meshgrid(x,y)
    points=xx+1j*yy
    if is_julia:
        c=complex(-0.7+digest[0]/2550.0,0.27015+digest[1]/2550.0)
        z=points.copy()
    else:
        c,z=points,np.zeros_like(points)
    escaped=np.zeros((height,width),dtype=np.float64)
    active=np.ones((height,width),dtype=bool)
    max_iter=90
    for iteration in range(max_iter):
        z[active]=z[active]*z[active]+(c if is_julia else c[active])
        magnitude=np.abs(z)
        newly=active&(magnitude>2.0)
        escaped[newly]=iteration+1
        active&=~newly
        if not active.any(): break
    phase=np.clip(np.log1p(escaped)/np.log1p(max_iter),0,1)
    red=np.clip(20+220*np.sin(phase*np.pi),0,255)
    green=np.clip(18+200*np.sin(phase*np.pi*1.7+0.6),0,255)
    blue=np.clip(45+205*np.cos(phase*np.pi*1.3),0,255)
    rgb=np.stack((red,green,blue),axis=-1).astype(np.uint8)
    rgb[active]=(5,7,18)
    return Image.fromarray(rgb,mode="RGB"),{"engine":"mathematical-fractal","weights_required":False,
        "external_model_required":False,"seed":config.seed,"width":width,"height":height,
        "fractal":"julia" if is_julia else "mandelbrot",
        "quality_notice":"Image mathématique déterministe ; ce n'est pas un modèle appris."}
