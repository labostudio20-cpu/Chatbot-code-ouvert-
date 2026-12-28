"""Procedural PBR-inspired material artwork; local NumPy/Pillow only.

These are algorithmic textures (multi-scale noise, fibre strokes, anisotropic
grain and specular shading), not trained image models and not photorealistic
scene generators. No checkpoints, downloads or network calls are used.
"""
from __future__ import annotations

import io
import math
from PIL import Image, ImageDraw
import numpy as np

MATERIALS = ("wood", "metal", "paper", "plastic", "marble")

def _noise(rng: np.random.Generator, height: int, width: int,
           frequency: float, octaves: int = 4, persistence: float = 0.52,
           anisotropy: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """Seeded, multi-scale value noise sampled on a raster."""
    total = np.zeros((height, width), dtype=np.float32)
    norm = 0.0
    amplitude = 1.0
    for level in range(max(1, octaves)):
        fx = max(2, int(frequency * (2 ** level) * anisotropy[0]))
        fy = max(2, int(frequency * (2 ** level) * anisotropy[1]))
        grid = (rng.random((fy, fx)) * 255).astype(np.uint8)
        field = np.asarray(Image.fromarray(grid).resize(
            (width, height), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        total += field * amplitude
        norm += amplitude
        amplitude *= persistence
    return total / max(norm, 1e-8)

def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x*x*(3.0-2.0*x)

def _rgb(a):
    return np.clip(a, 0, 255).astype(np.uint8)

def _wood(height, width, rng, prompt):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = xx / max(1, width-1), yy / max(1, height-1)
    warp = _noise(rng, height, width, 3, 4, anisotropy=(1.0, 0.32))
    grain = _noise(rng, height, width, 7, 5, anisotropy=(1.0, 0.18))
    fine = _noise(rng, height, width, 25, 3, anisotropy=(1.0, 0.08))
    knots = np.zeros((height, width), dtype=np.float32)
    for _ in range(max(1, width//180)):
        cx, cy = rng.uniform(.08,.92), rng.uniform(.08,.92)
        rx, ry = rng.uniform(.015,.04), rng.uniform(.025,.07)
        d = np.sqrt(((x-cx)/rx)**2 + ((y-cy)/ry)**2)
        knots += np.exp(-d*1.4) * np.sin(d*8.5)
    bands = np.sin((y*38 + (warp-.5)*5.5 + (grain-.5)*1.7 + knots*.6)*2*np.pi)
    bands = .5 + .5*bands
    rings = np.sin((x*3.0 + (warp-.5)*.3)*2*np.pi)
    pattern = np.clip(.53 + .20*bands + .09*(grain-.5) + .06*fine + .04*rings,0,1)
    p = prompt.casefold()
    if "walnut" in p or "noyer" in p:
        dark, light = np.array([66,39,27]), np.array([171,111,70])
    elif "oak" in p or "chêne" in p or "chene" in p:
        dark, light = np.array([100,62,34]), np.array([210,157,91])
    elif "mahogany" in p or "acajou" in p or "cherry" in p:
        dark, light = np.array([94,39,34]), np.array([191,103,75])
    else:
        dark, light = np.array([112,70,39]), np.array([213,166,105])
    base = dark[None,None,:]*(1-pattern[...,None]) + light[None,None,:]*pattern[...,None]
    return _rgb(base)

def _metal(height, width, rng, prompt):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = xx/max(1,width-1), yy/max(1,height-1)
    p = prompt.casefold()
    if "gold" in p or "or " in p or "doré" in p:
        base = np.array([172,142,83],dtype=np.float32)
    elif "copper" in p or "cuivre" in p:
        base = np.array([166,94,62],dtype=np.float32)
    else:
        base = np.array([145,158,170],dtype=np.float32)
    angle = math.radians(0 if "vertical" not in p else 90)
    u = x*math.cos(angle) + y*math.sin(angle)
    v = -x*math.sin(angle) + y*math.cos(angle)
    streak = _noise(rng,height,width,32,5,anisotropy=(1.0,.045))
    micro = _noise(rng,height,width,90,3,anisotropy=(1.0,.018))
    brushing = (streak-.5)*24 + (micro-.5)*9
    highlight = np.exp(-((u-rng.uniform(.28,.72))/.11)**2)*38
    radial = np.exp(-((u-.5)**2/.13 + (v-.5)**2/.13))*16
    luminance = 112 + brushing + highlight + radial
    variation = luminance[...,None]/155.0
    rgb = base[None,None,:]*variation
    # Sparse directional hairline scratches.
    canvas = Image.fromarray(_rgb(rgb),"RGB")
    draw = ImageDraw.Draw(canvas)
    for _ in range(max(8,width//18)):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        length = int(rng.integers(max(8,width//20),max(9,width//4)))
        shade = int(rng.choice([75,195,218]))
        draw.line((x0,y0,min(width-1,x0+length),y0+int(rng.integers(-1,2))),
                  fill=(shade,shade,shade),width=1)
    return np.asarray(canvas,dtype=np.uint8)

def _paper(height, width, rng, prompt):
    p=prompt.casefold()
    if "kraft" in p or "brun" in p:
        base=np.array([174,137,91],dtype=np.float32)
    elif "recycl" in p:
        base=np.array([202,194,171],dtype=np.float32)
    else:
        base=np.array([238,235,220],dtype=np.float32)
    cloud=_noise(rng,height,width,3,5)
    fine=_noise(rng,height,width,38,3)
    field=base[None,None,:]*(.94 + .13*cloud[...,None]) + (fine[...,None]-.5)*10
    image=Image.fromarray(_rgb(field),"RGB")
    overlay=Image.new("RGBA",(width,height),(0,0,0,0))
    draw=ImageDraw.Draw(overlay)
    fiber=(100,86,67,35) if base[0]>190 else (85,61,39,48)
    for _ in range(max(80,(width*height)//1900)):
        x0,y0=int(rng.integers(0,width)),int(rng.integers(0,height))
        dx=int(rng.integers(2,max(3,width//65)))
        dy=int(rng.integers(-2,3))
        draw.line((x0,y0,min(width-1,x0+dx),max(0,min(height-1,y0+dy))),
                  fill=fiber,width=1)
    if "crumpled" in p or "froissé" in p or "froisse" in p:
        draw.line((width*.12,height*.2,width*.48,height*.55,width*.82,height*.15),
                  fill=(90,80,65,70),width=max(1,width//240))
    return np.asarray(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"),dtype=np.uint8)

def _plastic(height, width, rng, prompt):
    p=prompt.casefold()
    colors={"black":(34,39,45),"noir":(34,39,45),"red":(174,54,55),
            "rouge":(174,54,55),"blue":(55,101,165),"bleu":(55,101,165),
            "white":(218,222,224),"blanc":(218,222,224)}
    base=np.array(next((v for k,v in colors.items() if k in p),(105,131,153)),dtype=np.float32)
    orange=_noise(rng,height,width,48,4)
    coarse=_noise(rng,height,width,4,3)
    x=np.linspace(0,1,width,dtype=np.float32)[None,:]
    band=np.exp(-((x-rng.uniform(.25,.75))/.13)**2)
    lum=0.91 + .10*coarse + .06*(orange-.5) + .20*band
    return _rgb(base[None,None,:]*lum[...,None])

def _marble(height,width,rng,prompt):
    yy,xx=np.mgrid[0:height,0:width].astype(np.float32)
    x,y=xx/max(1,width-1),yy/max(1,height-1)
    warp=_noise(rng,height,width,3,5)
    turbulence=_noise(rng,height,width,11,4)
    veins=np.abs(np.sin((x*9+y*4+(warp-.5)*2.8+(turbulence-.5)*.9)*np.pi))
    veins=np.power(np.clip(1-veins,0,1),12)
    cloud=_noise(rng,height,width,2,5)
    p=prompt.casefold()
    if "black" in p or "noir" in p:
        dark,light=np.array([30,34,42]),np.array([178,183,190])
    else:
        dark,light=np.array([185,187,185]),np.array([248,246,238])
    amount=np.clip(.22+.40*cloud+.46*veins,0,1)
    rgb=dark[None,None,:]*(1-amount[...,None])+light[None,None,:]*amount[...,None]
    vein_color=np.array([87,91,99],dtype=np.float32) if light[0]>200 else np.array([220,220,220],dtype=np.float32)
    rgb=rgb*(1-veins[...,None]*.55)+vein_color[None,None,:]*(veins[...,None]*.55)
    return _rgb(rgb)

def generate_material(prompt: str, width: int = 512, height: int = 512,
                      seed: int = 0) -> tuple[bytes, dict]:
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("La description du matériau est vide.")
    if any(isinstance(v,bool) or not isinstance(v,int) or not 64<=v<=1024
           for v in (width,height)):
        raise ValueError("Le moteur material accepte des dimensions entre 64 et 1 024 pixels.")
    p=prompt.casefold()
    if any(w in p for w in ("metal","métal","metallic","acier","steel","aluminium","gold","or " ,"cuivre","copper")):
        material="metal"
    elif any(w in p for w in ("paper","papier","kraft","newsprint")):
        material="paper"
    elif any(w in p for w in ("plastic","plastique","polymere","polymer")):
        material="plastic"
    elif any(w in p for w in ("marble","marbre","stone","pierre","granite","granit")):
        material="marble"
    else:
        material="wood"
    rng=np.random.default_rng(int(seed))
    if material=="metal": rgb=_metal(height,width,rng,p)
    elif material=="paper": rgb=_paper(height,width,rng,p)
    elif material=="plastic": rgb=_plastic(height,width,rng,p)
    elif material=="marble": rgb=_marble(height,width,rng,p)
    else: rgb=_wood(height,width,rng,p)
    image=Image.fromarray(rgb,"RGB")
    output=io.BytesIO()
    image.save(output,format="PNG",optimize=True)
    return output.getvalue(),{
        "engine":"procedural-material-textures",
        "material":material,
        "weights_required":False,
        "external_model_required":False,
        "seed":int(seed),
        "width":width,
        "height":height,
        "quality_notice":"Texture matérielle générée par bruit multi-échelle, structures anisotropes et composition de pixels ; pas un modèle neuronal préentraîné."
    }

__all__=["MATERIALS","generate_material"]
