"""No-weight abstract renderer adapted from Nova's MIT StubBackend."""
from __future__ import annotations
import hashlib
import numpy as np
from PIL import Image
from .config import GenerationConfig
from .prompt_weights import flatten_tokens,parse_prompt
_PALETTE={"bg_top":(11,14,20),"bg_bottom":(15,20,32),"violet":(139,92,246),"violet_deep":(124,58,237),"cyan":(34,211,238),"cyan_deep":(6,182,212)}
_BLOOM_COLORS=("violet","violet_deep","cyan","cyan_deep")
def _prompt_seed(config:GenerationConfig)->int:
    key="\x1f".join((config.prompt,f"{config.width}x{config.height}",str(config.seed)))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8],"big")
def _value_noise(rng,height:int,width:int,octaves:int=4):
    total=np.zeros((height,width),dtype=np.float64)
    amplitude,total_amplitude,frequency=1.0,0.0,6
    for _ in range(octaves):
        grid_size=max(2,frequency)
        grid=(rng.random((grid_size,grid_size))*255).astype(np.uint8)
        layer=np.asarray(Image.fromarray(grid).resize((width,height),Image.Resampling.BICUBIC),dtype=np.float64)/255.0
        total+=layer*amplitude
        total_amplitude+=amplitude
        amplitude*=0.55
        frequency*=2
    return total/max(total_amplitude,1e-9)
class OfflineArtBackend:
    name="nova-procedural-bloom"
    def generate(self,config:GenerationConfig)->tuple[Image.Image,dict]:
        config.validate()
        tokens=flatten_tokens(parse_prompt(config.prompt))
        rng=np.random.default_rng(_prompt_seed(config))
        width,height=config.width,config.height
        yy,xx=np.mgrid[0:height,0:width].astype(np.float64)
        u,v=xx/max(width-1,1),yy/max(height-1,1)
        top=np.array(_PALETTE["bg_top"],dtype=np.float64)
        bottom=np.array(_PALETTE["bg_bottom"],dtype=np.float64)
        canvas=top[None,None,:]*(1.0-v[...,None])+bottom[None,None,:]*v[...,None]
        canvas+=(u+v)[...,None]*6.0
        noise=_value_noise(rng,height,width)
        canvas+=(noise[...,None]-0.5)*26.0
        for _ in range(int(rng.integers(4,8))):
            cx,cy=rng.uniform(0.12,0.88,size=2)
            radius,intensity=rng.uniform(0.12,0.34),rng.uniform(0.45,1.0)
            key=_BLOOM_COLORS[int(rng.integers(0,len(_BLOOM_COLORS)))]
            color=np.array(_PALETTE[key],dtype=np.float64)
            falloff=np.exp(-(((u-cx)**2+(v-cy)**2)/(radius**2)))
            canvas+=color[None,None,:]*(falloff*intensity)[...,None]
        focal=rng.uniform(0.25,0.75,size=2)
        golden=np.pi*(3.0-np.sqrt(5.0))
        for index in range(120):
            radius=0.02+0.011*np.sqrt(index)
            angle=index*golden+rng.uniform(0,0.5)
            px=np.clip(focal[0]+radius*np.cos(angle),0.0,0.999)
            py=np.clip(focal[1]+radius*np.sin(angle),0.0,0.999)
            gx,gy=int(px*(width-1)),int(py*(height-1))
            mix=min(1.0,radius/0.35)
            color=np.array(_PALETTE["cyan"])*(1-mix)+np.array(_PALETTE["violet"])*mix
            brightness=max(0.0,1.0-radius/0.4)
            size=1 if index%3 else 2
            canvas[max(0,gy-size):min(height,gy+size+1),max(0,gx-size):min(width,gx+size+1)]+=color[None,None,:]*(0.55*brightness)
        vignette=1.0-0.35*((u-0.5)**2+(v-0.5)**2)*2.2
        canvas*=np.clip(vignette,0.55,1.0)[...,None]
        image=Image.fromarray(np.clip(canvas,0,255).astype(np.uint8),mode="RGB")
        return image,{"engine":self.name,"weights_required":False,"external_model_required":False,
            "seed":config.seed,"width":width,"height":height,
            "weighted_tokens":[list(token) for token in tokens],
            "quality_notice":"Art procédural abstrait ; aucune diffusion entraînée ni compréhension sémantique libre."}
