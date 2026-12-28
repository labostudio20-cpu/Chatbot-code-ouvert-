from __future__ import annotations
from dataclasses import dataclass
@dataclass(frozen=True)
class GenerationConfig:
    prompt: str
    width: int = 512
    height: int = 512
    seed: int = 0
    def validate(self) -> "GenerationConfig":
        if not isinstance(self.prompt,str) or not self.prompt.strip() or len(self.prompt)>2000:
            raise ValueError("La consigne doit contenir entre 1 et 2 000 caractères.")
        for label,value in (("largeur",self.width),("hauteur",self.height)):
            if isinstance(value,bool) or not isinstance(value,int) or not 64<=value<=1024:
                raise ValueError(f"La {label} doit être un entier entre 64 et 1 024 pixels.")
        if isinstance(self.seed,bool) or not isinstance(self.seed,int) or self.seed<0:
            raise ValueError("La graine doit être un entier positif ou nul.")
        return self
