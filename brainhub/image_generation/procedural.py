from __future__ import annotations

"""Moteur de dessin procédural autonome : aucun réseau, modèle ou poids."""

import hashlib
import math
import random
import re
import struct
import unicodedata
import zlib

MIN_SIDE = 128
MAX_SIDE = 768
BLOCKED = ("porn", "porno", "pornographique", "nudite", "naked", "sexual", "sexuel", "explicit")


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def is_generation_request(message: str) -> bool:
    text = normalize(message)
    if re.search(r"\b(comment|explique|definition|what is|how to)\b", text):
        return False
    action = re.search(
        r"\b(genere|generer|dessine|dessiner|cree|creer|fabrique|produis|draw|generate|create)\b",
        text,
    )
    targets = (
        "image", "illustration", "dessin", "picture", "chat", "cat", "chien", "dog",
        "maison", "house", "voiture", "car", "robot", "fleur", "flower", "paysage",
        "landscape", "montagne", "mountain", "ville", "city", "arbre", "tree",
        "planete", "planet", "avion", "plane",
    )
    return bool(action and any(target in text for target in targets))


class Canvas:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.pixels = bytearray(width * height * 3)

    def put(self, x: int, y: int, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 3
            self.pixels[i:i+3] = bytes(color)

    def rect(self, x1, y1, x2, y2, color):
        x1, x2 = max(0, int(x1)), min(self.width, int(x2))
        y1, y2 = max(0, int(y1)), min(self.height, int(y2))
        if x2 <= x1 or y2 <= y1:
            return
        row = bytes(color) * (x2 - x1)
        for y in range(y1, y2):
            start = (y * self.width + x1) * 3
            self.pixels[start:start+len(row)] = row

    def gradient(self, a, b):
        for y in range(self.height):
            t = y / max(1, self.height - 1)
            color = tuple(round(x + (z-x)*t) for x, z in zip(a, b))
            start = y * self.width * 3
            self.pixels[start:start+self.width*3] = bytes(color) * self.width

    def circle(self, cx, cy, radius, color, filled=True, thickness=3):
        radius = max(1, int(radius))
        inner = max(0, radius - max(1, thickness)) ** 2
        outer = radius * radius
        for y in range(max(0, cy-radius), min(self.height, cy+radius+1)):
            dy = (y-cy) ** 2
            for x in range(max(0, cx-radius), min(self.width, cx+radius+1)):
                d = (x-cx) ** 2 + dy
                if d <= outer and (filled or d >= inner):
                    self.put(x, y, color)

    def ellipse(self, cx, cy, rx, ry, color):
        rx, ry = max(1, rx), max(1, ry)
        for y in range(max(0, cy-ry), min(self.height, cy+ry+1)):
            factor = 1 - ((y-cy)/ry) ** 2
            if factor > 0:
                span = int(rx * math.sqrt(factor))
                self.rect(cx-span, y, cx+span+1, y+1, color)

    def line(self, x1, y1, x2, y2, color, thickness=3):
        dx, dy = abs(x2-x1), abs(y2-y1)
        sx, sy = (1 if x1 < x2 else -1), (1 if y1 < y2 else -1)
        error = dx-dy
        while True:
            self.circle(x1, y1, max(1, thickness//2), color)
            if x1 == x2 and y1 == y2:
                break
            twice = 2*error
            if twice > -dy:
                error -= dy
                x1 += sx
            if twice < dx:
                error += dx
                y1 += sy

    def polygon(self, points, color):
        lo = max(0, min(y for _, y in points))
        hi = min(self.height-1, max(y for _, y in points))
        for y in range(lo, hi+1):
            scan, cuts = y + .5, []
            for index, (x1, y1) in enumerate(points):
                x2, y2 = points[(index+1) % len(points)]
                if (y1 <= scan < y2) or (y2 <= scan < y1):
                    cuts.append(x1 + (scan-y1)*(x2-x1)/(y2-y1))
            cuts.sort()
            for index in range(0, len(cuts)-1, 2):
                self.rect(math.ceil(cuts[index]), y, math.ceil(cuts[index+1]), y+1, color)

    def to_png(self):
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.pixels[y*stride:(y+1)*stride])

        def chunk(kind, content):
            body = kind + content
            return struct.pack(">I", len(content)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


PALETTES = {
    "day": ((75, 145, 210), (205, 231, 245), (255, 216, 128), (95, 155, 102), (48, 105, 78)),
    "sunset": ((35, 39, 82), (243, 142, 95), (255, 205, 122), (91, 84, 121), (45, 50, 78)),
    "night": ((8, 16, 39), (41, 57, 94), (245, 230, 177), (48, 75, 104), (17, 30, 51)),
    "forest": ((132, 193, 205), (218, 235, 210), (255, 220, 144), (74, 135, 89), (38, 83, 63)),
    "neon": ((19, 17, 49), (73, 36, 103), (255, 91, 175), (53, 194, 187), (25, 27, 58)),
}


def _palette(text):
    if any(w in text for w in ("nuit", "night", "etoile", "star", "lune", "moon")):
        return PALETTES["night"]
    if any(w in text for w in ("coucher", "sunset", "crepuscule", "sunrise")):
        return PALETTES["sunset"]
    if any(w in text for w in ("foret", "forest", "nature", "jungle")):
        return PALETTES["forest"]
    if any(w in text for w in ("neon", "cyber", "futur", "violet")):
        return PALETTES["neon"]
    return PALETTES["day"]


def _cloud(c, x, y, scale, color):
    c.ellipse(x, y, 25*scale, 12*scale, color)
    c.circle(x-17*scale, y-5*scale, 12*scale, color)
    c.circle(x+2*scale, y-12*scale, 16*scale, color)
    c.circle(x+21*scale, y-5*scale, 12*scale, color)


def _background(c, text, rng, palette):
    top, bottom, sun, hill, ground = palette
    w, h = c.width, c.height
    c.gradient(top, bottom)
    if palette == PALETTES["night"]:
        for _ in range(max(24, w//8)):
            c.circle(rng.randrange(w), rng.randrange(int(h*.62)), rng.choice((1, 1, 2)), (245, 244, 220))
    else:
        c.circle(int(w*.76), int(h*.25), int(min(w,h)*.085), sun)
    if palette != PALETTES["night"]:
        for x, y in ((.18,.22),(.47,.16),(.88,.35)):
            _cloud(c, int(w*x), int(h*y), max(1,w//512), (232,242,246))
    horizon = int(h*.68)
    c.polygon([(0,int(h*.74)),(int(w*.18),int(h*.43)),(int(w*.35),horizon),
               (int(w*.55),int(h*.48)),(int(w*.78),horizon),(int(w*.91),int(h*.52)),
               (w,int(h*.68)),(w,h),(0,h)], hill)
    c.polygon([(0,int(h*.76)),(int(w*.24),int(h*.63)),(int(w*.49),int(h*.75)),
               (int(w*.73),int(h*.62)),(w,int(h*.73)),(w,h),(0,h)], ground)


def _tree(c, x, base, scale):
    c.rect(x-4*scale, base-35*scale, x+4*scale, base, (104,73,55))
    green = (42,108,77)
    c.circle(x,base-42*scale,21*scale,green)
    c.circle(x-13*scale,base-32*scale,14*scale,green)
    c.circle(x+14*scale,base-31*scale,14*scale,green)


def _house(c):
    w,h=c.width,c.height
    x1,x2=int(w*.32),int(w*.70)
    y1,y2=int(h*.48),int(h*.83)
    c.rect(x1,y1,x2,y2,(239,205,158))
    c.polygon([(x1-int(w*.05),y1+5),(w//2,int(h*.27)),(x2+int(w*.05),y1+5)],(145,71,67))
    c.rect(int(w*.46),int(h*.64),int(w*.55),y2,(104,72,59))
    for cx in (int(w*.39),int(w*.61)):
        c.rect(cx-int(w*.035),int(h*.55),cx+int(w*.035),int(h*.64),(103,170,202))
        c.line(cx,int(h*.55),cx,int(h*.64),(248,239,208),max(2,w//180))
        c.line(cx-int(w*.035),int(h*.595),cx+int(w*.035),int(h*.595),(248,239,208),max(2,w//180))


def _car(c):
    w,h=c.width,c.height
    c.rect(0,int(h*.72),w,h,(49,57,73))
    for x in range(int(w*.06),w,int(w*.24)):
        c.rect(x,int(h*.86),x+int(w*.12),int(h*.875),(240,220,161))
    c.polygon([(int(w*.18),int(h*.68)),(int(w*.28),int(h*.55)),(int(w*.66),int(h*.55)),
               (int(w*.80),int(h*.68)),(int(w*.86),int(h*.73)),(int(w*.83),int(h*.80)),
               (int(w*.16),int(h*.80)),(int(w*.13),int(h*.75))],(196,74,67))
    c.polygon([(int(w*.33),int(h*.57)),(int(w*.42),int(h*.49)),(int(w*.62),int(h*.49)),
               (int(w*.71),int(h*.58))],(143,203,218))
    for x in (int(w*.29),int(w*.70)):
        c.circle(x,int(h*.78),int(w*.075),(28,32,42))
        c.circle(x,int(h*.78),int(w*.035),(190,196,195))


def _robot(c):
    w,h=c.width,c.height
    metal,dark,glow=(176,193,202),(53,74,92),(105,224,218)
    cx=w//2
    c.line(cx,int(h*.2),cx,int(h*.28),dark,max(5,w//80))
    c.circle(cx,int(h*.17),max(5,w//55),(245,177,91))
    c.rect(int(w*.34),int(h*.43),int(w*.66),int(h*.72),metal)
    c.rect(int(w*.30),int(h*.23),int(w*.70),int(h*.47),dark)
    c.rect(int(w*.33),int(h*.26),int(w*.67),int(h*.44),metal)
    for x in (int(w*.43),int(w*.57)):
        c.circle(x,int(h*.35),max(7,w//38),glow)
    c.line(int(w*.35),int(h*.53),int(w*.22),int(h*.67),dark,max(8,w//45))
    c.line(int(w*.65),int(h*.53),int(w*.78),int(h*.67),dark,max(8,w//45))
    c.line(int(w*.43),int(h*.72),int(w*.39),int(h*.86),dark,max(9,w//42))
    c.line(int(w*.57),int(h*.72),int(w*.61),int(h*.86),dark,max(9,w//42))


def _cat(c):
    w,h=c.width,c.height
    cx,cy,r=w//2,int(h*.55),int(w*.22)
    fur,dark=(218,157,105),(58,53,66)
    c.polygon([(cx-r,cy-r//3),(cx-r+int(r*.12),cy-r-int(r*.8)),(cx-int(r*.12),cy-r//2)],fur)
    c.polygon([(cx+r,cy-r//3),(cx+r-int(r*.12),cy-r-int(r*.8)),(cx+int(r*.12),cy-r//2)],fur)
    c.circle(cx,cy,r,fur)
    for ex in (cx-int(r*.36),cx+int(r*.36)):
        c.ellipse(ex,cy-int(r*.08),max(4,int(r*.13)),max(7,int(r*.21)),dark)
    c.polygon([(cx-int(r*.09),cy+int(r*.23)),(cx+int(r*.09),cy+int(r*.23)),(cx,cy+int(r*.34))],(183,92,108))
    c.line(cx,cy+int(r*.34),cx,cy+int(r*.46),dark,max(2,w//180))
    for side in (-1,1):
        for offset in (-1,0,1):
            y=cy+int(r*(.25+offset*.12))
            c.line(cx+side*int(r*.10),y,cx+side*int(r*.78),y+offset*int(r*.08),dark,max(1,w//240))


def _flower(c):
    w,h=c.width,c.height
    cx,cy=w//2,int(h*.39)
    green,petal=(48,131,84),(229,112,151)
    c.line(cx,cy+int(h*.08),cx,int(h*.84),green,max(5,w//70))
    c.ellipse(cx-int(w*.10),int(h*.68),int(w*.10),int(h*.035),green)
    c.ellipse(cx+int(w*.10),int(h*.57),int(w*.10),int(h*.035),green)
    radius=int(w*.085)
    for angle in range(0,360,45):
        px=cx+int(math.cos(math.radians(angle))*radius)
        py=cy+int(math.sin(math.radians(angle))*radius)
        c.circle(px,py,int(w*.07),petal)
    c.circle(cx,cy,int(w*.07),(247,202,91))


def _city(c,rng):
    w,h=c.width,c.height
    base=int(h*.82)
    for index in range(9):
        bw=int(w*.075)
        x=int(w*.02)+index*int(w*.108)
        height=rng.randint(int(h*.18),int(h*.43))
        color=rng.choice(((63,83,111),(79,99,124),(52,72,100),(90,103,126)))
        c.rect(x,base-height,x+bw,base,color)
        for wy in range(base-height+int(h*.035),base-int(h*.025),int(h*.065)):
            for wx in range(x+int(w*.018),x+bw-int(w*.008),int(w*.026)):
                c.rect(wx,wy,wx+max(2,int(w*.012)),wy+max(3,int(h*.026)),(255,214,142))


def _abstract(c,rng,palette):
    w,h=c.width,c.height
    accents=(palette[2],(236,119,144),(103,220,205),(248,239,204))
    for _ in range(14):
        x,y=rng.randrange(w),rng.randrange(h)
        radius=rng.randint(max(8,w//40),max(14,w//8))
        color=rng.choice(accents)
        if rng.random()<.55:
            c.circle(x,y,radius,color,False,max(2,w//80))
        else:
            c.polygon([(x,y-radius),(x+radius,y),(x,y+radius),(x-radius,y)],color)


def render_image(prompt: str, width: int = 512, height: int = 512,
                 seed: int | None = None) -> tuple[bytes, dict]:
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("La description de l'image est obligatoire")
    if len(prompt)>2000:
        raise ValueError("La description ne doit pas dépasser 2 000 caractères")
    text=normalize(prompt)
    if any(term in text for term in BLOCKED):
        raise ValueError("Cette description ne peut pas être dessinée par le générateur.")
    if isinstance(width,bool) or isinstance(height,bool):
        raise ValueError("Dimensions invalides")
    if not MIN_SIDE<=int(width)<=MAX_SIDE or not MIN_SIDE<=int(height)<=MAX_SIDE:
        raise ValueError(f"Chaque dimension doit être comprise entre {MIN_SIDE} et {MAX_SIDE} pixels")
    width,height=int(width),int(height)
    digest=hashlib.sha256(prompt.encode("utf-8")).digest()
    actual_seed=int.from_bytes(digest[:8],"big") if seed is None else int(seed)
    rng=random.Random(actual_seed)
    palette=_palette(text)
    canvas=Canvas(width,height)
    _background(canvas,text,rng,palette)

    if any(w in text for w in ("voiture","automobile","car","vehicule")):
        scene="car"; _car(canvas)
    elif any(w in text for w in ("maison","house","cabane","cottage")):
        scene="house"; _house(canvas)
        _tree(canvas,int(width*.19),int(height*.82),max(1,width//180))
        _tree(canvas,int(width*.82),int(height*.82),max(1,width//180))
    elif any(w in text for w in ("robot","android","machine")):
        scene="robot"; _robot(canvas)
    elif any(w in text for w in ("chat","cat","felin")):
        scene="cat"; _cat(canvas)
    elif any(w in text for w in ("fleur","flower","rose","tulipe")):
        scene="flower"; _flower(canvas)
    elif any(w in text for w in ("ville","city","immeuble","buildings")):
        scene="city"; _city(canvas,rng)
    elif any(w in text for w in ("abstrait","abstract","geometrique","geometric")):
        scene="abstract"; _abstract(canvas,rng,palette)
    else:
        scene="landscape"
        _tree(canvas,int(width*.17),int(height*.82),max(1,width//190))
        _tree(canvas,int(width*.84),int(height*.82),max(1,width//190))

    png=canvas.to_png()
    return png,{
        "engine":"procedural-python",
        "weights_required":False,
        "external_dependencies":[],
        "scene":scene,
        "width":width,
        "height":height,
        "seed":actual_seed,
        "quality_notice":"Illustration géométrique déterministe ; ce moteur n'est pas un modèle appris et ne produit pas de photoréalisme.",
    }
