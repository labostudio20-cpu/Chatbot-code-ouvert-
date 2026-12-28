"""Stochastic tree illustration engine inspired by the MIT Tree-generator project.

This implementation is a bounded, deterministic adaptation: it uses a local
random generator, validates dimensions, and never writes outside the caller's
output path. It is a procedural renderer, not a neural model.
"""
from __future__ import annotations

import io
import math
import random
import re
from PIL import Image, ImageDraw

SPECIES = {
    "oak": {"trunk": (103, 65, 39), "leaf": (45, 119, 57), "accent": (93, 150, 64)},
    "birch": {"trunk": (226, 218, 195), "leaf": (126, 177, 76), "accent": (174, 198, 87)},
    "cherry": {"trunk": (105, 70, 54), "leaf": (235, 143, 174), "accent": (255, 205, 218)},
    "pine": {"trunk": (99, 67, 43), "leaf": (25, 94, 69), "accent": (53, 133, 91)},
    "autumn": {"trunk": (104, 67, 45), "leaf": (195, 94, 38), "accent": (231, 157, 54)},
    "willow": {"trunk": (103, 79, 55), "leaf": (125, 159, 73), "accent": (170, 190, 102)},
}

def _species(prompt: str) -> str:
    text = prompt.casefold()
    for name in ("birch", "bouleau", "cherry", "cerisier", "pine", "pin", "autumn", "automne", "willow", "saule"):
        if name in text:
            return {"bouleau": "birch", "cerisier": "cherry", "pin": "pine",
                    "automne": "autumn", "saule": "willow"}.get(name, name)
    return "oak"

def _season(prompt: str):
    p = prompt.casefold()
    if any(w in p for w in ("winter", "hiver", "neige")):
        return "winter"
    if any(w in p for w in ("spring", "printemps", "fleur", "blossom")):
        return "spring"
    if any(w in p for w in ("autumn", "automne", "fall")):
        return "autumn"
    return "summer"

def _gradient(size, top, bottom):
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(top, bottom))
        draw.line((0, y, width, y), fill=color)
    return image

def _leaf_cluster(draw, x, y, radius, base, accent, rng, blossoms=False):
    for _ in range(rng.randint(5, 10)):
        dx = rng.uniform(-radius, radius)
        dy = rng.uniform(-radius * 0.7, radius * 0.7)
        r = rng.uniform(radius * 0.22, radius * 0.52)
        color = accent if rng.random() < 0.24 else base
        box = (x + dx - r, y + dy - r * 0.7, x + dx + r, y + dy + r * 0.7)
        draw.ellipse(box, fill=color)
    if blossoms:
        for _ in range(max(2, int(radius * 0.16))):
            dx, dy = rng.uniform(-radius, radius), rng.uniform(-radius, radius)
            draw.ellipse((x + dx - 1, y + dy - 1, x + dx + 2, y + dy + 2),
                         fill=(255, 238, 242))

def render_tree(prompt: str, width: int = 512, height: int = 512,
                seed: int = 0) -> tuple[bytes, dict]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("La description de l'arbre est vide.")
    if any(isinstance(v, bool) or not isinstance(v, int) or not 128 <= v <= 1024
           for v in (width, height)):
        raise ValueError("Le moteur tree accepte des dimensions entières entre 128 et 1 024 pixels.")
    rng = random.Random(int(seed))
    species = _species(prompt)
    season = _season(prompt)
    palette = SPECIES[species]
    if season == "winter":
        foliage, accent, foliage_factor = (205, 222, 232), (239, 246, 250), 0.08
    elif season == "spring" and species != "cherry":
        foliage, accent, foliage_factor = (126, 181, 82), (197, 219, 118), 0.96
    else:
        foliage, accent = palette["leaf"], palette["accent"]
        foliage_factor = 0.68 if season == "autumn" else 1.0
        if season == "autumn" and species != "autumn":
            foliage, accent = SPECIES["autumn"]["leaf"], SPECIES["autumn"]["accent"]

    if any(w in prompt.casefold() for w in ("night", "nuit", "moon", "lune")):
        image = _gradient((width, height), (14, 25, 52), (45, 59, 78))
        ground = (35, 51, 46)
    else:
        image = _gradient((width, height), (104, 174, 215), (226, 237, 224))
        ground = (87, 127, 73)
    draw = ImageDraw.Draw(image)
    horizon = int(height * 0.82)
    draw.ellipse((-width * 0.25, horizon - height * 0.08,
                  width * 1.25, height * 1.12), fill=ground)
    if "night" not in prompt.casefold() and "nuit" not in prompt.casefold():
        sun_x, sun_y = int(width * 0.78), int(height * 0.20)
        sun_r = max(7, int(min(width, height) * 0.055))
        draw.ellipse((sun_x-sun_r, sun_y-sun_r, sun_x+sun_r, sun_y+sun_r),
                     fill=(255, 230, 169))

    cx = width * rng.uniform(0.46, 0.54)
    base_y = height * 0.83
    trunk_h = height * rng.uniform(0.36, 0.48)
    trunk_w = max(4, int(width * rng.uniform(0.018, 0.032)))
    trunk_top = base_y - trunk_h
    trunk_color = palette["trunk"]
    # Slightly tapered, curved trunk.
    bend = width * rng.uniform(-0.035, 0.035)
    draw.polygon([
        (cx-trunk_w, base_y), (cx+trunk_w, base_y),
        (cx+bend+trunk_w*0.45, trunk_top), (cx+bend-trunk_w*0.45, trunk_top)
    ], fill=trunk_color)
    for root in (-1, 1):
        draw.line((cx, base_y-2, cx+root*trunk_w*2.4, base_y+height*0.025),
                  fill=trunk_color, width=max(2, trunk_w//2))

    # Bounded stochastic branching (adapted from the upstream random-growth idea).
    start = (cx + bend, trunk_top + height * 0.18)
    stack = [(start[0], start[1], -math.pi/2 + rng.uniform(-0.08, 0.08),
              trunk_h * 0.46, trunk_w, 0)]
    segments = 0
    leaf_nodes = []
    max_segments = 1400
    max_depth = 8
    while stack and segments < max_segments:
        x0, y0, angle, length, thickness, depth = stack.pop()
        if depth > max_depth or length < 3:
            leaf_nodes.append((x0, y0, max(3, int(length * 1.4))))
            continue
        bend_angle = rng.uniform(-0.17, 0.17)
        angle += bend_angle
        x1 = x0 + math.cos(angle) * length
        y1 = y0 + math.sin(angle) * length
        draw.line((x0, y0, x1, y1), fill=trunk_color,
                  width=max(1, int(thickness)), joint="curve")
        segments += 1
        if depth >= 2 and rng.random() < 0.82:
            leaf_nodes.append((x1, y1, max(4, int(length * 0.9))))
        child_length = length * rng.uniform(0.62, 0.78)
        child_thickness = max(1, thickness * 0.69)
        if depth < max_depth:
            spread = rng.uniform(0.28, 0.62)
            stack.append((x1, y1, angle-spread, child_length*rng.uniform(.86,1.06),
                          child_thickness, depth+1))
            if depth < 5 or rng.random() < 0.72:
                stack.append((x1, y1, angle+spread, child_length*rng.uniform(.82,1.05),
                              child_thickness, depth+1))
            if depth < 3 and rng.random() < 0.35:
                stack.append((x1, y1, angle+rng.uniform(-.2,.2),
                              child_length*.82, child_thickness, depth+1))

    # Pine crowns are layered cones; broadleaf species use clustered foliage.
    if species == "pine":
        top_y = int(height * 0.16)
        for level in range(8):
            y = top_y + int(level * height * 0.065)
            half = int(width * (0.075 + level * 0.018))
            draw.polygon([(cx, y-height*.055), (cx-half, y+height*.06),
                          (cx+half, y+height*.06)], fill=foliage)
            draw.line((cx-half, y+height*.06, cx+half, y+height*.06),
                      fill=accent, width=max(1,width//220))
    else:
        canopy_scale = width * rng.uniform(0.055, 0.085)
        for x, y, radius in leaf_nodes:
            if rng.random() < foliage_factor:
                _leaf_cluster(draw, int(x), int(y), max(4, int(radius*.9)),
                              foliage, accent, rng, blossoms=(season=="spring" or species=="cherry"))
        # Soft canopy at crown for denser, readable silhouettes.
        for _ in range(30):
            x = int(cx + rng.uniform(-.22,.22)*width)
            y = int(trunk_top + rng.uniform(-.06,.18)*height)
            _leaf_cluster(draw, x, y, int(canopy_scale*rng.uniform(.55,1.1)),
                          foliage, accent, rng, blossoms=(species=="cherry" or season=="spring"))

    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue(), {
        "engine": "procedural-tree-growth",
        "weights_required": False,
        "external_model_required": False,
        "species": species,
        "season": season,
        "seed": int(seed),
        "width": width,
        "height": height,
        "branch_segments": segments,
        "quality_notice": "Arbre illustré par croissance procédurale et règles stochastiques ; aucun réseau neuronal ni poids."
    }
