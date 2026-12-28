from __future__ import annotations

import ast
import math
import operator
import re

BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "abs": abs, "round": round,
}
MAX_POWER = 100


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
            raise ValueError("Exposant trop grand")
        value = BINOPS[type(node.op)](left, right)
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("Résultat hors limites")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = FUNCTIONS.get(node.func.id)
        if function is None or node.keywords or len(node.args) > 2:
            raise ValueError("Fonction non autorisée")
        return float(function(*[_eval_node(arg) for arg in node.args]))
    raise ValueError("Expression non autorisée")


def safe_calculate(expression: str) -> float:
    return _eval_node(ast.parse(expression, mode="eval"))


def try_calculate(message: str) -> str | None:
    cleaned = message.strip().replace(",", ".")
    cleaned = re.sub(
        r"^(calcule|calculer|combien font|combien fait|resultat de)\s*", "",
        cleaned, flags=re.IGNORECASE
    )
    if not re.fullmatch(r"[0-9.() +\-*/%]+", cleaned):
        return None
    try:
        return f"Résultat : {safe_calculate(cleaned):g}"
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None


UNITS = {
    "m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", 0.01),
    "mm": ("length", 0.001), "mi": ("length", 1609.344),
    "g": ("mass", 1.0), "kg": ("mass", 1000.0), "mg": ("mass", 0.001),
    "lb": ("mass", 453.59237),
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0),
    "ml": ("volume", 0.001), "l": ("volume", 1.0),
}


def convert_units(value: float, source: str, target: str) -> float:
    source, target = source.casefold(), target.casefold()
    if source not in UNITS or target not in UNITS:
        raise ValueError("Unité non prise en charge")
    source_type, source_factor = UNITS[source]
    target_type, target_factor = UNITS[target]
    if source_type != target_type:
        raise ValueError("Les unités ne sont pas de la même catégorie")
    return value * source_factor / target_factor


def text_statistics(value: str) -> dict[str, int]:
    words = re.findall(r"\b[\wÀ-ÿ'-]+\b", value)
    return {
        "characters": len(value),
        "words": len(words),
        "sentences": len([part for part in re.split(r"[.!?]+", value) if part.strip()]),
        "lines": len(value.splitlines()),
    }
