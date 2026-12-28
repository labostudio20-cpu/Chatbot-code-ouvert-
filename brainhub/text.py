from __future__ import annotations

import re
import unicodedata
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9_+#.-]{2,}", re.IGNORECASE)
STOP_WORDS = {
    "alors", "avec", "dans", "depuis", "elle", "elles", "encore", "est", "faire",
    "fait", "faut", "ici", "mais", "mes", "mon", "nous", "notre", "pour", "quoi",
    "sans", "sera", "sont", "sous", "sur", "tes", "tout", "tous", "tres", "une",
    "vous", "votre", "etre", "avoir", "comment", "pourquoi", "explique", "expliquer",
    "donne", "donner", "peux", "peut", "the", "and", "with", "from", "that", "this",
    "what", "how", "why", "are", "you", "your",
}


def normalize(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def tokens(value: str, *, remove_stop_words: bool = True) -> list[str]:
    words = TOKEN_RE.findall(normalize(value))
    if remove_stop_words:
        words = [word for word in words if word not in STOP_WORDS]
    return words


def keywords(value: str, limit: int = 8) -> list[str]:
    counts = Counter(tokens(value))
    return [word for word, _ in counts.most_common(limit)]


def short_excerpt(value: str, limit: int = 420) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rsplit(" ", 1)[0] + "…"
