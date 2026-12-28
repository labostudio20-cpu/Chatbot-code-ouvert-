"""Pont lexical trilingue, source-faithful et extensible.

Les graines proviennent de CERVEAU_IA_PYTHON/languages/{en,fr,lingala}/seed.json.
Elles sont un micro-lexique documenté, pas un traducteur général. Les langues
sans ressources sont déclarées non initialisées plutôt que simulées.
"""
from __future__ import annotations

import re
import unicodedata

LANGUAGES = {
    "fr": {"name": "français", "initialized": True},
    "en": {"name": "anglais", "initialized": True},
    "ln": {"name": "lingala", "initialized": True},
    "sw": {"name": "swahili", "initialized": False},
    "tsh": {"name": "tshiluba", "initialized": False},
    "es": {"name": "espagnol", "initialized": False},
    "de": {"name": "allemand", "initialized": False},
    "pt": {"name": "portugais", "initialized": False},
    "ar": {"name": "arabe", "initialized": False},
}
ALIASES = {
    "fr": ("fr", "français", "francais", "french"),
    "en": ("en", "anglais", "english"),
    "ln": ("ln", "lingala"),
    "sw": ("sw", "swahili", "kiswahili"),
    "tsh": ("tsh", "tshiluba", "ciluba"),
    "es": ("es", "espagnol", "spanish"),
    "de": ("de", "allemand", "german", "deutsch"),
    "pt": ("pt", "portugais", "portuguese"),
    "ar": ("ar", "arabe", "arabic"),
}

# The source meanings differ by language; the cross-language concept link is explicit.
LEXICAL_CONCEPTS = (
    {
        "concept": "greeting",
        "forms": {"en": ("Hello",), "fr": ("Bonjour",), "ln": ("Mbote",)},
        "source_meanings": {"en": "greeting", "fr": "salutation", "ln": "mbote_salutation"},
        "source_files": {
            "en": "languages/en/seed.json",
            "fr": "languages/fr/seed.json",
            "ln": "languages/lingala/seed.json",
        },
    },
    {
        "concept": "gratitude",
        "forms": {"en": ("Thank you",), "fr": ("Merci",), "ln": ("Matondi",)},
        "source_meanings": {"en": "gratitude", "fr": "gratitude", "ln": "gratitude"},
        "source_files": {
            "en": "languages/en/seed.json",
            "fr": "languages/fr/seed.json",
            "ln": "languages/lingala/seed.json",
        },
    },
    {
        "concept": "wellbeing_question",
        "forms": {"en": ("How are you?",), "fr": ("Comment vas-tu ?",), "ln": ()},
        "source_meanings": {"en": "wellbeing_question", "fr": "question_de_bien_etre"},
        "source_files": {
            "en": "languages/en/seed.json",
            "fr": "languages/fr/seed.json",
        },
    },
)

def _normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value).casefold().strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return " ".join(text.split()).rstrip(" ?!.")

def normalize_language(value: str) -> str | None:
    raw = (value or "").casefold().strip()
    for code, aliases in ALIASES.items():
        if raw in aliases:
            return code
    return None

def detect_language(text: str) -> dict:
    normalized = _normalize_text(text)
    exact = []
    for concept in LEXICAL_CONCEPTS:
        for code, forms in concept["forms"].items():
            if any(_normalize_text(form) == normalized for form in forms):
                exact.append(code)
    if len(set(exact)) == 1:
        code = exact[0]
        return {"language": code, "name": LANGUAGES[code]["name"],
                "confidence": 0.99, "method": "exact_seed_match"}
    words = set(normalized.split())
    cues = {
        "fr": {"bonjour", "merci", "comment", "vas", "avec", "pour", "est", "une"},
        "en": {"hello", "thank", "you", "how", "are", "the", "and", "with"},
        "ln": {"mbote", "matondi", "nazo", "yo", "nini", "malamu"},
    }
    scores = {code: len(words & terms) for code, terms in cues.items()}
    best = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    if not ordered or ordered[0] == 0 or ordered[0] == ordered[1]:
        return {"language": "und", "confidence": 0.0, "method": "insufficient_seed_evidence"}
    return {"language": best, "name": LANGUAGES[best]["name"],
            "confidence": min(0.75, 0.45 + 0.1 * (ordered[0] - ordered[1])),
            "method": "seed_lexicon_heuristic"}

def translate_seeded(text: str, target_language: str) -> dict:
    target = normalize_language(target_language)
    if target is None:
        raise ValueError("Langue cible inconnue.")
    needle = _normalize_text(text)
    for concept in LEXICAL_CONCEPTS:
        source_code = None
        for code, forms in concept["forms"].items():
            if any(_normalize_text(form) == needle for form in forms):
                source_code = code
                break
        if source_code is None:
            continue
        translations = list(concept["forms"].get(target, ()))
        return {
            "status": "seeded_match",
            "concept": concept["concept"],
            "source_language": source_code,
            "source_text": text,
            "target_language": target,
            "target_language_name": LANGUAGES[target]["name"],
            "translations": translations,
            "complete": bool(translations),
            "source_meaning": concept["source_meanings"].get(source_code),
            "source": concept["source_files"].get(source_code),
            "target_source": concept["source_files"].get(target),
            "translation_is_general": False,
            "message": None if translations else
                "Le cerveau possède le concept source, mais aucune forme cible n'est fournie dans le corpus Lingala.",
        }
    return {
        "status": "not_in_seed_lexicon",
        "source_text": text,
        "target_language": target,
        "translations": [],
        "translation_is_general": False,
        "message": "Aucune correspondance exacte dans les graines lexicales installées. "
                   "Le moteur refuse d'inventer une traduction.",
    }

_TRANSLATION_PATTERNS = (
    re.compile(r"^traduis\s+(.+?)\s+(?:en|vers)\s+([\wÀ-ÿ -]+)[.!?]*$", re.I),
    re.compile(r"^translate\s+(.+?)\s+to\s+([\wÀ-ÿ -]+)[.!?]*$", re.I),
)

def parse_translation_request(text: str) -> tuple[str, str] | None:
    raw = (text or "").strip()
    for pattern in _TRANSLATION_PATTERNS:
        match = pattern.match(raw)
        if match:
            source_text = match.group(1).strip().strip("\"'“”")
            target = normalize_language(match.group(2).strip())
            if source_text and target:
                return source_text, target
    return None

def language_status() -> dict:
    counts = {
        code: sum(len(concept["forms"].get(code, ())) for concept in LEXICAL_CONCEPTS)
        for code in LANGUAGES
    }
    return {
        "languages": {
            code: {**details, "entries": counts[code]}
            for code, details in LANGUAGES.items()
        },
        "concept_count": len(LEXICAL_CONCEPTS),
        "lexical_entries": sum(counts.values()),
        "seeded_languages": ["fr", "en", "ln"],
        "seed_source": "CERVEAU_IA_PYTHON/languages/{en,fr,lingala}/seed.json",
        "translation_scope": "micro-lexique exact de démarrage, pas traduction générale de phrases",
    }
