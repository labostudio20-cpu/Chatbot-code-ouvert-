"""Cerveau Transformer V2 : architecture locale, entraînement depuis zéro, runtime optionnel."""
from .config import CerveauConfig
from .tokenizer import ByteTokenizer
__all__ = ["CerveauConfig", "ByteTokenizer"]
