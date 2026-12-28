from __future__ import annotations
import unittest
from brainhub.language_bridge import (
    detect_language, language_status, normalize_language, parse_translation_request,
    translate_seeded,
)

class LanguageBridgeTests(unittest.TestCase):
    def test_seeded_french_english_lingala_greeting(self):
        self.assertEqual(translate_seeded("Bonjour", "en")["translations"], ["Hello"])
        self.assertEqual(translate_seeded("Hello", "ln")["translations"], ["Mbote"])
        self.assertEqual(translate_seeded("Mbote", "fr")["translations"], ["Bonjour"])

    def test_seeded_gratitude(self):
        self.assertEqual(translate_seeded("Merci", "ln")["translations"], ["Matondi"])
        self.assertEqual(translate_seeded("Matondi", "en")["translations"], ["Thank you"])

    def test_missing_lingala_form_is_explicit(self):
        result = translate_seeded("How are you?", "ln")
        self.assertEqual(result["status"], "seeded_match")
        self.assertEqual(result["translations"], [])
        self.assertFalse(result["complete"])

    def test_unknown_sentence_is_not_fabricated(self):
        result = translate_seeded("I am going to the market", "fr")
        self.assertEqual(result["status"], "not_in_seed_lexicon")
        self.assertEqual(result["translations"], [])

    def test_language_detection_is_cautious(self):
        self.assertEqual(detect_language("Bonjour")["language"], "fr")
        self.assertEqual(detect_language("Hello")["language"], "en")
        self.assertEqual(detect_language("Mbote")["language"], "ln")
        self.assertEqual(detect_language("xyz qqq 123")["language"], "und")

    def test_language_aliases_and_unseeded_languages(self):
        self.assertEqual(normalize_language("lingala"), "ln")
        self.assertEqual(normalize_language("swahili"), "sw")
        status = language_status()
        self.assertEqual(status["seeded_languages"], ["fr", "en", "ln"])
        self.assertEqual(status["languages"]["sw"]["entries"], 0)

    def test_translation_request_parser(self):
        self.assertEqual(parse_translation_request("Traduis Bonjour en lingala"), ("Bonjour", "ln"))
        self.assertEqual(parse_translation_request("Translate Hello to French"), ("Hello", "fr"))
        self.assertIsNone(parse_translation_request("Comment vas-tu ?"))

if __name__ == "__main__":
    unittest.main()
