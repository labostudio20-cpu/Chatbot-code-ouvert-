from __future__ import annotations
import os
import tempfile
import unittest
from pathlib import Path

from brainhub.cereau_core.config import CerveauConfig
from brainhub.cereau_core.tokenizer import ByteTokenizer
from brainhub.cereau_core.runtime import CerveauRuntime

class CerveauCoreTests(unittest.TestCase):
    def test_byte_tokenizer_roundtrips_utf8_multilingual_text(self):
        tokenizer=ByteTokenizer()
        text="Bonjour · Hello · Mbote · Tshiluba · العربية"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)),text)
        self.assertEqual(tokenizer.vocab_size,259)

    def test_config_is_bounded_and_valid(self):
        cfg=CerveauConfig()
        cfg.validate()
        self.assertEqual(cfg.vocab_size,259)
        with self.assertRaises(ValueError):
            CerveauConfig(d_model=127,n_heads=4).validate()
        with self.assertRaises(ValueError):
            CerveauConfig(context_length=4096).validate()

    def test_runtime_never_downloads_weights_and_requires_explicit_enable(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime=CerveauRuntime(Path(folder)/"missing.pt",enabled=False)
            status=runtime.status()
            self.assertFalse(status["checkpoint_available"])
            self.assertFalse(status["loaded"])
            self.assertFalse(status["enabled"])
            self.assertFalse(status["pretrained_weights_required"])
            self.assertFalse(status["pretrained_weights_downloaded"])
            with self.assertRaises(RuntimeError):
                runtime.generate("Bonjour")

if __name__=="__main__":
    unittest.main()
