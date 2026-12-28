from __future__ import annotations

import io
import struct
import unittest

from PIL import Image

from brainhub.image_generation import transform_image


class ImageTransformTests(unittest.TestCase):
    def _sample_png(self) -> bytes:
        image = Image.new("RGB", (80, 60), (110, 150, 190))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def test_image_to_image_returns_png_without_weights(self):
        output, metadata = transform_image(self._sample_png(), "effet crayon", "photo.png")
        self.assertTrue(output.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", output[16:24]), (80, 60))
        self.assertEqual(metadata["style"], "pencil")
        self.assertFalse(metadata["weights_required"])
        self.assertFalse(metadata["external_model_required"])

    def test_common_styles_are_available(self):
        for prompt, expected in [
            ("aquarelle", "watercolor"),
            ("pixel art", "pixel"),
            ("dessin cartoon", "cartoon"),
            ("noir et blanc", "noir"),
            ("sépia vintage", "sepia"),
            ("effet néon", "neon"),
            ("couleurs vives", "vivid"),
            ("flou doux", "soft"),
            ("accentue la netteté", "sharpen"),
        ]:
            with self.subTest(prompt=prompt):
                _, metadata = transform_image(self._sample_png(), prompt)
                self.assertEqual(metadata["style"], expected)

    def test_unknown_style_is_rejected(self):
        with self.assertRaises(ValueError):
            transform_image(self._sample_png(), "ajoute un dragon réaliste")

    def test_input_size_is_limited(self):
        with self.assertRaises(ValueError):
            transform_image(b"x" * (8 * 1024 * 1024 + 1), "aquarelle")


if __name__ == "__main__":
    unittest.main()
