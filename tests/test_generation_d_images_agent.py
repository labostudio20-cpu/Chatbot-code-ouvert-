from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from generation_d_images_agent import generate_image, save_generation, parse_prompt
from generation_d_images_agent.fractal_backend import render_fractal
from generation_d_images_agent.config import GenerationConfig

class GenerationImagesFolderTests(unittest.TestCase):
    def test_three_engines_create_png_without_pretrained_weights(self):
        cases = [
            ("Une maison", "scene", "procedural-scene"),
            ("Art abstrait néon", "bloom", "nova-procedural-bloom"),
            ("Mandelbrot fractal", "fractal", "mathematical-fractal"),
        ]
        for prompt, engine, expected in cases:
            with self.subTest(engine=engine):
                data, metadata = generate_image(prompt, 128, 128, engine=engine, seed=7)
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(metadata["engine"], expected)
                self.assertFalse(metadata.get("weights_required", False))
                self.assertFalse(metadata.get("external_model_required", False))

    def test_abstract_renderer_is_reproducible_for_same_prompt_and_seed(self):
        first, _ = generate_image("art abstrait", 128, 128, "bloom", 4)
        second, _ = generate_image("art abstrait", 128, 128, "bloom", 4)
        self.assertEqual(first, second)

    def test_fractal_is_real_png(self):
        image, metadata = render_fractal(GenerationConfig("Mandelbrot", 128, 128, 3))
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (128, 128))
        self.assertEqual(metadata["fractal"], "mandelbrot")

    def test_prompt_weight_parser(self):
        parsed = [(item.text, item.weight) for item in parse_prompt("a (bright:1.3) [muted]")]
        values = dict(parsed)
        self.assertAlmostEqual(values["bright"], 1.3)
        self.assertAlmostEqual(values["muted"], 1.0 / 1.1, places=3)

    def test_generation_gallery_persists_png_json_and_manifest(self):
        data, metadata = generate_image("art abstrait", 128, 128, "bloom", 9)
        with tempfile.TemporaryDirectory() as folder:
            record = save_generation(data, "art abstrait", metadata, folder)
            self.assertTrue((Path(folder) / record["filename"]).is_file())
            self.assertTrue((Path(folder) / record["metadata_file"]).is_file())
            self.assertTrue((Path(folder) / "manifest.json").is_file())

    def test_engine_validation(self):
        with self.assertRaises(ValueError):
            generate_image("test", 32, 32, "bloom")
        with self.assertRaises(ValueError):
            generate_image("test", 128, 128, "unknown")

if __name__ == "__main__":
    unittest.main()
