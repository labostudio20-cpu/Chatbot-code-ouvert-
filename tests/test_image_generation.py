from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from brainhub.knowledge import KnowledgeStore
from brainhub.memory import ConversationMemory
from brainhub.orchestrator import BrainHub

from brainhub.image_generation import is_generation_request, render_image
from brainhub.router import IntentRouter


class ProceduralImageGenerationTests(unittest.TestCase):
    def test_renderer_emits_png_without_external_dependencies(self):
        data, metadata = render_image("Dessine une maison dans une forêt", 256, 192)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", data[16:24]), (256, 192))
        self.assertEqual(metadata["engine"], "procedural-python")
        self.assertFalse(metadata["weights_required"])
        self.assertEqual(metadata["external_dependencies"], [])

    def test_generation_is_deterministic(self):
        first, _ = render_image("Draw a robot at night", 128, 128)
        second, _ = render_image("Draw a robot at night", 128, 128)
        self.assertEqual(first, second)

    def test_generation_intent_detection(self):
        self.assertTrue(is_generation_request("Dessine une voiture au soleil"))
        self.assertTrue(is_generation_request("Generate an image of a robot"))
        self.assertFalse(is_generation_request("Comment générer des images en Python ?"))
        self.assertFalse(is_generation_request("Analyse cette image"))

    def test_router_separates_image_generation_and_vision(self):
        router = IntentRouter()
        self.assertEqual(router.route("Dessine une voiture")[0].agent_id, "imagegen")
        self.assertEqual(router.route("Analyse cette image")[0].agent_id, "vision")

    def test_unsafe_request_is_rejected(self):
        with self.assertRaises(ValueError):
            render_image("Dessine une image pornographique", 128, 128)

    def test_dimensions_are_limited(self):
        with self.assertRaises(ValueError):
            render_image("Dessine une fleur", 1024, 1024)

    def test_chat_returns_a_generated_png_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "brainhub-test.sqlite3"
            store = KnowledgeStore(database)
            memory = ConversationMemory(database)
            result = BrainHub(store, memory).answer("Dessine un robot", "image-test")
        self.assertEqual(result.agents, ["Génération d'images"])
        self.assertEqual(len(result.artifacts), 1)
        self.assertEqual(result.artifacts[0]["type"], "image/png")
        self.assertTrue(result.artifacts[0]["data_base64"])


if __name__ == "__main__":
    unittest.main()
