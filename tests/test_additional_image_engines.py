from __future__ import annotations

import unittest
from generation_d_images_agent import AVAILABLE_ENGINES, generate_image
from generation_d_images_agent.tree_backend import render_tree
from generation_d_images_agent.material_backend import generate_material, MATERIALS
from brainhub.router import IntentRouter


class AdditionalNoWeightImageEnginesTests(unittest.TestCase):
    def test_two_new_engines_are_separate_from_the_thirteen_agent_registry(self):
        from agents.registry import AGENTS
        self.assertIn("tree", AVAILABLE_ENGINES)
        self.assertIn("material", AVAILABLE_ENGINES)
        self.assertEqual(len(AGENTS), 13)
        self.assertNotIn("generation_d_images_agent", {item.agent_id for item in AGENTS})

    def test_tree_engine_creates_png_with_species_and_bounded_growth(self):
        data, metadata = generate_image("un cerisier en fleurs au printemps", 256, 256,
                                        engine="tree", seed=19)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(metadata["engine"], "procedural-tree-growth")
        self.assertEqual(metadata["species"], "cherry")
        self.assertEqual(metadata["season"], "spring")
        self.assertGreater(metadata["branch_segments"], 0)
        self.assertLessEqual(metadata["branch_segments"], 1400)
        self.assertFalse(metadata["weights_required"])

    def test_tree_is_deterministic_for_a_fixed_seed(self):
        first, _ = render_tree("oak tree in summer", 192, 192, 12)
        second, _ = render_tree("oak tree in summer", 192, 192, 12)
        self.assertEqual(first, second)

    def test_tree_rejects_unsupported_dimensions(self):
        with self.assertRaises(ValueError):
            render_tree("birch", 96, 128, 2)

    def test_material_engine_creates_all_supported_material_types(self):
        prompts = {
            "texture de bois de noyer": "wood",
            "brushed metal": "metal",
            "papier kraft": "paper",
            "plastic matte": "plastic",
            "marble white stone": "marble",
        }
        self.assertEqual(set(MATERIALS), {"wood", "metal", "paper", "plastic", "marble"})
        for prompt, expected in prompts.items():
            with self.subTest(prompt=prompt):
                data, metadata = generate_image(prompt, 128, 128,
                                                engine="material", seed=5)
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(metadata["material"], expected)
                self.assertFalse(metadata["weights_required"])
                self.assertFalse(metadata["external_model_required"])

    def test_material_textures_are_reproducible_for_same_seed(self):
        a, _ = generate_material("texture de bois", 128, 128, 99)
        b, _ = generate_material("texture de bois", 128, 128, 99)
        self.assertEqual(a, b)

    def test_auto_selects_tree_and_material(self):
        _, tree = generate_image("Dessine un chêne", 128, 128, "auto", 3)
        _, material = generate_image("Génère une texture de métal", 128, 128, "auto", 3)
        self.assertEqual(tree["selected_engine"], "tree")
        self.assertEqual(material["selected_engine"], "material")

    def test_router_sends_tree_and_material_requests_to_existing_imagegen_agent(self):
        router = IntentRouter()
        self.assertEqual(router.route("Dessine un arbre")[0].agent_id, "imagegen")
        self.assertEqual(router.route("Génère une texture de métal")[0].agent_id, "imagegen")

if __name__ == "__main__":
    unittest.main()
