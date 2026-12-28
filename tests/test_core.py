from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from brainhub.knowledge import KnowledgeStore
from brainhub.memory import ConversationMemory
from brainhub.orchestrator import BrainHub
from brainhub.router import IntentRouter
from brainhub.tools import convert_units, safe_calculate, text_statistics
from brainhub.workspace import Workspace


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "test.sqlite3"
        self.store = KnowledgeStore(self.db)
        self.memory = ConversationMemory(self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_seeded_brain_and_knowledge_answer(self):
        brain = BrainHub(self.store, self.memory)
        result = brain.answer("Explique Python", "test")
        self.assertIn("Python", result.answer)
        self.assertTrue(result.evidence)

    def test_greeting(self):
        brain = BrainHub(self.store, self.memory)
        self.assertIn("Bonjour", brain.answer("salut", "hello").answer)

    def test_memory_isolated_by_conversation(self):
        self.memory.add("a", "user", "sujet privé")
        self.assertEqual(self.memory.recent("b"), [])
        self.assertEqual(self.memory.recent("a")[0][1], "sujet privé")

    def test_safe_calculator(self):
        self.assertEqual(safe_calculate("2 + 3 * 4"), 14)
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('x')")

    def test_division_by_zero_rejected(self):
        with self.assertRaises(ZeroDivisionError):
            safe_calculate("1 / 0")

    def test_unit_conversion(self):
        self.assertAlmostEqual(convert_units(1, "km", "m"), 1000)

    def test_invalid_unit_conversion(self):
        with self.assertRaises(ValueError):
            convert_units(1, "kg", "m")

    def test_text_statistics(self):
        stats = text_statistics("Bonjour. Comment ça va ?")
        self.assertEqual(stats["sentences"], 2)

    def test_router_software(self):
        chosen = IntentRouter().route("corrige cette erreur Python")
        self.assertEqual(chosen[0].agent_id, "software")

    def test_router_vision(self):
        chosen = IntentRouter().route("analyse cette image")
        self.assertEqual(chosen[0].agent_id, "vision")

    def test_router_plural_workspace_request(self):
        chosen = IntentRouter().route("liste les fichiers dans le dossier")
        self.assertEqual(chosen[0].agent_id, "workspace")

    def test_all_thirteen_agents_are_registered(self):
        from brainhub.router import AGENTS
        self.assertEqual(len(AGENTS), 13)
        self.assertEqual(len({agent.agent_id for agent in AGENTS}), 13)

    def test_workspace_requires_approval(self):
        workspace = Workspace(Path(self.temp.name) / "workspace")
        with self.assertRaises(PermissionError):
            workspace.write_text("note.txt", "test")

    def test_workspace_blocks_traversal(self):
        workspace = Workspace(Path(self.temp.name) / "workspace")
        with self.assertRaises(PermissionError):
            workspace.read_text("../outside.txt")

    def test_workspace_approved_write(self):
        workspace = Workspace(Path(self.temp.name) / "workspace")
        workspace.write_text("note.txt", "contenu", approved=True)
        self.assertEqual(workspace.read_text("note.txt"), "contenu")

    def test_followup_context(self):
        brain = BrainHub(self.store, self.memory)
        brain.answer("Explique Python", "follow")
        follow = brain.answer("Et ses avantages ?", "follow")
        self.assertTrue(follow.evidence)

    def test_neural_router_has_trained_parameters(self):
        from brainhub.neural_router import build_seeded_router
        network = build_seeded_router()
        label, confidence = network.predict("écris du code python")
        self.assertEqual(label, "software")
        self.assertGreater(confidence, 0)
        self.assertGreater(network.parameter_count, 0)


if __name__ == "__main__":
    unittest.main()
