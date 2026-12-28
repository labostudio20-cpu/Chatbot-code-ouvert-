from __future__ import annotations
import tempfile
import unittest
from pathlib import Path

from agents.registry import AGENTS, HANDLERS
from brainhub.router import IntentRouter
from brainhub.knowledge import KnowledgeStore
from brainhub.memory import ConversationMemory
from brainhub.agents import SpecialistAgent

class AgentModuleTests(unittest.TestCase):
    def test_exactly_thirteen_visible_profiles(self):
        self.assertEqual(len(AGENTS), 13)
        self.assertEqual(len({spec.agent_id for spec in AGENTS}), 13)
        self.assertEqual(set(HANDLERS), {spec.agent_id for spec in AGENTS})

    def test_every_profile_has_its_own_module(self):
        import agents.dialogue, agents.knowledge, agents.reasoning, agents.software
        import agents.science, agents.memory, agents.vision, agents.research
        import agents.verification, agents.workspace, agents.systems
        import agents.learning, agents.imagegen
        modules = (agents.dialogue, agents.knowledge, agents.reasoning, agents.software,
                   agents.science, agents.memory, agents.vision, agents.research,
                   agents.verification, agents.workspace, agents.systems,
                   agents.learning, agents.imagegen)
        self.assertEqual(len(modules), 13)
        self.assertEqual({module.SPEC.agent_id for module in modules},
                         {spec.agent_id for spec in AGENTS})

    def test_image_folder_is_not_registered_as_fourteenth_agent(self):
        self.assertEqual(len(AGENTS), 13)
        self.assertEqual(IntentRouter().route("Dessine un robot")[0].agent_id, "imagegen")
        self.assertNotIn("generation_d_images_agent", {spec.agent_id for spec in AGENTS})

    def test_specialist_uses_its_dedicated_handler(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "test.sqlite3"
            store = KnowledgeStore(database)
            memory = ConversationMemory(database)
            spec = next(item for item in AGENTS if item.agent_id == "reasoning")
            agent = SpecialistAgent(spec, store, memory)
            summary = agent._specialized_summary("Fais un plan par étapes", "test", 0)
            self.assertIn("Raisonnement", summary)

if __name__ == "__main__":
    unittest.main()
