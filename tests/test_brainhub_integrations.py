from __future__ import annotations
import tempfile
import unittest
from pathlib import Path

from brainhub.orchestrator import BrainHub
from brainhub.knowledge import KnowledgeStore
from brainhub.memory import ConversationMemory

class BrainHubIntegrationTests(unittest.TestCase):
    def test_translation_request_uses_the_seeded_lexicon(self):
        with tempfile.TemporaryDirectory() as folder:
            database=Path(folder)/"brain.sqlite3"
            brain=BrainHub(KnowledgeStore(database),ConversationMemory(database))
            answer=brain.answer("Traduis Bonjour en lingala","test-translation")
            self.assertEqual(answer.answer,"Mbote")

    def test_lingala_greeting_is_recognized(self):
        with tempfile.TemporaryDirectory() as folder:
            database=Path(folder)/"brain.sqlite3"
            brain=BrainHub(KnowledgeStore(database),ConversationMemory(database))
            answer=brain.answer("Mbote","test-greeting")
            self.assertEqual(answer.answer,"Mbote !")

    def test_thirteen_agents_are_preserved_with_extra_subsystems(self):
        with tempfile.TemporaryDirectory() as folder:
            database=Path(folder)/"brain.sqlite3"
            brain=BrainHub(KnowledgeStore(database),ConversationMemory(database))
            status=brain.status()
            self.assertEqual(status["agents"],13)
            self.assertIn("cereau_core",status)
            self.assertIn("reservoir_router",status)
            self.assertEqual(status["reservoir_router"]["neurons"],512)
            self.assertIn("vision",status)
            self.assertIn("language_support",status)

if __name__=="__main__":
    unittest.main()
