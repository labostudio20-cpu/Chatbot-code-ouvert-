from __future__ import annotations

from agents.base import AgentSpec
from agents.registry import HANDLERS
from .knowledge import KnowledgeStore
from .memory import ConversationMemory
from .schemas import AgentResult
from .text import short_excerpt
from .workspace import Workspace


class SpecialistAgent:
    """Runtime commun ; les profils et leurs gestionnaires résident dans agents/."""

    LANGUAGES = (
        "python", "java", "kotlin", "javascript", "typescript", "c++", "c#", "rust",
        "go", "swift", "php", "ruby", "html", "css", "sql",
    )

    def __init__(self, spec: AgentSpec, store: KnowledgeStore,
                 memory: ConversationMemory | None = None,
                 workspace: Workspace | None = None):
        self.spec = spec
        self.store = store
        self.memory = memory or ConversationMemory(store.database)
        self.workspace = workspace or Workspace()

    def _specialized_summary(self, question: str, conversation_id: str | None,
                             evidence_count: int) -> str:
        handler = HANDLERS.get(self.spec.agent_id)
        return handler(self, question, conversation_id, evidence_count) if handler else ""

    def run(self, question: str, conversation_id: str | None = None) -> AgentResult:
        results = self.store.search(question, limit=4)
        summary = self._specialized_summary(question, conversation_id, len(results))
        confidence = min(0.95, 0.25 + (results[0].score / 12.0)) if results else 0.0
        if not summary:
            summary = (
                f"{self.spec.name} a trouvé {len(results)} élément(s) documentaire(s)."
                if results else
                f"{self.spec.name} n'a pas trouvé de document suffisamment pertinent."
            )
        return AgentResult(
            agent_id=self.spec.agent_id,
            agent_name=self.spec.name,
            summary=summary,
            evidence=results,
            confidence=confidence,
        )
