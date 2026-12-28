from __future__ import annotations

from .knowledge import KnowledgeStore
from .router import AgentSpec
from .schemas import AgentResult


class SpecialistAgent:
    """Agent déterministe : recherche dans le corpus et rapporte ses preuves."""

    def __init__(self, spec: AgentSpec, store: KnowledgeStore):
        self.spec = spec
        self.store = store

    def run(self, question: str) -> AgentResult:
        results = self.store.search(question, limit=4)
        confidence = min(0.95, 0.25 + (results[0].score / 12.0)) if results else 0.0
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
