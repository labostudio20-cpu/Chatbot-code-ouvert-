from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KnowledgeHit:
    title: str
    source: str
    excerpt: str
    score: float


@dataclass
class AgentResult:
    agent_id: str
    agent_name: str
    summary: str
    evidence: list[KnowledgeHit] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class ChatResult:
    answer: str
    conversation_id: str
    agents: list[str] = field(default_factory=list)
    evidence: list[KnowledgeHit] = field(default_factory=list)
    confidence: float = 0.0
    mode: str = "offline-retrieval"
    artifacts: list[dict] = field(default_factory=list)
