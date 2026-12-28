from __future__ import annotations
from dataclasses import dataclass
@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    name: str
    purpose: str
    keywords: tuple[str, ...]
