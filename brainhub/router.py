from __future__ import annotations

from agents.base import AgentSpec
from agents.registry import AGENTS
from .text import normalize, tokens


class IntentRouter:
    def route(self, message: str, limit: int = 3) -> list[AgentSpec]:
        from .image_generation import is_generation_request
        if is_generation_request(message):
            return [next(agent for agent in AGENTS if agent.agent_id == "imagegen")]
        normalized = normalize(message)
        words = set(tokens(message, remove_stop_words=False))
        scored: list[tuple[int, int, AgentSpec]] = []
        for order, spec in enumerate(AGENTS):
            score = 0
            for keyword in spec.keywords:
                key = normalize(keyword)
                if " " in key and key in normalized:
                    score += 3
                elif any(word == key or (len(key) >= 4 and word.startswith(key)) for word in words):
                    score += 2
            scored.append((score, -order, spec))
        ranked = [item for item in sorted(scored, reverse=True) if item[0] > 0]
        if not ranked:
            return [next(agent for agent in AGENTS if agent.agent_id == "knowledge")]
        return [item[2] for item in ranked[:max(1, min(limit, 5))]]
