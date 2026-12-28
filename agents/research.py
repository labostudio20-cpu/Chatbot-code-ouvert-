from .base import AgentSpec
SPEC=AgentSpec("research","Recherche comparative","Comparaison de concepts et de solutions.",("compare","comparaison","avantage","inconvenient","difference","alternatif"))
def summarize(agent, question, conversation_id, evidence_count):
    return f"Recherche comparative : {evidence_count} passage(s) documentaire(s) disponible(s)." if evidence_count else ""
