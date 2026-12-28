from .base import AgentSpec
SPEC=AgentSpec("knowledge","Connaissances et recherche","Recherche documentaire et synthèse fondée.",("recherche","source","connaissance","document","corpus","information","histoire","definition","explique","resume"))
def summarize(agent, question, conversation_id, evidence_count):
    return f"Connaissances : {evidence_count} passage(s) documentaire(s) récupéré(s)." if evidence_count else "Connaissances : aucune source suffisamment pertinente dans le corpus local."
