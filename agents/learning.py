from .base import AgentSpec
from brainhub.text import normalize
SPEC=AgentSpec("learning","Apprentissage et corpus","Enrichissement contrôlé des connaissances.",("apprendre","entrainer","entrainement","corpus","apprentissage","neurone","reseau","donnees","indexer"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if any(w in q for w in ("corpus","apprendre","entrainer","donnees","indexer")):
        return f"Apprentissage documentaire : {agent.store.count()} document(s) actuellement indexé(s)."
    return ""
