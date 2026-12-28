from .base import AgentSpec
from brainhub.text import normalize, short_excerpt
SPEC=AgentSpec("memory","Mémoire et contexte","Continuité, références et préférences de session.",("souviens","rappelle","memoire","precedent","avant","historique","contexte"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if not any(w in q for w in ("rappelle","precedent","historique","memoire","avant")): return ""
    history=agent.memory.recent(conversation_id or "default",limit=6)
    previous=next((value for role,value in reversed(history) if role=="user"),"")
    return "Mémoire de cette conversation : dernier sujet utilisateur — "+short_excerpt(previous,180) if previous else "Mémoire : aucun message antérieur disponible dans cette conversation."
