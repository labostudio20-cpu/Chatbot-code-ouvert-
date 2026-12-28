from .base import AgentSpec
SPEC=AgentSpec("software","Programmation et code","Conception, lecture et débogage logiciel.",("code","python","java","kotlin","javascript","typescript","cpp","bug","erreur","fonction","classe","api","programmation"))
def summarize(agent, question, conversation_id, evidence_count):
    found=[lang for lang in agent.LANGUAGES if lang in question.lower()]
    if found: return "Programmation : langage(s) repéré(s) : "+", ".join(found)+"."
    if any(w in question.lower() for w in ("code","erreur","bug","programme")): return "Programmation : fournis le code et le message d'erreur complet pour un diagnostic vérifiable."
    return ""
