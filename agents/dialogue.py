from .base import AgentSpec
SPEC=AgentSpec("dialogue","Dialogue et langage","Intentions, formulation et conversation.",("bonjour","salut","conversation","phrase","langage","francais","anglais","comprendre","humain","question","expliquer","traduire"))
def summarize(agent, question, conversation_id, evidence_count):
    return "Dialogue : demande formulée sous forme de question." if "?" in question else "Dialogue : consigne ou demande déclarative détectée."
