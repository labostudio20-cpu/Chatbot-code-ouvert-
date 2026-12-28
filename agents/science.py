from .base import AgentSpec
from brainhub.tools import try_calculate
SPEC=AgentSpec("science","Mathématiques et sciences","Calculs et explications scientifiques.",("calcul","math","equation","addition","multiplication","physique","chimie","biologie","unite","conversion","pourcentage"))
def summarize(agent, question, conversation_id, evidence_count):
    result=try_calculate(question)
    return "Mathématiques : "+result if result else ""
