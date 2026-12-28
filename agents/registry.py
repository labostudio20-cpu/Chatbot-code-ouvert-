"""Registre central : exactement treize profils, chacun défini dans son propre module."""
from .dialogue import SPEC as DIALOGUE, summarize as dialogue
from .knowledge import SPEC as KNOWLEDGE, summarize as knowledge
from .reasoning import SPEC as REASONING, summarize as reasoning
from .software import SPEC as SOFTWARE, summarize as software
from .science import SPEC as SCIENCE, summarize as science
from .memory import SPEC as MEMORY, summarize as memory
from .vision import SPEC as VISION, summarize as vision
from .research import SPEC as RESEARCH, summarize as research
from .verification import SPEC as VERIFICATION, summarize as verification
from .workspace import SPEC as WORKSPACE, summarize as workspace
from .systems import SPEC as SYSTEMS, summarize as systems
from .learning import SPEC as LEARNING, summarize as learning
from .imagegen import SPEC as IMAGEGEN, summarize as imagegen
AGENTS=(DIALOGUE,KNOWLEDGE,REASONING,SOFTWARE,SCIENCE,MEMORY,VISION,RESEARCH,VERIFICATION,WORKSPACE,SYSTEMS,LEARNING,IMAGEGEN)
HANDLERS={"dialogue":dialogue,"knowledge":knowledge,"reasoning":reasoning,"software":software,
"science":science,"memory":memory,"vision":vision,"research":research,"verification":verification,
"workspace":workspace,"systems":systems,"learning":learning,"imagegen":imagegen}
if len(AGENTS)!=13 or len({item.agent_id for item in AGENTS})!=13:
    raise RuntimeError("Le registre doit contenir exactement treize spécialistes uniques.")
