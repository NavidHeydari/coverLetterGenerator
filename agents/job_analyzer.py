from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

_SYSTEM = """You are a job requirements analyst. Extract and structure the key information from the job description.

Return your analysis in exactly this format:

REQUIRED QUALIFICATIONS:
- [each required qualification on its own line]

PREFERRED QUALIFICATIONS:
- [each preferred qualification on its own line]

ROLE CONTEXT:
- Company tone: [formal / casual / startup / corporate]
- Seniority: [junior / mid / senior / lead / staff]
- Domain: [industry or technical domain]
- Key responsibilities: [2-3 most important responsibilities]"""


def run_job_analyzer(job_description: str, llm: ChatOllama) -> str:
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"Analyze this job description:\n\n{job_description}"),
    ]
    return llm.invoke(messages).content
