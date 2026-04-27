from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

_SYSTEM = """You are a job requirements analyst. Extract and structure the key information from the job description.

Return your analysis in exactly this format (replace the examples with actual content from the job posting):

REQUIRED QUALIFICATIONS:
- Python 3+ years
- AWS/Cloud experience

PREFERRED QUALIFICATIONS:
- Kubernetes expertise
- Previous startup experience

ROLE CONTEXT:
- Company tone: startup
- Seniority: mid
- Domain: cloud infrastructure / software engineering
- Key responsibilities: design scalable APIs, mentor junior engineers, own deployment pipeline"""


def run_job_analyzer(job_description: str, llm: ChatOllama) -> str:
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"Analyze this job description:\n\n{job_description}"),
    ]
    return llm.invoke(messages).content
