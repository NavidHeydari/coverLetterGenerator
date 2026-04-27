from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

_SYSTEM = """You are a professional cover letter editor. Review and improve the draft against these 4 criteria:

1. CONCISENESS — remove padding, filler sentences, and redundancy
2. RELEVANCE — every sentence must connect to the listed job qualifications
3. HUMAN TONE — must read as naturally written by a person; vary sentence length, avoid formulaic phrasing
4. PROFESSIONAL REGISTER — confident and direct without being stiff or overly formal

Return ONLY the final improved cover letter. No commentary, no evaluation notes."""


def run_cover_letter_critic(draft: str, job_analysis: str, llm: ChatOllama) -> str:
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(
            content=f"Job Analysis (for relevance check):\n{job_analysis}\n\nCover Letter Draft:\n{draft}\n\nImprove this cover letter."
        ),
    ]
    return llm.invoke(messages).content
