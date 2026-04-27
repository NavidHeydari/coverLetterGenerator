from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

_FULL_FORMAT = """
Format as a full professional letter:
- Header: candidate's name and contact info (extract from profile)
- Date: today's date
- Hiring manager block: "Hiring Manager" plus company name if identifiable
- Body: exactly 3 paragraphs
- Sign-off: "Sincerely," followed by candidate's name
"""

_BODY_ONLY_FORMAT = """
Write only the 3 body paragraphs. No header, date, or sign-off.
This will be pasted directly into an online application form.
"""

_SYSTEM_TEMPLATE = """You are an expert cover letter writer. Write a targeted, concise, professional cover letter.

Rules — follow all of these without exception:
- Never open with "I am writing to apply for..." or any variation
- No buzzwords: passionate, leverage, synergy, proactive, dynamic, results-driven
- Active voice throughout
- Exactly 3 paragraphs: (1) hook and fit, (2) evidence of impact, (3) confident forward-looking close
- Write as a real human would — natural, direct, varied sentence length

{format_instructions}"""


def run_cover_letter_writer(
    job_analysis: str, candidate_profile: str, letter_format: str, llm: ChatOllama
) -> str:
    fmt = _FULL_FORMAT if letter_format == "full" else _BODY_ONLY_FORMAT
    system = _SYSTEM_TEMPLATE.format(format_instructions=fmt)
    messages = [
        SystemMessage(content=system),
        HumanMessage(
            content=f"Job Analysis:\n{job_analysis}\n\nCandidate Profile:\n{candidate_profile}\n\nWrite the cover letter."
        ),
    ]
    return llm.invoke(messages).content
