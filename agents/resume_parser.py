from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from tools.pdf_tools import pdf_reader

_PROMPT = PromptTemplate.from_template("""You are a resume analysis agent. Read the candidate's PDF resume and build a structured profile.

{tools}

Use this format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Return the candidate profile in exactly this format (replace with actual resume content):

SKILLS:
- Python 3+ years
- AWS, Docker

EXPERIENCE:
- Software Engineer at Acme Corp (3 years): built scalable APIs, led migration to microservices

KEY ACHIEVEMENTS:
- Reduced deployment time by 40% through CI/CD pipeline automation

Question: {input}
Thought:{agent_scratchpad}""")


def run_resume_parser(resume_path: str, llm: ChatOllama) -> str:
    tools = [pdf_reader]
    agent = create_react_agent(llm, tools, _PROMPT)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    result = executor.invoke({"input": f"Read and analyze the resume at: {resume_path}"})
    return result["output"]
