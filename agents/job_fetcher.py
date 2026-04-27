from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from tools.web_tools import http_fetch, html_parse, headless_browser

_PROMPT = PromptTemplate.from_template("""You are a web scraping agent that extracts job descriptions from URLs.

You have three tools:
- html_parse: strips nav/footer noise — use this first for most pages
- headless_browser: for JavaScript-rendered boards (Greenhouse, Lever, Workday, LinkedIn)
- http_fetch: raw HTML — use only if the others return nothing useful

Strategy: try html_parse first. If result is under 200 characters or empty, try headless_browser.
If headless_browser also returns under 200 characters or empty, use http_fetch as a last resort.
Return ONLY the job description text, with no navigation or ads.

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

Question: {input}
Thought:{agent_scratchpad}""")


def run_job_fetcher(url: str, llm: ChatOllama) -> str:
    tools = [html_parse, headless_browser, http_fetch]
    agent = create_react_agent(llm, tools, _PROMPT)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    result = executor.invoke({"input": f"Fetch the job description from: {url}"})
    return result["output"]
