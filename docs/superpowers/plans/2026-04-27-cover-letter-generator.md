# Cover Letter Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 5-agent LangChain pipeline that takes a job URL and PDF resume from the CLI and writes a targeted, human-quality cover letter to disk.

**Architecture:** Sequential pipeline of 5 LangChain ReAct agents (for tool-using agents) and direct LLM calls (for reasoning-only agents), all backed by a locally running Ollama model. The orchestrator in `main.py` chains agents in order, passing structured text between them.

**Tech Stack:** Python 3.11+, LangChain 0.3+, langchain-ollama, requests, BeautifulSoup4, Playwright, pypdf, PyYAML, pytest

---

## File Map

| File | Responsibility |
|------|---------------|
| `config.py` | Load and expose `config.yaml` as a typed dict |
| `config.yaml` | User-editable settings (Ollama model, base URL, letter format) |
| `tools/web_tools.py` | LangChain tools: `http_fetch`, `html_parse`, `headless_browser` |
| `tools/pdf_tools.py` | LangChain tool: `pdf_reader` |
| `agents/job_fetcher.py` | Agent 1 — ReAct agent that picks a web tool and returns clean job text |
| `agents/job_analyzer.py` | Agent 2 — LLM call that extracts structured qualifications from job text |
| `agents/resume_parser.py` | Agent 3 — ReAct agent that reads the PDF and returns a candidate profile |
| `agents/cover_letter_writer.py` | Agent 4 — LLM call that writes the cover letter draft |
| `agents/cover_letter_critic.py` | Agent 5 — LLM call that refines the draft for quality |
| `main.py` | CLI entry point (`--job-url`, `--resume`) and pipeline orchestrator |
| `pytest.ini` | Sets `pythonpath = .` so test imports resolve correctly |
| `requirements.txt` | All dependencies |
| `CLAUDE.md` | Project documentation covering architecture, setup, and usage |

---

## Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `config.yaml`
- Create: `pytest.ini`
- Create: `agents/__init__.py`
- Create: `tools/__init__.py`
- Create: `tests/__init__.py`
- Create: `output/.gitkeep`

- [ ] **Step 1: Create `requirements.txt`**

```
langchain>=0.3.0
langchain-ollama>=0.2.0
langchain-community>=0.3.0
langchain-core>=0.3.0
requests>=2.31.0
beautifulsoup4>=4.12.0
playwright>=1.40.0
pypdf>=4.0.0
pyyaml>=6.0.1
pytest>=8.0.0
```

- [ ] **Step 2: Create `config.yaml`**

```yaml
ollama:
  model: "llama3"                    # placeholder — replace with your Ollama model name
  base_url: "http://localhost:11434" # placeholder — Ollama API base URL

cover_letter:
  format: "full"        # "full" (with header/sign-off) or "body_only" (paste-ready)
  default_resume: ""    # optional: set a default resume path to avoid --resume flag

output:
  directory: "output"
```

- [ ] **Step 3: Create `pytest.ini`**

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- [ ] **Step 4: Create package init files and output placeholder**

Create empty `agents/__init__.py`, `tools/__init__.py`, `tests/__init__.py`.
Create `output/.gitkeep` (empty file so the output directory is tracked by git).

- [ ] **Step 5: Install dependencies**

```bash
pip install -r requirements.txt
playwright install chromium
```

Expected: all packages install without errors.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt config.yaml pytest.ini agents/__init__.py tools/__init__.py tests/__init__.py output/.gitkeep
git commit -m "chore: project scaffold with dependencies and config"
```

---

## Task 2: Config Loader

**Files:**
- Create: `config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
from unittest.mock import patch, mock_open
from config import load_config

SAMPLE_CONFIG = """
ollama:
  model: "llama3"
  base_url: "http://localhost:11434"
cover_letter:
  format: "full"
  default_resume: ""
output:
  directory: "output"
"""

def test_load_config_returns_ollama_settings():
    with patch("builtins.open", mock_open(read_data=SAMPLE_CONFIG)):
        config = load_config()
    assert config["ollama"]["model"] == "llama3"
    assert config["ollama"]["base_url"] == "http://localhost:11434"

def test_load_config_returns_cover_letter_settings():
    with patch("builtins.open", mock_open(read_data=SAMPLE_CONFIG)):
        config = load_config()
    assert config["cover_letter"]["format"] == "full"
    assert config["cover_letter"]["default_resume"] == ""

def test_load_config_returns_output_settings():
    with patch("builtins.open", mock_open(read_data=SAMPLE_CONFIG)):
        config = load_config()
    assert config["output"]["directory"] == "output"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 3: Write minimal implementation**

Create `config.py`:

```python
import yaml
from pathlib import Path


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add config.py tests/test_config.py
git commit -m "feat: add config loader"
```

---

## Task 3: Web Tools

**Files:**
- Create: `tools/web_tools.py`
- Create: `tests/test_web_tools.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_web_tools.py`:

```python
from unittest.mock import patch, MagicMock
from tools.web_tools import http_fetch, html_parse, headless_browser


def test_http_fetch_returns_raw_html():
    mock_response = MagicMock()
    mock_response.text = "<html><body>Senior Python Developer</body></html>"
    mock_response.raise_for_status = MagicMock()
    with patch("tools.web_tools.requests.get", return_value=mock_response) as mock_get:
        result = http_fetch.invoke({"url": "https://example.com/job"})
    mock_get.assert_called_once()
    assert "Senior Python Developer" in result


def test_html_parse_strips_nav_and_footer():
    html = """<html><body>
        <nav>Navigation Links</nav>
        <main><h1>Software Engineer</h1><p>Python required</p></main>
        <footer>Footer content</footer>
    </body></html>"""
    mock_response = MagicMock()
    mock_response.text = html
    mock_response.raise_for_status = MagicMock()
    with patch("tools.web_tools.requests.get", return_value=mock_response):
        result = html_parse.invoke({"url": "https://example.com/job"})
    assert "Software Engineer" in result
    assert "Navigation Links" not in result
    assert "Footer content" not in result


def test_headless_browser_returns_page_text():
    mock_page = MagicMock()
    mock_page.inner_text.return_value = "Senior Python Developer - 5 years experience"
    mock_browser = MagicMock()
    mock_browser.new_page.return_value = mock_page
    mock_p = MagicMock()
    mock_p.chromium.launch.return_value = mock_browser
    mock_cm = MagicMock()
    mock_cm.__enter__ = MagicMock(return_value=mock_p)
    mock_cm.__exit__ = MagicMock(return_value=False)
    with patch("tools.web_tools.sync_playwright", return_value=mock_cm):
        result = headless_browser.invoke({"url": "https://greenhouse.io/job/123"})
    assert "Senior Python Developer" in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_web_tools.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'tools'`

- [ ] **Step 3: Write minimal implementation**

Create `tools/web_tools.py`:

```python
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from langchain_core.tools import tool


@tool
def http_fetch(url: str) -> str:
    """Fetch raw HTML content from a URL using a simple HTTP GET request."""
    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response.text


@tool
def html_parse(url: str) -> str:
    """Fetch and parse HTML, stripping nav/footer/ads and returning main text."""
    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["nav", "footer", "header", "script", "style", "aside"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


@tool
def headless_browser(url: str) -> str:
    """Fetch page content using headless Chromium for JS-rendered pages (Greenhouse, Lever, Workday)."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle")
        content = page.inner_text("body")
        browser.close()
    return content
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_web_tools.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add tools/web_tools.py tests/test_web_tools.py
git commit -m "feat: add web tools (http_fetch, html_parse, headless_browser)"
```

---

## Task 4: PDF Tool

**Files:**
- Create: `tools/pdf_tools.py`
- Create: `tests/test_pdf_tools.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_pdf_tools.py`:

```python
from unittest.mock import patch, MagicMock
import pytest
from tools.pdf_tools import pdf_reader


def test_pdf_reader_extracts_text(tmp_path):
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "John Doe\nSoftware Engineer\n5 years Python"
    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]
    fake_pdf = tmp_path / "resume.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    with patch("tools.pdf_tools.PdfReader", return_value=mock_reader):
        result = pdf_reader.invoke({"file_path": str(fake_pdf)})
    assert "John Doe" in result
    assert "Software Engineer" in result


def test_pdf_reader_raises_for_missing_file():
    with pytest.raises(FileNotFoundError, match="Resume file not found"):
        pdf_reader.invoke({"file_path": "/nonexistent/path/resume.pdf"})


def test_pdf_reader_concatenates_multiple_pages(tmp_path):
    page1 = MagicMock()
    page1.extract_text.return_value = "Page one content"
    page2 = MagicMock()
    page2.extract_text.return_value = "Page two content"
    mock_reader = MagicMock()
    mock_reader.pages = [page1, page2]
    fake_pdf = tmp_path / "resume.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    with patch("tools.pdf_tools.PdfReader", return_value=mock_reader):
        result = pdf_reader.invoke({"file_path": str(fake_pdf)})
    assert "Page one content" in result
    assert "Page two content" in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_pdf_tools.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'tools.pdf_tools'`

- [ ] **Step 3: Write minimal implementation**

Create `tools/pdf_tools.py`:

```python
from pathlib import Path
from pypdf import PdfReader
from langchain_core.tools import tool


@tool
def pdf_reader(file_path: str) -> str:
    """Read and extract all text from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    reader = PdfReader(str(path))
    pages_text = [page.extract_text() for page in reader.pages]
    return "\n".join(pages_text).strip()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_pdf_tools.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add tools/pdf_tools.py tests/test_pdf_tools.py
git commit -m "feat: add pdf_reader tool"
```

---

## Task 5: Job Fetcher Agent (Agent 1)

**Files:**
- Create: `agents/job_fetcher.py`
- Create: `tests/test_job_fetcher.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_job_fetcher.py`:

```python
from unittest.mock import patch, MagicMock
from agents.job_fetcher import run_job_fetcher


def test_run_job_fetcher_returns_job_text():
    mock_llm = MagicMock()
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {"output": "Python Developer - 3 years required"}
    with patch("agents.job_fetcher.create_react_agent", return_value=MagicMock()), \
         patch("agents.job_fetcher.AgentExecutor", return_value=mock_executor):
        result = run_job_fetcher("https://example.com/job", mock_llm)
    assert result == "Python Developer - 3 years required"


def test_run_job_fetcher_passes_url_in_input():
    mock_llm = MagicMock()
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {"output": "job text"}
    with patch("agents.job_fetcher.create_react_agent", return_value=MagicMock()), \
         patch("agents.job_fetcher.AgentExecutor", return_value=mock_executor):
        run_job_fetcher("https://greenhouse.io/job/456", mock_llm)
    call_input = mock_executor.invoke.call_args[0][0]
    assert "https://greenhouse.io/job/456" in call_input["input"]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_job_fetcher.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'agents.job_fetcher'`

- [ ] **Step 3: Write minimal implementation**

Create `agents/job_fetcher.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_job_fetcher.py -v
```

Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add agents/job_fetcher.py tests/test_job_fetcher.py
git commit -m "feat: add job fetcher agent (Agent 1)"
```

---

## Task 6: Job Analyzer Agent (Agent 2)

**Files:**
- Create: `agents/job_analyzer.py`
- Create: `tests/test_job_analyzer.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_job_analyzer.py`:

```python
from unittest.mock import MagicMock
from agents.job_analyzer import run_job_analyzer


def test_run_job_analyzer_passes_job_description_to_llm():
    mock_response = MagicMock()
    mock_response.content = "REQUIRED QUALIFICATIONS:\n- Python 3 years"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    run_job_analyzer("We need a Python developer with 3 years experience", mock_llm)
    mock_llm.invoke.assert_called_once()
    messages = mock_llm.invoke.call_args[0][0]
    assert any("Python developer with 3 years" in str(m.content) for m in messages)


def test_run_job_analyzer_returns_llm_content():
    mock_response = MagicMock()
    mock_response.content = "REQUIRED QUALIFICATIONS:\n- Python\nPREFERRED QUALIFICATIONS:\n- Docker"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    result = run_job_analyzer("job description text", mock_llm)
    assert result == "REQUIRED QUALIFICATIONS:\n- Python\nPREFERRED QUALIFICATIONS:\n- Docker"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_job_analyzer.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'agents.job_analyzer'`

- [ ] **Step 3: Write minimal implementation**

Create `agents/job_analyzer.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_job_analyzer.py -v
```

Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add agents/job_analyzer.py tests/test_job_analyzer.py
git commit -m "feat: add job analyzer agent (Agent 2)"
```

---

## Task 7: Resume Parser Agent (Agent 3)

**Files:**
- Create: `agents/resume_parser.py`
- Create: `tests/test_resume_parser.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_resume_parser.py`:

```python
from unittest.mock import patch, MagicMock
from agents.resume_parser import run_resume_parser


def test_run_resume_parser_returns_candidate_profile():
    mock_llm = MagicMock()
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {
        "output": "SKILLS:\n- Python\nEXPERIENCE:\n- Engineer at Acme (2 years)"
    }
    with patch("agents.resume_parser.create_react_agent", return_value=MagicMock()), \
         patch("agents.resume_parser.AgentExecutor", return_value=mock_executor):
        result = run_resume_parser("resume.pdf", mock_llm)
    assert "SKILLS" in result
    assert "EXPERIENCE" in result


def test_run_resume_parser_passes_path_in_input():
    mock_llm = MagicMock()
    mock_executor = MagicMock()
    mock_executor.invoke.return_value = {"output": "candidate profile"}
    with patch("agents.resume_parser.create_react_agent", return_value=MagicMock()), \
         patch("agents.resume_parser.AgentExecutor", return_value=mock_executor):
        run_resume_parser("/home/user/my_resume.pdf", mock_llm)
    call_input = mock_executor.invoke.call_args[0][0]
    assert "/home/user/my_resume.pdf" in call_input["input"]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_resume_parser.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'agents.resume_parser'`

- [ ] **Step 3: Write minimal implementation**

Create `agents/resume_parser.py`:

```python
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

Return the candidate profile in exactly this format:

SKILLS:
- [technical and soft skills]

EXPERIENCE:
- [Role at Company (Duration): key achievement or responsibility]

KEY ACHIEVEMENTS:
- [notable accomplishments worth featuring in a cover letter]

Question: {input}
Thought:{agent_scratchpad}""")


def run_resume_parser(resume_path: str, llm: ChatOllama) -> str:
    tools = [pdf_reader]
    agent = create_react_agent(llm, tools, _PROMPT)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    result = executor.invoke({"input": f"Read and analyze the resume at: {resume_path}"})
    return result["output"]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_resume_parser.py -v
```

Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add agents/resume_parser.py tests/test_resume_parser.py
git commit -m "feat: add resume parser agent (Agent 3)"
```

---

## Task 8: Cover Letter Writer Agent (Agent 4)

**Files:**
- Create: `agents/cover_letter_writer.py`
- Create: `tests/test_cover_letter_writer.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cover_letter_writer.py`:

```python
from unittest.mock import MagicMock
from agents.cover_letter_writer import run_cover_letter_writer


def test_run_cover_letter_writer_returns_llm_content():
    mock_response = MagicMock()
    mock_response.content = "Dear Hiring Manager,\n\nParagraph 1.\n\nParagraph 2.\n\nParagraph 3.\n\nSincerely,\nJohn"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    result = run_cover_letter_writer("Job Analysis", "Candidate Profile", "full", mock_llm)
    assert result == mock_response.content


def test_run_cover_letter_writer_full_format_includes_header_instruction():
    mock_response = MagicMock()
    mock_response.content = "letter"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    run_cover_letter_writer("Job Analysis", "Candidate Profile", "full", mock_llm)
    messages = mock_llm.invoke.call_args[0][0]
    combined = " ".join(str(m.content) for m in messages)
    assert "header" in combined.lower() or "sign-off" in combined.lower()


def test_run_cover_letter_writer_body_only_includes_paste_instruction():
    mock_response = MagicMock()
    mock_response.content = "letter"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    run_cover_letter_writer("Job Analysis", "Candidate Profile", "body_only", mock_llm)
    messages = mock_llm.invoke.call_args[0][0]
    combined = " ".join(str(m.content) for m in messages)
    assert "paste" in combined.lower() or "body paragraphs" in combined.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cover_letter_writer.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'agents.cover_letter_writer'`

- [ ] **Step 3: Write minimal implementation**

Create `agents/cover_letter_writer.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_cover_letter_writer.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add agents/cover_letter_writer.py tests/test_cover_letter_writer.py
git commit -m "feat: add cover letter writer agent (Agent 4)"
```

---

## Task 9: Cover Letter Critic Agent (Agent 5)

**Files:**
- Create: `agents/cover_letter_critic.py`
- Create: `tests/test_cover_letter_critic.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cover_letter_critic.py`:

```python
from unittest.mock import MagicMock
from agents.cover_letter_critic import run_cover_letter_critic


def test_run_cover_letter_critic_returns_refined_letter():
    mock_response = MagicMock()
    mock_response.content = "Refined and polished cover letter."
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    result = run_cover_letter_critic("Draft letter", "Job Analysis", mock_llm)
    assert result == "Refined and polished cover letter."


def test_run_cover_letter_critic_passes_both_draft_and_job_analysis():
    mock_response = MagicMock()
    mock_response.content = "refined"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response
    run_cover_letter_critic("My draft letter", "Job requires Python and Docker", mock_llm)
    messages = mock_llm.invoke.call_args[0][0]
    combined = " ".join(str(m.content) for m in messages)
    assert "My draft letter" in combined
    assert "Job requires Python and Docker" in combined
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cover_letter_critic.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'agents.cover_letter_critic'`

- [ ] **Step 3: Write minimal implementation**

Create `agents/cover_letter_critic.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_cover_letter_critic.py -v
```

Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add agents/cover_letter_critic.py tests/test_cover_letter_critic.py
git commit -m "feat: add cover letter critic agent (Agent 5)"
```

---

## Task 10: Pipeline Orchestrator + CLI

**Files:**
- Create: `main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_main.py`:

```python
from unittest.mock import patch, MagicMock
from pathlib import Path
import pytest
from main import build_output_path, run_pipeline


def test_build_output_path_returns_txt_file(tmp_path):
    path = build_output_path(str(tmp_path))
    assert path.suffix == ".txt"
    assert path.name.startswith("cover_letter_")
    assert path.parent == tmp_path


def test_build_output_path_avoids_name_collision(tmp_path):
    path1 = build_output_path(str(tmp_path))
    path1.touch()
    path2 = build_output_path(str(tmp_path))
    assert path1 != path2
    assert "_2" in path2.name


def test_run_pipeline_calls_all_five_agents(tmp_path):
    config = {
        "ollama": {"model": "llama3", "base_url": "http://localhost:11434"},
        "cover_letter": {"format": "full", "default_resume": ""},
        "output": {"directory": str(tmp_path)},
    }
    with patch("main.load_config", return_value=config), \
         patch("main.ChatOllama"), \
         patch("main.run_job_fetcher", return_value="job desc") as m1, \
         patch("main.run_job_analyzer", return_value="job analysis") as m2, \
         patch("main.run_resume_parser", return_value="candidate profile") as m3, \
         patch("main.run_cover_letter_writer", return_value="draft") as m4, \
         patch("main.run_cover_letter_critic", return_value="final letter") as m5:
        run_pipeline("https://example.com/job", "resume.pdf")
    m1.assert_called_once()
    m2.assert_called_once()
    m3.assert_called_once()
    m4.assert_called_once()
    m5.assert_called_once()


def test_run_pipeline_saves_final_letter_to_disk(tmp_path):
    config = {
        "ollama": {"model": "llama3", "base_url": "http://localhost:11434"},
        "cover_letter": {"format": "full", "default_resume": ""},
        "output": {"directory": str(tmp_path)},
    }
    with patch("main.load_config", return_value=config), \
         patch("main.ChatOllama"), \
         patch("main.run_job_fetcher", return_value="job desc"), \
         patch("main.run_job_analyzer", return_value="job analysis"), \
         patch("main.run_resume_parser", return_value="candidate profile"), \
         patch("main.run_cover_letter_writer", return_value="draft"), \
         patch("main.run_cover_letter_critic", return_value="This is the final letter"):
        run_pipeline("https://example.com/job", "resume.pdf")
    output_files = list(tmp_path.glob("cover_letter_*.txt"))
    assert len(output_files) == 1
    assert output_files[0].read_text(encoding="utf-8") == "This is the final letter"


def test_main_exits_when_no_resume_and_no_default():
    config = {
        "ollama": {"model": "llama3", "base_url": "http://localhost:11434"},
        "cover_letter": {"format": "full", "default_resume": ""},
        "output": {"directory": "output"},
    }
    with patch("main.load_config", return_value=config), \
         patch("sys.argv", ["main.py", "--job-url", "https://example.com/job"]), \
         pytest.raises(SystemExit) as exc_info:
        from main import main
        main()
    assert exc_info.value.code == 1
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_main.py -v
```

Expected: `FAILED` — `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Write minimal implementation**

Create `main.py`:

```python
import argparse
import sys
from datetime import date
from pathlib import Path

from langchain_ollama import ChatOllama

from agents.cover_letter_critic import run_cover_letter_critic
from agents.cover_letter_writer import run_cover_letter_writer
from agents.job_analyzer import run_job_analyzer
from agents.job_fetcher import run_job_fetcher
from agents.resume_parser import run_resume_parser
from config import load_config


def build_output_path(output_dir: str) -> Path:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    path = base / f"cover_letter_{today}.txt"
    counter = 2
    while path.exists():
        path = base / f"cover_letter_{today}_{counter}.txt"
        counter += 1
    return path


def run_pipeline(job_url: str, resume_path: str) -> None:
    config = load_config()
    llm = ChatOllama(
        model=config["ollama"]["model"],
        base_url=config["ollama"]["base_url"],
    )
    letter_format = config["cover_letter"]["format"]
    output_dir = config["output"]["directory"]

    print("Step 1/5: Fetching job description...")
    job_description = run_job_fetcher(job_url, llm)

    print("Step 2/5: Analyzing job requirements...")
    job_analysis = run_job_analyzer(job_description, llm)

    print("Step 3/5: Parsing resume...")
    candidate_profile = run_resume_parser(resume_path, llm)

    print("Step 4/5: Writing cover letter draft...")
    draft = run_cover_letter_writer(job_analysis, candidate_profile, letter_format, llm)

    print("Step 5/5: Refining cover letter...")
    final = run_cover_letter_critic(draft, job_analysis, llm)

    output_path = build_output_path(output_dir)
    output_path.write_text(final, encoding="utf-8")
    print(f"\nCover letter saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a targeted cover letter from a job URL and PDF resume."
    )
    parser.add_argument("--job-url", required=True, help="URL of the job posting")
    parser.add_argument("--resume", required=False, help="Path to resume PDF")
    args = parser.parse_args()

    config = load_config()
    resume_path = args.resume or config["cover_letter"].get("default_resume", "")

    if not resume_path:
        print("Error: --resume is required (or set cover_letter.default_resume in config.yaml)")
        sys.exit(1)

    run_pipeline(args.job_url, resume_path)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_main.py -v
```

Expected: 5 PASSED

- [ ] **Step 5: Run the full test suite**

```bash
pytest -v
```

Expected: all tests pass (17 PASSED total across all test files)

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add pipeline orchestrator and CLI entry point"
```

---

## Task 11: CLAUDE.md

**Files:**
- Create: `CLAUDE.md`

- [ ] **Step 1: Create `CLAUDE.md`**

```markdown
# Cover Letter Generator

A Python CLI app that generates targeted, professional cover letters using a 5-agent LangChain pipeline backed by a locally running Ollama model.

## Usage

\`\`\`bash
python main.py --job-url "https://company.com/jobs/123" --resume "path/to/resume.pdf"
\`\`\`

Both flags required unless `cover_letter.default_resume` is set in `config.yaml`.
Output is saved to `output/cover_letter_YYYY-MM-DD.txt`.

## Setup

\`\`\`bash
pip install -r requirements.txt
playwright install chromium
\`\`\`

Edit `config.yaml` to set your Ollama model name and base URL before running.

## Configuration (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `ollama.model` | `"llama3"` | Ollama model name (e.g. `mistral`, `qwen2.5`) |
| `ollama.base_url` | `"http://localhost:11434"` | Ollama API base URL |
| `cover_letter.format` | `"full"` | `"full"` = header + sign-off; `"body_only"` = paste-ready paragraphs |
| `cover_letter.default_resume` | `""` | Optional default resume path |
| `output.directory` | `"output"` | Directory where `.txt` files are saved |

## Architecture

Sequential 5-agent pipeline. Each agent has one responsibility:

| Agent | Type | Role |
|-------|------|------|
| Job Fetcher | ReAct (tools) | Fetches job description from URL, picks web tool automatically |
| Job Analyzer | LLM call | Extracts required/preferred qualifications and role context |
| Resume Parser | ReAct (tools) | Reads PDF resume and builds candidate profile |
| Cover Letter Writer | LLM call | Writes 3-paragraph draft targeting the job |
| Cover Letter Critic | LLM call | Refines for conciseness, relevance, human tone, register |

## Web Fetching Tools

The Job Fetcher agent picks automatically:

| Tool | When used |
|------|-----------|
| `html_parse` | Default — most company career pages |
| `headless_browser` | JS-rendered boards: Greenhouse, Lever, Workday, LinkedIn |
| `http_fetch` | Fallback for very simple static pages |

## Project Structure

\`\`\`
coverLetterGenerator/
├── main.py                        # CLI entry point + pipeline orchestrator
├── config.py                      # Config loader
├── config.yaml                    # User settings (model, format, paths)
├── agents/
│   ├── job_fetcher.py             # Agent 1
│   ├── job_analyzer.py            # Agent 2
│   ├── resume_parser.py           # Agent 3
│   ├── cover_letter_writer.py     # Agent 4
│   └── cover_letter_critic.py    # Agent 5
├── tools/
│   ├── web_tools.py               # http_fetch, html_parse, headless_browser
│   └── pdf_tools.py               # pdf_reader
├── output/                        # Generated cover letters
├── tests/                         # Unit tests (pytest)
├── docs/superpowers/
│   ├── specs/                     # Design spec
│   └── plans/                     # Implementation plan
└── requirements.txt
\`\`\`

## Testing

\`\`\`bash
pytest -v
\`\`\`

All tests use mocks — no Ollama instance or real URLs required to run the test suite.

## Dependencies

- `langchain` + `langchain-ollama` + `langchain-core` — agent framework and Ollama integration
- `requests` + `beautifulsoup4` — static page fetching and HTML parsing
- `playwright` — headless Chromium for JS-rendered job boards
- `pypdf` — PDF text extraction
- `pyyaml` — config file parsing
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: add CLAUDE.md with architecture, setup, and usage"
```

---

## Final Verification

- [ ] Run the full test suite one last time:

```bash
pytest -v
```

Expected output: 17 PASSED, 0 failed

- [ ] Verify the CLI help text works:

```bash
python main.py --help
```

Expected: prints usage with `--job-url` and `--resume` flags described.
