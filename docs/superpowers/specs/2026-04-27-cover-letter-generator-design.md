# Cover Letter Generator — Design Spec
**Date:** 2026-04-27
**Status:** Approved

---

## Overview

A Python CLI application that generates targeted, professional cover letters by orchestrating a sequential multi-agent pipeline. Each agent is a LangChain ReAct agent backed by a locally running Ollama model. The pipeline fetches a job description from a URL, analyzes it, parses the candidate's resume, writes a cover letter, and refines it for quality and human-like tone.

---

## CLI Interface

```bash
python main.py --job-url "https://company.com/jobs/123" --resume "resume.pdf"
```

- `--job-url` (required): URL of the job posting
- `--resume` (required at runtime, or set as default in `config.yaml`): path to the candidate's PDF resume

Output is saved to `output/cover_letter_YYYY-MM-DD.txt`.

---

## Architecture

Sequential 5-agent pipeline. Each agent runs a LangChain ReAct loop with `ChatOllama`. Agents pass structured data forward through the pipeline; no agent calls back to a previous one.

```
CLI Entry Point
     │
     ▼
[Agent 1: Job Fetcher]
  Tools: http_fetch, html_parse, headless_browser
  Output: clean job description text
     │
     ▼
[Agent 2: Job Analyzer]
  No tools — pure reasoning
  Output: structured qualifications (required, preferred, role context)
     │
     ▼
[Agent 3: Resume Parser]
  Tools: pdf_reader
  Output: structured candidate profile (skills, experience, achievements)
     │
     ▼
[Agent 4: Cover Letter Writer]
  No tools — pure reasoning
  Output: raw cover letter draft
     │
     ▼
[Agent 5: Cover Letter Critic]
  No tools — reviews for tone, conciseness, human quality
  Output: final polished cover letter
     │
     ▼
File Writer → output/cover_letter_YYYY-MM-DD.txt
```

---

## Agents

### Agent 1 — Job Fetcher
Responsible for retrieving the job description content from the provided URL. Has three tools and autonomously selects the appropriate one:

- `http_fetch(url)` — plain `requests.get`, suitable for simple static HTML pages
- `html_parse(url)` — `requests` + `BeautifulSoup`, strips navigation/footer/ads and extracts main content; suitable for most company career pages
- `headless_browser(url)` — Playwright (headless Chromium), for JavaScript-rendered job boards (Greenhouse, Lever, Workday, LinkedIn)

System prompt instructs the agent to start with the simplest tool, escalate if content is empty or appears incomplete, and return only the job description text with no surrounding boilerplate.

### Agent 2 — Job Analyzer
Pure reasoning agent. Receives the raw job description text and returns a structured breakdown:
- **Required qualifications:** hard skills, years of experience, must-have criteria
- **Preferred qualifications:** nice-to-haves, bonus skills
- **Role context:** company tone, seniority level, domain/industry

### Agent 3 — Resume Parser
One tool: `pdf_reader(path)` using `pypdf`. Extracts raw text from the PDF, then the LLM builds a structured candidate profile:
- Skills inventory
- Experience highlights (roles, durations, impact)
- Key achievements worth featuring in the cover letter

### Agent 4 — Cover Letter Writer
Receives job analysis + candidate profile. Writes a targeted cover letter. System prompt enforces:
- No generic openers ("I am writing to apply for...")
- No corporate buzzwords
- Active voice throughout
- Maximum 3 paragraphs
- Natural, human writing register

Respects `cover_letter.format` from config: `full` (name/contact header, date, hiring manager block, body, sign-off) or `body_only` (body paragraphs only, for pasting into online forms).

### Agent 5 — Cover Letter Critic
Reviews the draft against 4 criteria and returns the final revised letter:
1. **Conciseness** — no padding or filler sentences
2. **Relevance** — directly addresses the job's key qualifications
3. **Human tone** — reads as naturally written, not AI-generated
4. **Professional register** — appropriate formality without being stiff

---

## Tools

### `tools/web_tools.py`
| Tool | Implementation | When used |
|------|---------------|-----------|
| `http_fetch` | `requests.get` | Static HTML, simple pages |
| `html_parse` | `requests` + `BeautifulSoup` | Content-heavy pages with nav/footer noise |
| `headless_browser` | Playwright (async, headless Chromium) | JS-rendered job boards |

### `tools/pdf_tools.py`
| Tool | Implementation | When used |
|------|---------------|-----------|
| `pdf_reader` | `pypdf` | Always — reads candidate resume |

---

## Configuration

`config.yaml` (user-editable):

```yaml
ollama:
  model: "llama3"                    # placeholder — replace with your Ollama model name
  base_url: "http://localhost:11434" # placeholder — Ollama API base URL

cover_letter:
  format: "full"        # "full" (with headers/sign-off) or "body_only" (paste-ready)
  default_resume: ""    # optional: set a default resume path

output:
  directory: "output"
```

---

## Project Structure

```
coverLetterGenerator/
├── main.py                        # CLI entry point, pipeline orchestrator
├── config.yaml                    # User-editable config
├── agents/
│   ├── job_fetcher.py             # Agent 1: fetches job description
│   ├── job_analyzer.py            # Agent 2: extracts qualifications
│   ├── resume_parser.py           # Agent 3: parses PDF resume
│   ├── cover_letter_writer.py     # Agent 4: writes cover letter draft
│   └── cover_letter_critic.py    # Agent 5: refines for quality
├── tools/
│   ├── web_tools.py               # http_fetch, html_parse, headless_browser
│   └── pdf_tools.py               # pdf_reader
├── output/                        # Generated .txt cover letters
├── requirements.txt
└── CLAUDE.md
```

---

## Dependencies

```
langchain
langchain-ollama
langchain-community
requests
beautifulsoup4
playwright
pypdf
pyyaml
```

---

## Error Handling

- If all three web tools fail, the pipeline exits with a clear error message and suggests checking the URL or running Playwright in non-headless mode for debugging.
- If the PDF cannot be read, the pipeline exits with a file path error.
- If Ollama is unreachable, the pipeline exits with a connectivity error pointing to `config.yaml`'s `base_url`.

---

## Output

Cover letters are saved to `output/cover_letter_YYYY-MM-DD.txt`. If multiple are generated on the same day, a counter suffix is added: `cover_letter_2026-04-27_2.txt`.
