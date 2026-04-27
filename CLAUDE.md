# Cover Letter Generator

A Python CLI app that generates targeted, professional cover letters using a 5-agent LangChain pipeline backed by a locally running Ollama model.

## Usage

```bash
python main.py --job-url "https://company.com/jobs/123" --resume "path/to/resume.pdf"
```

Both flags required unless `cover_letter.default_resume` is set in `config.yaml`.
Output is saved to `output/cover_letter_YYYY-MM-DD.txt`.

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
```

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

```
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
```

## Testing

```bash
pytest -v
```

All tests use mocks — no Ollama instance or real URLs required to run the test suite.

## Dependencies

- `langchain` + `langchain-ollama` + `langchain-core` — agent framework and Ollama integration
- `requests` + `beautifulsoup4` — static page fetching and HTML parsing
- `playwright` — headless Chromium for JS-rendered job boards
- `pypdf` — PDF text extraction
- `pyyaml` — config file parsing
