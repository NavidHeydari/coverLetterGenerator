# AI Agent Guide — coverLetterGenerator

Quick reference for AI agents working on this codebase. See [CLAUDE.md](CLAUDE.md) for project overview and architecture.

## Terminal & CLI Patterns

### Entry Point & Argument Parsing
- **File**: [main.py](main.py)
- **Parser**: `argparse.ArgumentParser` with 2 arguments:
  - `--job-url` (required) — full URL to job posting
  - `--resume` (optional) — path to PDF file; falls back to `config["cover_letter"]["default_resume"]`
- **Validation**: Print error to stdout + `sys.exit(1)` if resume missing
- **Usage hint**: Include in error messages for user clarity

```python
parser.add_argument("--job-url", required=True)
parser.add_argument("--resume", required=False)
```

### Terminal Output Convention
- **Progress**: Step-based output to stdout: `Step N/5: Description...` then final `Cover letter saved to: PATH`
- **Error messages**: Single-line errors printed to stdout with context
- **No logging module**: Use `print()` only; LangChain's `verbose=True` outputs to stderr for debugging

### File I/O Patterns
- **Collision handling**: Filenames auto-increment suffix if file exists:
  - `cover_letter_2026-04-28.txt` → `cover_letter_2026-04-28_2.txt` → `cover_letter_2026-04-28_3.txt`
  - Use `pathlib.Path` with counter loop; check `.exists()` before write
- **Encoding**: Always specify `encoding="utf-8"` when writing `.txt` files
- **Output dir**: Ensure `output/` directory exists before writing (create if missing)

```python
output_path = Path(f"output/cover_letter_{date}.txt")
counter = 1
while output_path.exists():
    output_path = Path(f"output/cover_letter_{date}_{counter}.txt")
    counter += 1
output_path.write_text(content, encoding="utf-8")
```

### Configuration Loading
- **File**: [config.py](config.py) → `load_config()`
- **Fallback chain**: YAML config → built-in defaults → explicit fallback checks in main
- **Pattern**: Load once at startup; pass config dict to agents as function parameter
- **Key paths**:
  - `ollama.base_url` — HTTP endpoint (default: `http://localhost:11434`)
  - `ollama.model` — model name string (affects LLM responses only)
  - `cover_letter.format` — `"full"` or `"body_only"`
  - `cover_letter.default_resume` — optional default resume path
  - `output.directory` — where to save `.txt` files

## Agent Orchestration

### Pipeline Pattern
- **Location**: `main()` function in [main.py](main.py)
- **Type**: Sequential 5-step pipeline; each agent takes previous output + config
- **Error handling**: No try/except wrapping; exceptions bubble up (LangChain's `handle_parsing_errors=True` in executors)
- **Chain pattern**: Pass string output from agent N to agent N+1
  ```python
  job_desc = run_job_fetcher(config, job_url)
  job_reqs = run_job_analyzer(config, job_desc)
  candidate = run_resume_parser(config, resume_path)
  draft = run_cover_letter_writer(config, job_reqs, candidate)
  final = run_cover_letter_critic(config, draft)
  ```

### Agent Types
- **ReAct agents** (Job Fetcher, Resume Parser): Use `AgentExecutor` with tools + LLM
  - Tools are LangChain `@tool` decorated functions
  - Executor auto-selects tools; agent reasons about inputs
  - Setup: `AgentExecutor.from_agent_and_tools(agent, tools, verbose=True, handle_parsing_errors=True)`
  
- **LLM-only agents** (Analyzer, Writer, Critic): Direct `llm.invoke(messages)` calls
  - Build message chain: `SystemMessage`, `HumanMessage`, etc.
  - Preferred for straightforward transformations (no tool use needed)
  - Pattern: `response = llm.invoke([SystemMessage(...), HumanMessage(...)])`

## Subprocess & External Communication

### Ollama API
- **Connection**: `ChatOllama(model="...", base_url="http://localhost:11434")`
- **Error handling**: Expect connection failures if Ollama not running; no retry logic
- **Pattern**: Instantiate LLM once in agent function, pass to executor or invoke directly

### HTTP Tools ([tools/web_tools.py](tools/web_tools.py))
- **`http_fetch(url)`**: `requests.get(url, timeout=10, headers={"User-Agent": "..."})`
  - Raises exception if timeout or status error; no fallback
- **`html_parse(html)`**: BeautifulSoup with `.decompose()` to remove nav/footer/script/style tags
  - Returns text content only
- **`headless_browser(url)`**: Playwright subprocess
  - `sync_playwright() → chromium.launch(headless=True) → page.goto(url) → page.content()`
  - Handles JS rendering; job fetcher auto-selects this for Greenhouse/Lever/Workday/LinkedIn

### PDF Tools ([tools/pdf_tools.py](tools/pdf_tools.py))
- **`pdf_reader(file_path)`**: PyPDF page extraction
- **Error**: Raises `FileNotFoundError` if path invalid; no fallback
- **Usage**: Resume parser passes this to ReAct agent; agent calls it when analyzing PDFs

## Testing Patterns

### Mocking Convention
- **Scope**: All subprocess/API calls mocked in tests (no real Ollama, Playwright, network)
- **Tools**: `unittest.mock.patch()`, `MagicMock()`, `pytest.TempDirectory` (for file I/O)
- **Pattern**:
  ```python
  @patch("requests.get")
  def test_fetch(mock_get):
      mock_get.return_value = MagicMock(text="<html>...")
      result = http_fetch("http://example.com")
  ```

- **Test files**: Match agent/tool modules:
  - `tests/test_main.py` — mocks all 5 agents
  - `tests/test_web_tools.py` — mocks requests + Playwright
  - `tests/test_pdf_tools.py` — mocks PyPDF
  - `tests/test_[agent_name].py` — mocks LLM + tools per agent

### Running Tests
```bash
pytest -v                    # Run all tests (fast; no external deps)
pytest tests/test_main.py -v # Run specific test file
```

## Development Workflows

### Adding a New Tool
1. **Define function** with `@tool` decorator and docstring (LangChain introspection reads it)
2. **Add to agent**: Pass in `tools=[...]` parameter to `AgentExecutor.from_agent_and_tools()`
3. **Test**: Mock the subprocess/API call, verify tool invocation with `.invoke()`
4. **Update docs**: Add tool description to [CLAUDE.md](CLAUDE.md) "Web Fetching Tools" section if public-facing

### Modifying Agent Prompt
- **LLM agents**: Update `SystemMessage(content="...")` in `run_[agent_name]()` function
- **ReAct agents**: Modify agent instructions in executor setup; LangChain passes to LLM for reasoning
- **Testing**: Mock LLM response; verify message structure with assertions on `llm.invoke()` call args

### Debugging Pipeline
- **Enable verbose output**: LangChain's `verbose=True` in `AgentExecutor` sends debug output to stderr
- **Check agent return values**: Each function returns string; print intermediates to stdout during dev
- **No signal handling**: Pipeline has no interrupt/recovery; fails on first agent error (consider adding try/except if needed)

## Key Gotchas & Conventions

| Pattern | Gotcha | Solution |
|---------|--------|----------|
| Resume path | `--resume` required; missing throws exit 1 | Always check config fallback first |
| File collision | Overwrite without warning if file exists (before suffix fix) | Check `.exists()` and increment counter |
| Ollama connection | No retry on connection failure | Start Ollama server before running; expect immediate failure if unavailable |
| Tool selection | Job fetcher auto-picks web tool based on heuristic (200 char threshold) | Document tool selection logic if agent reasoning changes |
| Error handling | No try/except in main pipeline | Exceptions from any agent bubble up; consider wrapping if robustness needed |
| Encoding | Default encoding varies by system | Always specify `encoding="utf-8"` explicitly |
| Config reload | Config loaded once at startup | Changes to config.yaml require process restart |

---

**Last updated**: 2026-04-28  
**Focus area**: Terminal/CLI and agent orchestration patterns  
**Related docs**: [CLAUDE.md](CLAUDE.md) (architecture), [docs/superpowers/specs/](docs/superpowers/specs/2026-04-27-cover-letter-generator-design.md) (design), [docs/superpowers/plans/](docs/superpowers/plans/2026-04-27-cover-letter-generator.md) (implementation)
