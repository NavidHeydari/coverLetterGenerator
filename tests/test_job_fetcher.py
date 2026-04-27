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
