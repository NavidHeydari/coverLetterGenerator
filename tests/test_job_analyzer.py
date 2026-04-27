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
