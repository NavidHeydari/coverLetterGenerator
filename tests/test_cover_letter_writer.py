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
