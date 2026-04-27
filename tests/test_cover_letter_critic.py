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
