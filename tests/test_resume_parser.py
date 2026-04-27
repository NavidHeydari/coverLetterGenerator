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
