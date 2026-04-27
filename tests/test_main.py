from unittest.mock import patch, ANY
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
    m4.assert_called_once_with("job analysis", "candidate profile", "full", ANY)
    m5.assert_called_once_with("draft", "job analysis", ANY)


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
