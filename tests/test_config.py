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
