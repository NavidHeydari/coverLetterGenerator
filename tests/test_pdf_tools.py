from unittest.mock import patch, MagicMock
import pytest
from tools.pdf_tools import pdf_reader


def test_pdf_reader_extracts_text(tmp_path):
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "John Doe\nSoftware Engineer\n5 years Python"
    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]
    fake_pdf = tmp_path / "resume.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    with patch("tools.pdf_tools.PdfReader", return_value=mock_reader):
        result = pdf_reader.invoke({"file_path": str(fake_pdf)})
    assert "John Doe" in result
    assert "Software Engineer" in result


def test_pdf_reader_raises_for_missing_file():
    with pytest.raises(FileNotFoundError, match="Resume file not found"):
        pdf_reader.invoke({"file_path": "/nonexistent/path/resume.pdf"})


def test_pdf_reader_concatenates_multiple_pages(tmp_path):
    page1 = MagicMock()
    page1.extract_text.return_value = "Page one content"
    page2 = MagicMock()
    page2.extract_text.return_value = "Page two content"
    mock_reader = MagicMock()
    mock_reader.pages = [page1, page2]
    fake_pdf = tmp_path / "resume.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")
    with patch("tools.pdf_tools.PdfReader", return_value=mock_reader):
        result = pdf_reader.invoke({"file_path": str(fake_pdf)})
    assert "Page one content" in result
    assert "Page two content" in result
