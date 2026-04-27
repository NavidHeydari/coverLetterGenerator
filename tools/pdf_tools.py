from pathlib import Path
from pypdf import PdfReader
from langchain_core.tools import tool


@tool
def pdf_reader(file_path: str) -> str:
    """Read and extract all text from a PDF file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    reader = PdfReader(str(path))
    pages_text = [page.extract_text() for page in reader.pages]
    return "\n".join(pages_text).strip()
