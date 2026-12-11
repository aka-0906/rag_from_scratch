from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str


def load_documents(folder: str) -> list[Document]:
    """Load .txt, .md and .pdf files from a folder (recursively)."""
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            continue
        if text.strip():
            docs.append(Document(text=text, source=path.name))
    return docs
