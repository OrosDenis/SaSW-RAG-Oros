from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def _chunk_text(text: str, chunk_size: int, overlap: int, base_metadata: dict[str, Any]) -> list[dict[str, Any]]:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1
        segment = text[start:end].strip()
        if segment:
            chunks.append({"text": segment, "metadata": dict(base_metadata)})
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_document(path: str | Path, chunk_size: int = 1100, overlap: int = 160) -> list[dict[str, Any]]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")

    sections: list[tuple[str, dict[str, Any]]] = []
    if suffix in {".txt", ".md"}:
        sections.append((file_path.read_text(encoding="utf-8", errors="replace"), {}))
    elif suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        for page_number, page in enumerate(reader.pages, start=1):
            content = page.extract_text() or ""
            if content.strip():
                sections.append((content, {"page": page_number}))
    elif suffix == ".docx":
        from docx import Document

        document = Document(str(file_path))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        table_lines = []
        for table in document.tables:
            for row in table.rows:
                table_lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        all_text = "\n\n".join(paragraphs + table_lines)
        sections.append((all_text, {}))

    result: list[dict[str, Any]] = []
    for content, metadata in sections:
        result.extend(_chunk_text(content, chunk_size, overlap, metadata))
    if not result:
        raise ValueError("No extractable text was found in this file.")
    return result
