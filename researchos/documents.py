"""Safe text extraction and chunking for user-provided research files."""

from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import PurePosixPath
from typing import Any

MAX_DOCUMENT_CHARS = 2_500_000
MAX_DOCUMENT_PAGES = 500
CHUNK_CHARS = 1_100
CHUNK_OVERLAP = 180
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocumentError(ValueError):
    pass


def clean_filename(filename: str) -> str:
    name = re.split(r"[/\\]", filename or "")[-1].strip()
    name = re.sub(r"[^\w. ()-]+", "_", name, flags=re.UNICODE)
    return name[:180] or "research-document"


def extract_document(filename: str, data: bytes) -> dict[str, Any]:
    safe_name = clean_filename(filename)
    extension = PurePosixPath(safe_name).suffix.lower()
    if extension == ".pdf":
        pages = _extract_pdf(data)
        file_type, page_count = "PDF", len(pages)
    elif extension == ".docx":
        pages = _extract_docx(data)
        file_type, page_count = "Word document", None
    elif extension in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentError("Text files must use UTF-8 encoding.") from exc
        pages = [{"page": None, "text": text}]
        file_type, page_count = "Markdown" if extension == ".md" else "Text", None
    else:
        raise DocumentError("Supported files are PDF, DOCX, TXT, and Markdown.")

    total = sum(len(page["text"]) for page in pages)
    if total > MAX_DOCUMENT_CHARS:
        raise DocumentError("Extracted text is over the 2.5 million character limit.")
    if not any(page["text"].strip() for page in pages):
        raise DocumentError("No selectable text was found. Scanned PDFs need OCR before upload.")
    return {"filename": safe_name, "file_type": file_type, "page_count": page_count, "pages": pages}


def _extract_pdf(data: bytes) -> list[dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError("PDF upload requires pypdf. Install the project dependencies with pip install -r requirements.txt.") from exc
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise DocumentError("Password-protected PDFs are not supported.")
        if len(reader.pages) > MAX_DOCUMENT_PAGES:
            raise DocumentError(f"PDFs are limited to {MAX_DOCUMENT_PAGES} pages.")
        pages = []
        extracted_chars = 0
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            remaining = MAX_DOCUMENT_CHARS - extracted_chars
            pages.append({"page": index, "text": text[:remaining + 1]})
            extracted_chars += len(pages[-1]["text"])
            if extracted_chars > MAX_DOCUMENT_CHARS:
                raise DocumentError("Extracted text is over the 2.5 million character limit.")
        return pages
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("This PDF could not be read. Try exporting it as a text-based PDF.") from exc


def _extract_docx(data: bytes) -> list[dict[str, Any]]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCUMENT_CHARS * 4:
                raise DocumentError("The Word document contains too much XML text.")
            root = ET.fromstring(archive.read("word/document.xml"))
    except DocumentError:
        raise
    except (KeyError, zipfile.BadZipFile, ET.ParseError, OSError) as exc:
        raise DocumentError("This DOCX file could not be read.") from exc
    paragraphs = []
    for paragraph in root.iter(f"{WORD_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD_NS}t"))
        if text.strip():
            paragraphs.append(text.strip())
    return [{"page": None, "text": "\n\n".join(paragraphs)}]


def chunk_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks = []
    for document in documents:
        index = 0
        for page in document.get("pages", []):
            text = page.get("text", "")
            for start, end, block in _text_windows(text):
                if block.strip():
                    chunks.append({
                        "document_id": document["id"],
                        "source_key": f"document:{document['id']}",
                        "filename": document["filename"],
                        "page": page.get("page"),
                        "chunk_index": index,
                        "start": start,
                        "end": end,
                        "text": block.strip(),
                        "provider": "Uploaded document",
                        "title": document["filename"],
                        "url": None,
                        "source_type": document["file_type"],
                    })
                    index += 1
    return chunks


def _text_windows(text: str) -> list[tuple[int, int, str]]:
    text = text.strip()
    if not text:
        return []
    windows = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            split = text.rfind("\n", start + CHUNK_CHARS // 2, end)
            if split < 0:
                split = text.rfind(". ", start + CHUNK_CHARS // 2, end)
            if split > start:
                end = split + (1 if text[split] == "\n" else 2)
        windows.append((start, end, text[start:end]))
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return windows
