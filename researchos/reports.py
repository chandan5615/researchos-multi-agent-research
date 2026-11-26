"""Download helpers for Markdown and dependency-free PDF reports."""

from __future__ import annotations

import re
import textwrap


def _markdown_lines(markdown: str) -> list[str]:
    lines = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line or line == "---":
            lines.append("")
            continue
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
        line = line.replace("**", "").replace("`", "").replace("_", "")
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^>\s*", "  ", line)
        line = re.sub(r"^-\s*", "• ", line)
        indent = len(line) - len(line.lstrip())
        wrapped = textwrap.wrap(line.strip(), width=92, break_long_words=True, break_on_hyphens=False) or [""]
        lines.extend([(" " * indent) + part for part in wrapped])
    return lines or ["No report content is available."]


def make_pdf(markdown: str) -> bytes:
    """Create a small, paginated PDF with built-in Helvetica and WinAnsi text."""
    lines = _markdown_lines(markdown)
    chunks = [lines[index:index + 52] for index in range(0, len(lines), 52)]
    if not chunks:
        chunks = [["No report content is available."]]
    objects: list[bytes] = []
    page_ids = [4 + 2 * index for index in range(len(chunks))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{' '.join(f'{page_id} 0 R' for page_id in page_ids)}] /Count {len(chunks)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for page_index, page_lines in enumerate(chunks, start=1):
        page_id = 4 + (page_index - 1) * 2
        content_id = page_id + 1
        content = [b"BT", b"/F1 10 Tf", b"50 744 Td"]
        for line in page_lines:
            encoded = line.encode("cp1252", "replace")
            escaped = encoded.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
            content.append(b"(" + escaped + b") Tj")
            content.append(b"0 -13 Td")
        content.append(f"/F1 8 Tf\n0 -8 Td\n(ResearchOS report - page {page_index}) Tj".encode())
        content.append(b"ET")
        stream = b"\n".join(content)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")

    output = bytearray(b"%PDF-1.4\n% ResearchOS\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode())
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(output)
