"""Search fixed, approved scholarly metadata APIs. No arbitrary URL fetching."""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"
CROSSREF_ENDPOINT = "https://api.crossref.org/works"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ResearchOS/0.1 (evidence-first research workspace)"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = response.read(3_000_001)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("The scholarly source could not be reached.") from exc
    if len(data) > 3_000_000:
        raise RuntimeError("The scholarly source response was too large.")
    return data


def _plain_text(value: str) -> str:
    value = re.sub(r"<[^>]*>", " ", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def search_arxiv(query: str, rows: int = 6) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"search_query": f"all:{query}", "start": 0, "max_results": rows, "sortBy": "relevance", "sortOrder": "descending"})
    root = ET.fromstring(_fetch(f"{ARXIV_ENDPOINT}?{params}"))
    papers = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        identifier = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS)).strip()
        match = re.search(r"/abs/([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?|[a-z-]+/[0-9]{7}(?:v[0-9]+)?)$", identifier)
        if not match:
            continue
        arxiv_id = match.group(1)
        title = _plain_text(entry.findtext("atom:title", default="", namespaces=ARXIV_NS))
        abstract = _plain_text(entry.findtext("atom:summary", default="", namespaces=ARXIV_NS))
        authors = [name.text or "" for name in entry.findall("atom:author/atom:name", ARXIV_NS)]
        published = entry.findtext("atom:published", default="", namespaces=ARXIV_NS)[:10]
        if not title or not abstract:
            continue
        papers.append({
            "provider": "arXiv",
            "external_id": arxiv_id,
            "title": title,
            "authors": authors[:8],
            "year": published[:4],
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "evidence_text": abstract,
            "page": None,
            "source_type": "scholarly abstract",
        })
    return papers


def search_crossref(query: str, rows: int = 6) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"query.bibliographic": query, "rows": rows})
    payload = _fetch(f"{CROSSREF_ENDPOINT}?{params}")
    import json
    message = json.loads(payload).get("message", {})
    papers = []
    for item in message.get("items", []):
        doi = str(item.get("DOI", "")).strip().lower()
        title = _plain_text((item.get("title") or [""])[0])
        abstract = _plain_text(item.get("abstract") or "")
        if not doi or not title or not abstract or len(doi) > 200:
            continue
        authors = []
        for author in item.get("author", [])[:8]:
            name = " ".join(part for part in (author.get("given"), author.get("family")) if part)
            if name:
                authors.append(name)
        date_parts = (item.get("published", {}).get("date-parts") or [[]])[0]
        year = str(date_parts[0]) if date_parts else ""
        doi_path = urllib.parse.quote(doi, safe="/")
        papers.append({
            "provider": "Crossref",
            "external_id": doi,
            "title": title,
            "authors": authors,
            "year": year,
            "url": f"https://doi.org/{doi_path}",
            "evidence_text": abstract,
            "page": None,
            "source_type": "scholarly abstract",
        })
    return papers


def search_approved_sources(question: str, tasks: list[str], approved: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Search only arXiv and Crossref, using a bounded set of focused queries."""
    allowed = {name for name in approved if name in {"arxiv", "crossref"}}
    queries = list(dict.fromkeys([question, *tasks[:3]]))
    found: dict[tuple[str, str], dict[str, Any]] = {}
    warnings = []
    for provider in ("arxiv", "crossref"):
        if provider not in allowed:
            continue
        search = search_arxiv if provider == "arxiv" else search_crossref
        for query in queries:
            try:
                for item in search(query):
                    found[(provider, item["external_id"])] = item
            except (RuntimeError, ET.ParseError, ValueError) as exc:
                warnings.append(f"{provider}: {exc}")
    ordered = list(found.values())
    return ordered[:36], warnings
