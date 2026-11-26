"""Bounded, evidence-first planner/research/document/check/writer pipeline."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Callable

from .llm import ModelError, complete_json
from .retrieval import retrieval_note, search_chunks
from .sources import search_approved_sources

StepCallback = Callable[[str, str, str], None]


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _plan(question: str, provider: str, config: dict[str, str]) -> tuple[list[str], str]:
    try:
        response = complete_json(
            provider,
            config,
            "You are the ResearchOS Planner. Break a technical research question into 3 to 5 focused, answerable subquestions. Return only JSON with a tasks array of strings. Do not state findings.",
            json.dumps({"question": question}, ensure_ascii=False),
        )
        tasks = [str(task).strip()[:400] for task in response.get("tasks", []) if isinstance(task, str) and task.strip()]
        if tasks:
            return tasks[:5], "LLM planner"
    except ModelError:
        pass
    return [
        f"Define the key concepts and scope of: {question}",
        f"Identify the methods and approaches used to study: {question}",
        f"Find evidence, limitations, and open questions about: {question}",
    ], "structured local planner"


def _evidence_pool(
    question: str,
    tasks: list[str],
    documents: list[dict[str, Any]],
    approved_sources: list[str],
    on_step: StepCallback,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], str]:
    on_step("Research Agent", "running", "Searching the selected scholarly catalogs for titles and abstracts.")
    papers, warnings = search_approved_sources(question, tasks, approved_sources)
    paper_chunks = []
    for paper in papers:
        paper_chunks.append({
            "source_key": f"{paper['provider']}:{paper['external_id']}",
            "text": paper["evidence_text"],
            **paper,
        })
    on_step("Research Agent", "complete", f"Found {len(papers)} scholarly abstracts from the selected catalogs.")

    on_step("Document Agent", "running", "Searching uploaded files for matching passages and page numbers.")
    from .documents import chunk_documents
    doc_chunks = chunk_documents(documents)
    candidates = [*paper_chunks, *doc_chunks]
    scored: dict[str, dict[str, Any]] = {}
    methods = set()
    for task in tasks[:5]:
        hits, method = search_chunks(task, candidates, limit=5)
        methods.add(method)
        for hit in hits:
            chunk = hit["chunk"]
            identity = f"{chunk['source_key']}:{chunk.get('page')}:{chunk.get('chunk_index', 0)}"
            previous = scored.get(identity)
            if previous is None or hit["score"] > previous["score"]:
                scored[identity] = hit
    ordered_hits = sorted(scored.values(), key=lambda item: item["score"], reverse=True)[:24]

    source_ids: dict[str, str] = {}
    evidence = []
    source_metadata = []
    for hit in ordered_hits:
        chunk = hit["chunk"]
        source_key = chunk["source_key"]
        if source_key not in source_ids:
            source_id = f"S{len(source_ids) + 1}"
            source_ids[source_key] = source_id
            source_metadata.append({
                "id": source_id,
                "title": chunk.get("title") or chunk.get("filename") or "Untitled source",
                "provider": chunk.get("provider", "Uploaded document"),
                "source_type": chunk.get("source_type", "document passage"),
                "url": chunk.get("url"),
                "authors": chunk.get("authors", []),
                "year": chunk.get("year", ""),
                "page_count": next((doc.get("page_count") for doc in documents if doc["id"] == chunk.get("document_id")), None),
            })
        evidence.append({
            "id": f"E{len(evidence) + 1}",
            "source_id": source_ids[source_key],
            "page": chunk.get("page"),
            "text": chunk["text"][:1500],
            "score": round(float(hit["score"]), 4),
        })
    method_name = "semantic" if "semantic" in methods else "keyword"
    note = retrieval_note()
    if note:
        warnings.append(note)
    on_step("Document Agent", "complete", f"Retrieved {len(evidence)} ranked passages using {method_name} search; page numbers are retained where available.")
    return evidence, source_metadata, warnings, method_name


def _fact_check(
    question: str,
    evidence: list[dict[str, Any]],
    source_metadata: list[dict[str, Any]],
    provider: str,
    config: dict[str, str],
) -> tuple[list[dict[str, Any]], str]:
    if not evidence:
        return [], "no evidence retrieved"
    prompt = {
        "question": question,
        "sources": source_metadata,
        "evidence": evidence,
        "instructions": [
            "Use only the supplied evidence. Do not add outside knowledge.",
            "Return a claims array. Each item has claim, verdict (supported, partial, or unsupported), references, and reason.",
            "Every reference must contain an evidence_id from the supplied evidence and an exact verbatim quote copied from that evidence text.",
            "A claim is supported only when the exact quote directly supports it. Mark incomplete or weak support partial; mark unsupported when evidence is absent or contradictory.",
            "Never create source IDs, evidence IDs, pages, URLs, or quotes.",
            "Keep claims concise and make one factual assertion per claim.",
        ],
    }
    try:
        result = complete_json(
            provider,
            config,
            "You are the ResearchOS Fact-Checking Agent. Validate each claim against the quoted source passages. Be conservative. Return only a valid JSON object containing a claims array.",
            json.dumps(prompt, ensure_ascii=False),
        )
        raw_claims = result.get("claims", [])
        mode = "AI review with exact-quote validation"
    except ModelError:
        raw_claims = []
        mode = "extractive fallback"

    evidence_by_id = {item["id"]: item for item in evidence}
    checked = []
    if isinstance(raw_claims, list):
        for raw in raw_claims[:24]:
            if not isinstance(raw, dict):
                continue
            claim = str(raw.get("claim", "")).strip()[:700]
            if not claim:
                continue
            references = []
            all_valid = True
            for ref in raw.get("references", [])[:4] if isinstance(raw.get("references"), list) else []:
                if not isinstance(ref, dict):
                    all_valid = False
                    continue
                passage = evidence_by_id.get(str(ref.get("evidence_id", "")))
                quote = str(ref.get("quote", "")).strip()[:500]
                if not passage or len(quote) < 12 or _normalize(quote) not in _normalize(passage["text"]):
                    all_valid = False
                    continue
                references.append({"evidence_id": passage["id"], "source_id": passage["source_id"], "page": passage.get("page"), "quote": quote})
            verdict = str(raw.get("verdict", "unsupported")).lower()
            if verdict == "supported" and all_valid and references:
                status = "supported"
            elif verdict in {"supported", "partial"} and references:
                status = "needs review"
            else:
                status = "unsupported"
                references = []
            checked.append({
                "claim": claim,
                "status": status,
                "references": references,
                "reason": str(raw.get("reason", "No validated source passage was provided."))[:600],
            })
    if checked:
        return checked, mode

    # With no usable model response, report only verbatim evidence sentences.
    for passage in evidence[:12]:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", passage["text"])
        sentence = next((item.strip() for item in sentences if 70 <= len(item.strip()) <= 700), "")
        if not sentence:
            sentence = passage["text"].strip()[:700]
        if len(sentence) < 24 or _normalize(sentence) not in _normalize(passage["text"]):
            continue
        checked.append({
            "claim": sentence,
            "status": "supported",
            "references": [{"evidence_id": passage["id"], "source_id": passage["source_id"], "page": passage.get("page"), "quote": sentence}],
            "reason": "Extracted verbatim from the retrieved passage; no AI paraphrase was used.",
        })
    return checked, "extractive fallback"


def _cite(reference: dict[str, Any]) -> str:
    return f"{reference['source_id']}, p. {reference['page']}" if reference.get("page") else reference["source_id"]


def _write_report(
    question: str,
    tasks: list[str],
    claims: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    warnings: list[str],
    retrieval_mode: str,
    fact_check_mode: str,
) -> str:
    supported = [claim for claim in claims if claim["status"] == "supported"]
    questionable = [claim for claim in claims if claim["status"] != "supported"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Research brief: {question}",
        "",
        f"_Generated {now} by ResearchOS. Claims below are limited to retrieved source passages._",
        "",
        "## Executive summary",
    ]
    if supported:
        lines.append(f"The retrieved evidence supports {len(supported)} concise claim(s) across {len(sources)} source(s). Each finding links to its evidence passage below.")
    else:
        lines.append("No source-backed claims could be verified from the selected sources and uploaded documents. No findings are presented.")
    lines.extend(["", "## Research plan"])
    lines.extend(f"- {task}" for task in tasks)
    lines.extend(["", "## Findings"])
    if supported:
        for claim in supported:
            citation_text = ", ".join(dict.fromkeys(_cite(ref) for ref in claim["references"]))
            lines.append(f"- {claim['claim']} [{citation_text}]")
    else:
        lines.append("- No findings passed source and quote validation.")
    lines.extend(["", "## Claims needing review"])
    if questionable:
        for claim in questionable:
            lines.append(f"- **{claim['status'].title()}:** {claim['claim']} — {claim['reason']}")
    else:
        lines.append("- The fact checker did not return any unsupported claims.")
    lines.extend(["", "## Method and limits", f"- Document retrieval: {retrieval_mode} search.", f"- Claim review: {fact_check_mode}.", "- Scholarly catalog results provide abstracts, not the full publisher article. Page references appear only for paginated uploaded PDFs."])
    if warnings:
        lines.extend(["", "## Retrieval notes"])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.extend(["", "## Sources"])
    if sources:
        for source in sources:
            author_text = ", ".join(source.get("authors", [])[:3])
            detail = "; ".join(part for part in (author_text, source.get("year"), source.get("source_type")) if part)
            if source.get("url"):
                lines.append(f"- **[{source['id']}] {source['title']}** ({detail}). {source['url']}")
            else:
                page_note = f"; {source['page_count']} pages" if source.get("page_count") else ""
                lines.append(f"- **[{source['id']}] {source['title']}** — {source.get('provider', 'Uploaded document')}{page_note}.")
    else:
        lines.append("- No source passages were retrieved.")
    lines.extend(["", "---", "For every supported finding, open the citation and compare its exact quote in the evidence panel."])
    return "\n".join(lines)


def run_research(
    question: str,
    documents: list[dict[str, Any]],
    approved_sources: list[str],
    provider: str,
    config: dict[str, str],
    on_step: StepCallback,
) -> dict[str, Any]:
    tasks, planner_mode = _plan(question, provider, config)
    on_step("Planner Agent", "complete", f"Created {len(tasks)} focused tasks with the {planner_mode}.")

    evidence, sources, warnings, retrieval_mode = _evidence_pool(question, tasks, documents, approved_sources, on_step)
    on_step("Fact-Checking Agent", "running", f"Checking claims against {len(evidence)} retrieved passages and validating exact citations.")
    claims, fact_check_mode = _fact_check(question, evidence, sources, provider, config)
    supported_count = sum(claim["status"] == "supported" for claim in claims)
    review_count = len(claims) - supported_count
    on_step("Fact-Checking Agent", "complete", f"Validated {supported_count} supported claim(s); flagged {review_count} claim(s) for review.")

    on_step("Writing Agent", "running", "Assembling a structured brief only from claims with validated evidence references.")
    markdown = _write_report(question, tasks, claims, sources, warnings, retrieval_mode, fact_check_mode)
    on_step("Writing Agent", "complete", "Built Markdown findings, review notes, method, and source list.")
    return {
        "question": question,
        "plan": tasks,
        "sources": sources,
        "evidence": evidence,
        "claims": claims,
        "report_markdown": markdown,
        "warnings": warnings,
        "retrieval_mode": retrieval_mode,
        "fact_check_mode": fact_check_mode,
        "summary": f"{supported_count} supported findings · {review_count} needing review · {len(sources)} sources",
    }
