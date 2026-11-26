"""Local WSGI web server and JSON API."""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any, Callable
from urllib.parse import quote, urlsplit
from wsgiref.simple_server import WSGIServer, make_server

from .agents import run_research
from .documents import DocumentError, extract_document
from .llm import PROVIDERS, PROVIDER_LABELS, environment_key, model_default, ollama_local_url
from .reports import make_pdf
from .storage import ResearchStore

STATIC = Path(__file__).with_name("static")
DATA = Path(__file__).resolve().parents[1] / "data"
STORE = ResearchStore(DATA)
POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="research-agent")
MAX_UPLOAD_BYTES = 20_000_000
MAX_REQUEST_BYTES = 22_000_000
SESSION_IDLE_SECONDS = 90 * 60
MAX_CONFIGS = 128
CONFIG_LOCK = threading.RLock()
CONFIGS: dict[str, tuple[dict[str, str | None], float]] = {}


class RequestError(ValueError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clean_session_id(identifier: str | None) -> str:
    return identifier if identifier and re.fullmatch(r"[0-9a-f]{32}", identifier) else uuid.uuid4().hex


def _provider_for(session_id: str) -> str:
    with CONFIG_LOCK:
        now = time.monotonic()
        for key, (_, touched) in list(CONFIGS.items()):
            if now - touched > SESSION_IDLE_SECONDS:
                del CONFIGS[key]
        entry = CONFIGS.get(session_id)
        if entry:
            CONFIGS[session_id] = (entry[0], now)
            return str(entry[0].get("provider", "openai"))
    return next((provider for provider in PROVIDERS if environment_key(provider)), "openai")


def _provider_config(session_id: str, provider: str | None = None) -> dict[str, str | None]:
    selected = provider or _provider_for(session_id)
    with CONFIG_LOCK:
        entry = CONFIGS.get(session_id)
        current = dict(entry[0]) if entry else {}
        if entry:
            CONFIGS[session_id] = (entry[0], time.monotonic())
    api_key = current.get("api_key") if current.get("provider") == selected else None
    selected_model = current.get("model") if current.get("provider") == selected else None
    return {
        "provider": selected,
        "api_key": api_key or environment_key(selected),
        "model": selected_model or model_default(selected),
        "base_url": current.get("base_url") if selected == "ollama-local" and current.get("provider") == selected else (ollama_local_url() if selected == "ollama-local" else None),
    }


def _ai_state(session_id: str) -> dict[str, Any]:
    config = _provider_config(session_id)
    selected = str(config["provider"])
    source = "local" if selected == "ollama-local" else ("session" if config.get("api_key") and _session_has_key(session_id, selected) else ("environment" if config.get("api_key") else None))
    return {
        "provider": config["provider"],
        "label": PROVIDER_LABELS[selected],
        "model": config["model"],
        "base_url": config.get("base_url"),
        "configured": selected == "ollama-local" or bool(config.get("api_key")),
        "key_source": source,
        "requires_api_key": selected != "ollama-local",
    }


def _session_has_key(session_id: str, provider: str) -> bool:
    with CONFIG_LOCK:
        entry = CONFIGS.get(session_id)
        return bool(entry and entry[0].get("provider") == provider and entry[0].get("api_key"))


def _json_response(start_response: Callable, session_id: str, body: dict[str, Any], status: int = 200) -> list[bytes]:
    data = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
    start_response(
        f"{status} {HTTPStatus(status).phrase}",
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(data))),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("X-ResearchOS-Session", session_id),
        ],
    )
    return [data]


def _file_response(start_response: Callable, session_id: str, content: bytes, content_type: str, filename: str) -> list[bytes]:
    start_response(
        "200 OK",
        [
            ("Content-Type", content_type),
            ("Content-Length", str(len(content))),
            ("Content-Disposition", f"attachment; filename*=UTF-8''{quote(filename)}"),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("X-ResearchOS-Session", session_id),
        ],
    )
    return [content]


def _read_body(environ: dict[str, Any], limit: int = MAX_REQUEST_BYTES) -> bytes:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError as exc:
        raise RequestError("Invalid request size.") from exc
    if length < 0 or length > limit:
        raise RequestError("The request is too large.")
    stream = environ["wsgi.input"]
    content = stream.read(length if length else limit + 1)
    if len(content) > limit:
        raise RequestError("The request is too large.")
    return content


def _json_body(environ: dict[str, Any]) -> dict[str, Any]:
    try:
        body = json.loads(_read_body(environ) or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RequestError("Request body must be valid JSON.") from exc
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object.")
    return body


def _multipart_file(environ: dict[str, Any]) -> tuple[str, bytes]:
    content_type = environ.get("CONTENT_TYPE", "")
    raw = _read_body(environ, MAX_UPLOAD_BYTES + 200_000)
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + raw
    )
    if not message.is_multipart():
        raise RequestError("Choose a PDF, DOCX, TXT, or Markdown file to upload.")
    for part in message.iter_parts():
        if part.get_content_disposition() == "form-data" and part.get_param("name", header="content-disposition") == "file":
            filename = part.get_filename() or ""
            data = part.get_payload(decode=True) or b""
            if not filename or not data:
                raise RequestError("The uploaded file is empty.")
            if len(data) > MAX_UPLOAD_BYTES:
                raise RequestError("Files are limited to 20 MB.")
            return filename, data
    raise RequestError("The upload did not include a file.")


def _run_job(session_id: str, identifier: str, question: str, approved: list[str], config: dict[str, str | None], documents: list[dict[str, Any]]) -> None:
    def on_step(agent: str, status: str, detail: str) -> None:
        STORE.update_progress(session_id, identifier, agent, status, detail)

    try:
        result = run_research(question, documents, approved, str(config["provider"]), config, on_step)
        STORE.complete_research(session_id, identifier, result)
    except Exception:
        logging.exception("Research job %s failed", identifier)
        STORE.fail_research(session_id, identifier, "This research step failed. Check source availability and AI settings, then try again.")


def _handle_api(path: str, method: str, environ: dict[str, Any], session_id: str, start_response: Callable) -> list[bytes]:
    if path == "/api/session" and method == "GET":
        return _json_response(start_response, session_id, {"ai": _ai_state(session_id), "documents": STORE.list_documents(session_id), "history": STORE.list_research(session_id)})

    if path == "/api/ai-config" and method == "POST":
        body = _json_body(environ)
        provider = str(body.get("provider", "")).strip().lower()
        model = str(body.get("model", "")).strip()
        api_key = body.get("api_key", "")
        if provider not in PROVIDERS:
            raise RequestError("Choose a supported AI provider.")
        if not isinstance(api_key, str) or len(api_key.strip()) > 512:
            raise RequestError("API keys must be text and 512 characters or fewer.")
        if len(model) > 160:
            raise RequestError("Model names must be 160 characters or fewer.")
        base_url = None
        if provider == "ollama-local":
            candidate = body.get("base_url") or ollama_local_url()
            if not isinstance(candidate, str) or len(candidate.strip()) > 500:
                raise RequestError("Ollama server URL must be text and 500 characters or fewer.")
            candidate = candidate.strip().rstrip("/")
            parsed = urlsplit(candidate)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
                raise RequestError("Enter the Ollama server root URL, such as http://127.0.0.1:11434, without a path or credentials.")
            base_url = candidate
        value: dict[str, str | None] = {
            "provider": provider,
            "model": model or model_default(provider),
            "api_key": None if provider == "ollama-local" else (api_key.strip() or None),
            "base_url": base_url,
        }
        with CONFIG_LOCK:
            if session_id not in CONFIGS and len(CONFIGS) >= MAX_CONFIGS:
                oldest = min(CONFIGS, key=lambda key: CONFIGS[key][1])
                del CONFIGS[oldest]
            CONFIGS[session_id] = (value, time.monotonic())
        return _json_response(start_response, session_id, {"ok": True, "ai": _ai_state(session_id)})

    if path == "/api/documents" and method == "GET":
        return _json_response(start_response, session_id, {"documents": STORE.list_documents(session_id)})

    if path == "/api/documents" and method == "POST":
        filename, contents = _multipart_file(environ)
        parsed = extract_document(filename, contents)
        identifier = uuid.uuid4().hex
        extension = Path(parsed["filename"]).suffix.lower()
        stored_path = STORE.upload_dir / f"{identifier}{extension}"
        stored_path.write_bytes(contents)
        document = {
            **parsed,
            "id": identifier,
            "stored_path": str(stored_path),
            "file_hash": hashlib.sha256(contents).hexdigest(),
        }
        try:
            record = STORE.add_document(session_id, document)
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        return _json_response(start_response, session_id, {"document": record, "documents": STORE.list_documents(session_id)}, 201)

    if path.startswith("/api/documents/") and method == "DELETE":
        identifier = path.rsplit("/", 1)[-1]
        if not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise RequestError("Invalid document identifier.")
        stored_path = STORE.delete_document(session_id, identifier)
        if stored_path is None:
            raise RequestError("That document is not in this workspace.")
        Path(stored_path).unlink(missing_ok=True)
        return _json_response(start_response, session_id, {"ok": True, "documents": STORE.list_documents(session_id)})

    if path == "/api/history" and method == "GET":
        return _json_response(start_response, session_id, {"history": STORE.list_research(session_id)})

    if path == "/api/research" and method == "POST":
        body = _json_body(environ)
        question = str(body.get("question", "")).strip()
        if not question:
            raise RequestError("Write a research question first.")
        if len(question) > 2000:
            raise RequestError("Keep research questions under 2,000 characters.")
        approved = body.get("approved_sources", ["arxiv", "crossref", "documents"])
        if not isinstance(approved, list) or any(item not in {"arxiv", "crossref", "documents"} for item in approved):
            raise RequestError("Choose sources from the approved source list.")
        config = _provider_config(session_id)
        identifier = STORE.create_research(session_id, question)
        documents = STORE.load_documents(session_id) if "documents" in approved else []
        POOL.submit(_run_job, session_id, identifier, question, approved, config, documents)
        return _json_response(start_response, session_id, {"research_id": identifier, "status": "running"}, 202)

    if path.startswith("/api/research/"):
        pieces = path.strip("/").split("/")
        if len(pieces) < 3 or not re.fullmatch(r"[0-9a-f]{32}", pieces[2]):
            raise RequestError("Invalid research identifier.")
        identifier = pieces[2]
        research = STORE.get_research(session_id, identifier)
        if research is None:
            raise RequestError("That research run is not in this workspace.")
        suffix = "/".join(pieces[3:])
        if suffix == "feedback" and method == "POST":
            body = _json_body(environ)
            try:
                rating = int(body.get("rating"))
            except (TypeError, ValueError) as exc:
                raise RequestError("Choose a feedback rating.") from exc
            if rating not in {-1, 1}:
                raise RequestError("Choose helpful or needs work.")
            if not STORE.set_feedback(session_id, identifier, rating, str(body.get("note", ""))):
                raise RequestError("Feedback is available after a report finishes.")
            return _json_response(start_response, session_id, {"ok": True})
        if suffix in {"report.md", "report.pdf"} and method == "GET":
            if research["status"] != "complete" or not research.get("result"):
                raise RequestError("This report is not ready to download yet.")
            result = research["result"]
            filename = f"researchos-{identifier[:8]}"
            if suffix == "report.md":
                return _file_response(start_response, session_id, result["report_markdown"].encode("utf-8"), "text/markdown; charset=utf-8", filename + ".md")
            return _file_response(start_response, session_id, make_pdf(result["report_markdown"]), "application/pdf", filename + ".pdf")
        if method == "GET" and not suffix:
            return _json_response(start_response, session_id, research)

    return _json_response(start_response, session_id, {"error": "Not found."}, 404)


def application(environ: dict[str, Any], start_response: Callable):
    session_id = _clean_session_id(environ.get("HTTP_X_RESEARCHOS_SESSION"))
    path = environ.get("PATH_INFO", "/")
    method = environ.get("REQUEST_METHOD", "GET").upper()
    if path.startswith("/api/"):
        try:
            return _handle_api(path, method, environ, session_id, start_response)
        except (RequestError, DocumentError) as exc:
            return _json_response(start_response, session_id, {"error": str(exc)}, 400)
        except Exception:
            logging.exception("ResearchOS request failed")
            return _json_response(start_response, session_id, {"error": "The request failed unexpectedly. Check the server log and try again."}, 500)
    if method != "GET":
        return _json_response(start_response, session_id, {"error": "Not found."}, 404)
    relative = "index.html" if path == "/" else path.lstrip("/")
    requested = (STATIC / relative).resolve()
    if STATIC.resolve() not in requested.parents:
        return _json_response(start_response, session_id, {"error": "Not found."}, 404)
    if not requested.is_file():
        return _json_response(start_response, session_id, {"error": "Not found."}, 404)
    content = requested.read_bytes()
    media_type = mimetypes.guess_type(str(requested))[0] or "application/octet-stream"
    headers = [
        ("Content-Type", f"{media_type}; charset=utf-8" if media_type.startswith(("text/", "application/javascript")) else media_type),
        ("Content-Length", str(len(content))),
        ("Cache-Control", "no-cache"),
        ("X-Content-Type-Options", "nosniff"),
        ("X-ResearchOS-Session", session_id),
    ]
    start_response("200 OK", headers)
    return [content]


class ThreadedWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def serve(host: str = "127.0.0.1", port: int = 8081) -> None:
    with make_server(host, port, application, server_class=ThreadedWSGIServer) as server:
        print(f"ResearchOS is running at http://{host}:{port}")
        print("Press Ctrl+C to stop.")
        server.serve_forever()
