from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

from researchos import agents, documents, llm, reports, retrieval
from researchos.storage import ResearchStore


class DocumentTests(unittest.TestCase):
    def test_text_upload_is_extracted_and_filename_is_sanitized(self):
        parsed = documents.extract_document("../../notes.txt", b"A finding from the paper.\n")
        self.assertEqual(parsed["filename"], "notes.txt")
        self.assertEqual(parsed["pages"][0]["text"], "A finding from the paper.\n")

    def test_docx_text_is_read_without_office_runtime(self):
        content = b"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Evidence passage.</w:t></w:r></w:p></w:body></w:document>"""
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr("word/document.xml", content)
        parsed = documents.extract_document("brief.docx", file.getvalue())
        self.assertIn("Evidence passage.", parsed["pages"][0]["text"])

    def test_chunk_keeps_document_identity_and_pdf_page(self):
        text = "Results from the controlled study show reliable retrieval. " * 30
        chunks = documents.chunk_documents([{
            "id": "doc-1", "filename": "study.pdf", "file_type": "PDF",
            "pages": [{"page": 7, "text": text}],
        }])
        self.assertTrue(chunks)
        self.assertEqual(chunks[0]["page"], 7)
        self.assertEqual(chunks[0]["source_key"], "document:doc-1")

    def test_invalid_or_empty_document_is_rejected(self):
        with self.assertRaises(documents.DocumentError):
            documents.extract_document("image.csv", b"not supported")
        with self.assertRaises(documents.DocumentError):
            documents.extract_document("blank.txt", b"  \n")


class RetrievalTests(unittest.TestCase):
    def test_local_keyword_fallback_ranks_relevant_passage(self):
        original_attempted, original_model, original_warning = retrieval._MODEL_ATTEMPTED, retrieval._MODEL, retrieval._MODEL_WARNING
        retrieval._MODEL_ATTEMPTED, retrieval._MODEL, retrieval._MODEL_WARNING = True, None, None
        try:
            chunks = [
                {"text": "Neural retrieval uses vector embeddings to find relevant passages."},
                {"text": "Photosynthesis converts sunlight into chemical energy."},
            ]
            hits, mode = retrieval.search_chunks("vector embeddings retrieval", chunks)
            self.assertEqual(mode, "keyword")
            self.assertEqual(hits[0]["chunk"], chunks[0])
        finally:
            retrieval._MODEL_ATTEMPTED, retrieval._MODEL, retrieval._MODEL_WARNING = original_attempted, original_model, original_warning


class AgentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [{"id": "E1", "source_id": "S1", "page": 4, "text": "The study reports a 12 percent reduction in retrieval errors across the evaluation set."}]
        self.sources = [{"id": "S1", "title": "A reproducible study", "provider": "Uploaded document", "source_type": "PDF"}]

    def test_exact_known_quote_is_supported_and_page_is_preserved(self):
        response = {"claims": [{
            "claim": "Retrieval errors fell by 12 percent in the evaluation.",
            "verdict": "supported",
            "references": [{"evidence_id": "E1", "quote": "12 percent reduction in retrieval errors across the evaluation set"}],
            "reason": "The passage states this result.",
        }]}
        with patch.object(agents, "complete_json", return_value=response):
            claims, mode = agents._fact_check("What happened?", self.evidence, self.sources, "openai", {"api_key": "test"})
        self.assertEqual(mode, "AI review with exact-quote validation")
        self.assertEqual(claims[0]["status"], "supported")
        self.assertEqual(claims[0]["references"][0]["page"], 4)

    def test_unknown_evidence_identifier_cannot_create_a_citation(self):
        response = {"claims": [{
            "claim": "A fabricated but plausible result.",
            "verdict": "supported",
            "references": [{"evidence_id": "E999", "quote": self.evidence[0]["text"]}],
            "reason": "Model asserted support.",
        }]}
        with patch.object(agents, "complete_json", return_value=response):
            claims, _ = agents._fact_check("Question", self.evidence, self.sources, "openai", {"api_key": "test"})
        self.assertEqual(claims[0]["status"], "unsupported")
        self.assertEqual(claims[0]["references"], [])

    def test_quote_not_present_in_passage_is_rejected(self):
        response = {"claims": [{
            "claim": "The result doubled.", "verdict": "supported",
            "references": [{"evidence_id": "E1", "quote": "The result doubled significantly in every trial."}],
        }]}
        with patch.object(agents, "complete_json", return_value=response):
            claims, _ = agents._fact_check("Question", self.evidence, self.sources, "openai", {"api_key": "test"})
        self.assertEqual(claims[0]["status"], "unsupported")

    def test_no_evidence_never_produces_claims_or_source_refs(self):
        with patch.object(agents, "_plan", return_value=(["Check the question"], "test planner")), patch.object(
            agents, "_evidence_pool", return_value=([], [], [], "keyword")
        ):
            result = agents.run_research("Question", [], [], "openai", {}, lambda *_: None)
        self.assertEqual(result["claims"], [])
        self.assertIn("No source-backed claims", result["report_markdown"])
        self.assertIn("No source passages were retrieved", result["report_markdown"])

    def test_report_pdf_has_valid_basic_container_markers(self):
        pdf = reports.make_pdf("# Finding\n\nA sentence with a citation [S1, p. 4].")
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"xref", pdf)
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))

    def test_generated_pdf_can_be_extracted_when_pdf_dependency_is_installed(self):
        try:
            import pypdf  # noqa: F401
        except ImportError:
            self.skipTest("Install project requirements to exercise PDF text extraction.")
        pdf = reports.make_pdf("# Evidence\n\nThe report points to source S1 on page 4.")
        extracted = documents.extract_document("brief.pdf", pdf)
        self.assertGreaterEqual(extracted["page_count"], 1)
        self.assertIn("Evidence", extracted["pages"][0]["text"])


class ProviderAdapterTests(unittest.TestCase):
    def test_each_provider_adapter_extracts_json_text(self):
        samples = {
            "openai": {"output_text": '{"ok": true}'},
            "anthropic": {"content": [{"type": "text", "text": '{"ok": true}'}]},
            "gemini": {"output_text": '{"ok": true}'},
            "openrouter": {"choices": [{"message": {"content": '{"ok": true}'}}]},
        }
        for provider, payload in samples.items():
            with self.subTest(provider=provider), patch.object(llm, "_post_json", return_value=payload):
                result = llm.complete_json(provider, {"api_key": "test-key", "model": "test-model"}, "Return JSON.", "{}")
                self.assertEqual(result, {"ok": True})

    def test_malformed_or_unknown_model_response_is_an_error(self):
        with patch.object(llm, "_post_json", return_value={"output_text": "not JSON"}):
            with self.assertRaises(llm.ModelError):
                llm.complete_json("openai", {"api_key": "test-key", "model": "test"}, "JSON", "{}")
        with self.assertRaises(llm.ModelError):
            llm.complete_json("not-a-provider", {}, "JSON", "{}")


class StorageTests(unittest.TestCase):
    def test_documents_are_scoped_to_session_and_feedback_requires_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ResearchStore(Path(directory))
            doc = {
                "id": "a" * 32, "filename": "notes.txt", "file_type": "Text",
                "stored_path": str(Path(directory) / "notes.txt"), "file_hash": "digest",
                "page_count": None, "pages": [{"page": None, "text": "passage"}],
            }
            store.add_document("session-a", doc)
            self.assertEqual(len(store.list_documents("session-a")), 1)
            self.assertEqual(store.list_documents("session-b"), [])
            research_id = store.create_research("session-a", "Question")
            self.assertFalse(store.set_feedback("session-a", research_id, 1, "too early"))
            store.complete_research("session-a", research_id, {"report_markdown": "done"})
            self.assertTrue(store.set_feedback("session-a", research_id, 1, "helpful"))
            self.assertEqual(store.get_research("session-a", research_id)["feedback"], 1)


class EnvironmentConfigTests(unittest.TestCase):
    def test_simple_env_file_loads_without_overriding_process_environment(self):
        from run import load_env_file
        preserved = f"RESEARCHOS_TEST_EXISTING_{uuid.uuid4().hex}"
        loaded = f"RESEARCHOS_TEST_FILE_{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(f"# comment\n{preserved}=existing\n{loaded}=\"from file\"\n", encoding="utf-8")
            with patch.dict(os.environ, {preserved: "process"}, clear=False):
                os.environ.pop(loaded, None)
                load_env_file(env_file)
                self.assertEqual(os.environ[preserved], "process")
                self.assertEqual(os.environ[loaded], "from file")
                os.environ.pop(loaded, None)


class WSGIApplicationTests(unittest.TestCase):
    def request(self, path, method="GET", body=b"", content_type="", session="b" * 32):
        from researchos import server
        captured = {}
        environ = {
            "PATH_INFO": path, "REQUEST_METHOD": method,
            "CONTENT_TYPE": content_type, "CONTENT_LENGTH": str(len(body)),
            "HTTP_X_RESEARCHOS_SESSION": session, "wsgi.input": io.BytesIO(body),
        }
        payload = b"".join(server.application(environ, lambda status, headers: captured.update(status=status, headers=headers)))
        return captured, json.loads(payload)

    def test_upload_and_session_endpoints_use_local_store(self):
        from researchos import server
        original_store = server.STORE
        with tempfile.TemporaryDirectory() as directory:
            server.STORE = ResearchStore(Path(directory))
            try:
                boundary = "researchos-test-boundary"
                body = (
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"evidence.txt\"\r\n"
                    "Content-Type: text/plain\r\n\r\n"
                    "The experiment measured a 12 percent change.\r\n"
                    f"--{boundary}--\r\n"
                ).encode()
                response, data = self.request("/api/documents", "POST", body, f"multipart/form-data; boundary={boundary}")
                self.assertTrue(response["status"].startswith("201"))
                self.assertEqual(data["document"]["filename"], "evidence.txt")
                self.assertEqual(len(data["documents"]), 1)

                _, session = self.request("/api/session")
                self.assertEqual(len(session["documents"]), 1)
                self.assertNotIn("api_key", session["ai"])
            finally:
                server.STORE = original_store

    def test_invalid_question_is_rejected_before_queuing(self):
        response, data = self.request("/api/research", "POST", b'{"question":"  "}', "application/json")
        self.assertTrue(response["status"].startswith("400"))
        self.assertIn("question", data["error"].lower())

    def test_valid_question_is_stored_and_queued_without_running_a_live_job(self):
        from researchos import server
        original_store, original_pool = server.STORE, server.POOL

        class CapturingPool:
            submitted = None

            def submit(self, *args):
                self.submitted = args

        with tempfile.TemporaryDirectory() as directory:
            server.STORE = ResearchStore(Path(directory))
            pool = CapturingPool()
            server.POOL = pool
            try:
                body = json.dumps({"question": "How does retrieval work?", "approved_sources": ["documents"]}).encode()
                response, data = self.request("/api/research", "POST", body, "application/json", session="c" * 32)
                self.assertTrue(response["status"].startswith("202"))
                self.assertEqual(data["status"], "running")
                self.assertEqual(pool.submitted[3], "How does retrieval work?")
                record = server.STORE.get_research("c" * 32, data["research_id"])
                self.assertEqual(record["status"], "running")
            finally:
                server.STORE, server.POOL = original_store, original_pool


if __name__ == "__main__":
    unittest.main()
