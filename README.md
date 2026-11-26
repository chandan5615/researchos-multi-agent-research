# ResearchOS

ResearchOS is a local research workspace for technical questions. It searches selected scholarly catalogs and uploaded files, traces findings to retrieved passages, flags claims that do not pass quote validation, and exports a Markdown or PDF brief.

## What it does

- Upload PDF, DOCX, TXT, and Markdown files. Text is extracted locally and kept under `data/`.
- Search arXiv and Crossref metadata/abstracts, plus the documents selected for the workspace.
- Retrieve relevant passages using Sentence Transformers embeddings. If the embedding model cannot load, the app clearly records that it used a local BM25 keyword ranker instead.
- Run a five-step workflow: planner, scholarly search, document retrieval, fact checking, and report writing.
- Keep research history and usefulness feedback in a local SQLite database.
- Export reports as Markdown and PDF.
- Choose OpenAI, Anthropic, Google Gemini, OpenRouter, Ollama Local, or Ollama Cloud, or use the evidence-only fallback with no key.

ResearchOS only creates supported findings when a returned evidence ID and exact quote match a retrieved passage. Reports do not invent a source entry when retrieval returns nothing. PDF page numbers come from extracted PDF page boundaries; scholarly catalog entries point to abstracts and do not claim publisher page numbers.

## Requirements

- Python 3.10 or newer
- `pip`
- Internet access for arXiv/Crossref lookups and (on first use) downloading the sentence embedding model
- A provider API key is optional; without one, ResearchOS uses a structured local plan and an extractive, quote-based report

## Run locally

```bash
cd researchos-multi-agent-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open [http://127.0.0.1:8081](http://127.0.0.1:8081). The server binds to localhost by default. Stop it with `Ctrl+C`.

Add provider keys in the AI settings panel for the current browser session, or place a key in `.env` and restart the server. The runner reads simple `KEY=value` entries from `.env` without a dotenv dependency. The settings panel sends a session key to the local server, which keeps it in process memory for up to 90 minutes of inactivity. It is not written to SQLite or browser storage. `.env` is ignored by Git. Model names are editable because provider catalogs change; defaults are in `.env.example`.

### Ollama

- **Local:** install and start Ollama, run `ollama pull gemma4` (or pull the model you want), then choose **Ollama (local)**. The default server URL is `http://127.0.0.1:11434`; change it in AI settings if your Ollama server uses another root URL. Local requests need no API key and request JSON output from Ollama's local chat endpoint.
- **Cloud:** choose **Ollama Cloud (API key)**, enter an API key from [Ollama API keys](https://ollama.com/settings/keys), and use a cloud model (the default is `gemma4:31b`). Cloud requests go directly to `https://ollama.com/api/chat`. Ollama Cloud currently does not support structured output mode, so ResearchOS asks for JSON and validates the returned JSON before using it.

For Cloud, a local Ollama installation is not required. Cloud prompts are processed by Ollama's cloud service; local prompts stay on the configured Ollama server. [Ollama's local chat API](https://docs.ollama.com/api/chat) accepts the `format: json` option, while its [Cloud API](https://docs.ollama.com/cloud/api) uses a bearer API key and returns the response in `message.content`.

Optional server settings:

```dotenv
RESEARCHOS_HOST=127.0.0.1
RESEARCHOS_PORT=8081
RESEARCHOS_EMBEDDING_MODEL=sentence-transformers/multi-qa-MiniLM-L6-cos-v1
```

## Sources and retrieval

- **arXiv**: titles, authors, dates, abstract text, and the canonical abstract page.
- **Crossref**: DOI metadata and abstract text when a record includes an abstract.
- **Uploaded documents**: extracted text passages with PDF page numbers when available.

Only these fixed catalog APIs are queried. ResearchOS does not fetch arbitrary URLs from model output. Results are bounded, ranked against planner subquestions, and deduplicated before claim review. This is a focused research assistant, not an exhaustive literature review: a catalog may omit papers, Crossref abstracts can be sparse, and publisher full text is not downloaded.

## Privacy and safety

- Uploaded files, extracted text, and research history are stored locally in the project `data/` directory. `data/` is ignored by Git.
- When an AI provider is enabled, the question and selected retrieved passages are sent to that provider for planning or fact checking. The full uploaded file is not sent.
- Files are limited to 20 MB; PDFs are limited to 500 pages and extracted text to 2.5 million characters. Scanned PDFs require OCR before upload.
- DOCX parsing reads document text and does not execute macros. The app does not run generated Python or execute SQL.
- Bind to localhost. The app does not include user authentication or remote deployment hardening.
- Session IDs separate local workspaces in the shared SQLite store; they are not an authentication system.

## Tests

Run the offline test suite with:

```bash
python -m unittest discover -s tests -v
```

The suite mocks provider and catalog responses; it does not require live API keys or make network requests.

## GitHub

The project includes an MIT license, `.gitignore`, dependency list, and `.env.example`. Before publishing, configure a GitHub remote for your own repository and push the initial commit. Do not commit `.env`, local uploads, or the SQLite database.

## License

MIT. See [LICENSE](LICENSE).
