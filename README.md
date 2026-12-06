# Arangu

**Explainable knowledge-graph-guided question answering for Kerala traditional performing arts.**

*Arangu* (Malayalam for "stage") is a research prototype that answers questions about
Kerala's performing arts (Kathakali, Koodiyattam, Mohiniyattam, Theyyam, Mudiyettu,
Panchavadyam and others) and shows the evidence behind every answer.

## Why

Knowledge about these art forms is scattered across web pages, scholarly texts and
institutional sources. A language model alone can give fluent answers with no way to
verify them. Arangu grounds each answer in a curated, provenance-tracked corpus and a
knowledge graph, so every claim can be traced to a source passage.

## What it does

- Builds a curated text corpus with per-document provenance (title, publisher, URL,
  access date, licence status).
- Splits the corpus into chunks and indexes them for vector retrieval (FAISS).
- Extracts candidate knowledge-graph triples with an LLM, validates them by hand, and
  keeps the source passage for every triple.
- Compares four systems under identical conditions:
  S1 LLM-only, S2 vector RAG, S3 KG-only QA, S4 hybrid KG-RAG (the proposed system).
- Returns an answer with chunk-level citations, KG evidence paths and an explicit
  "no reliable evidence" response when the corpus cannot answer.

## Status

Research prototype in active development. Currently implemented: corpus ingestion and
cleaning, a disk-cached LLM client, the vector index, and the S1/S2 baselines with a
side-by-side demo. In progress: KG extraction and validation, graph retrieval (S3),
hybrid fusion (S4), and a benchmark with expert-validated questions.
No evaluation results are reported yet.

## Data and licensing

Source documents are not redistributed in this repository. Each document's licence
status is recorded in the provenance manifest, and anything marked `unverified` must
not be redistributed. Code licence: _(choose one, for example MIT or Apache-2.0)_.

## Scope

Text only. No audio or video, no graph neural networks and no LLM fine-tuning: the LLM
is a fixed, pre-trained model so that differences between systems come from retrieval.

---

## Folder Structure

```text
./
├── agent.py                 # LangGraph corpus pipeline + review/export/reset CLI
├── llm_client.py            # Disk-cached multi-provider LLM client (gemini/openai/groq/anthropic)
├── build_index.py           # Build FAISS IndexFlatIP + metadata from chunks/all_chunks.jsonl
├── rag_core.py              # Shared constants, lazy index loader, and vector retrieval
├── systems.py               # S1 (LLM-only) and S2 (vector RAG) QA systems
├── questions_io.py          # Load JSONL/CSV/TXT question sets with stable SHA-256 IDs
├── run_questions.py         # Batch evaluator with crash-safe append, resume, and config guard
├── demo_app.py              # Side-by-side S1 vs S2 Streamlit demo app
├── set_licenses.py          # Sync domain license_status rules across manifest & chunks
├── requirements.txt         # Python dependencies
├── .env.example             # Template for LLM provider, model name, and API keys
├── .env                     # Local environment variables (not committed)
├── .gitignore               # Ignores .env, agent_env/, cache/, index/, results/, raw_downloads/*
├── README.md
├── urls.txt                 # Source URLs to crawl (URL | license_status | publisher)
├── questions/               # Benchmark question files (JSONL, CSV, TXT) + README.txt
├── tests/                   # Offline unit tests (cleaning, llm_client, rag, questions_io, run_questions)
├── cache/                   # SQLite LLM response cache (cache/llm_cache.db, gitignored)
├── index/                   # FAISS index + chunks_meta.jsonl + index_info.json (gitignored)
├── results/                 # Batch evaluation JSONL outputs (gitignored)
├── raw_downloads/           # Local .pdf, .docx, .txt, .md files
├── corpus_d1/               # Cleaned documents (DOC_XXXX.json) + _provenance_manifest.json
├── chunks/                  # 300–600 word chunks (DOC_XXXX_chunks.json + all_chunks.jsonl)
└── kg_candidates/           # Candidate triples awaiting human review + approved_triples.jsonl
```

## Setup & Virtual Environment

Activate the `agent_env` virtual environment before running commands:

- **Windows (PowerShell / cmd):**
  ```powershell
  agent_env\Scripts\activate
  ```
  (Or invoke directly with `agent_env\Scripts\python`.)
- **macOS / Linux:**
  ```bash
  source agent_env/bin/activate
  ```

Configure `.env` with your `LLM_PROVIDER` (`gemini`, `anthropic`, or `openai`), exact `LLM_MODEL`, and the corresponding API key before running LLM extraction.

## Teammate Setup (API Keys)

Never commit or share your `.env` file (it is ignored by `.gitignore`). Each teammate should configure their own local key:

1. Copy `.env.example` to `.env`:
   - **Windows:** `copy .env.example .env`
   - **macOS / Linux:** `cp .env.example .env`
2. Get a free Gemini API key from Google AI Studio (`https://aistudio.google.com/apikey`).
3. Open `.env` and replace `your_gemini_api_key_here` in `GEMINI_API_KEY` with your own key (keep `LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-3.5-flash-lite`).
4. Verify locally without sharing keys:
   - `python llm_client.py --ping` (LLM connectivity check)
   - `python agent.py run --no-llm` (ingest + chunk only, no API key needed)
   - `python agent.py run --max-chunks-per-doc 3` (small extraction run)

## Workflow

1. **Add sources:** Add URLs to `urls.txt` and/or place `.pdf`, `.docx`, `.txt`, or `.md` files in `raw_downloads/`.
2. **Ingest & chunk without LLM (dry run):**
   ```bash
   python agent.py run --no-llm
   ```
3. **Verify licensing / provenance:** Review and update `license_status` (`unverified` → `open`, `permitted`, or `restricted`) in `corpus_d1/_provenance_manifest.json` (or configure domain rules in `set_licenses.py` and run `python set_licenses.py` to propagate across docs and chunks).
4. **Extract candidate triples:**
   ```bash
   python agent.py run --max-chunks-per-doc 3   # optional low-cost test first
   python agent.py run
   ```
5. **Review candidate triples:**
   ```bash
   python agent.py review
   ```
6. **Export approved triples for Neo4j:**
   ```bash
   python agent.py export
   ```

## Vector Index, S1/S2 Evaluation & Demo

1. **Build the FAISS vector index** (skips `license_status = restricted`; downloads `EMBED_MODEL`, default `BAAI/bge-m3`, on first run):
   ```powershell
   agent_env\Scripts\python build_index.py
   ```
   (Use `EMBED_DEVICE=auto|cpu|cuda` and `EMBED_MODEL` in `.env` if needed; pass `--force` to rebuild.)
2. **Prepare benchmark questions** in `questions/` using `.jsonl`, `.csv`, or `.txt` (see `questions/README.txt`; loaded via `questions_io.load_questions`).
3. **Run batch S1 / S2 evaluation** (crash-safe append, automatic error retry, resume & config guard):
   ```powershell
   agent_env\Scripts\python run_questions.py --file questions\<file> --systems S1,S2 --out results\dev_run1.jsonl
   ```
   To resume an interrupted run: `agent_env\Scripts\python run_questions.py --file questions\<file> --systems S1,S2 --resume`.
4. **Launch the side-by-side Streamlit demo:**
   ```powershell
   agent_env\Scripts\streamlit run demo_app.py
   ```
