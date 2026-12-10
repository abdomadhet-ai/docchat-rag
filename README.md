# DocChat — Bilingual RAG over your documents

Upload PDF, DOCX or TXT files, get a bullet-point summary in one click, and chat with them in **Arabic (MSA or dialect) or English**. Every answer is grounded strictly in the documents and comes with its **sources: file name, page number and the exact excerpt**. If the answer isn't in the files, the bot says so instead of guessing.

## Features

- **Multi-format ingestion.** Reads PDF, DOCX and TXT. Scanned PDF pages fall back to **Tesseract OCR (Arabic + English)**. Arabic presentation-form glyphs found in many PDF text layers are normalised back to standard letters.
- **Structure-aware chunking.** Chunks are ~800 characters with a 150-character overlap. Splits follow paragraphs, then sentences, and never cut mid-sentence. Arabic punctuation (`؟ ، ؛`) is handled.
- **Two-stage retrieval.** `multilingual-e5-base` dense search returns the top 20 chunks. `bge-reranker-v2-m3` cross-encoder reranks them and keeps the top 5.
- **Refuses when unsure.**
  - A relevance gate skips the LLM entirely when nothing relevant is retrieved.
  - The prompt makes the model emit a sentinel when the excerpts don't contain the answer.
- **Citations.**
  - The model cites excerpts as `[n]`.
  - The UI maps each citation to its file, page and snippet.
- **Conversation memory.**
  - Follow-ups ("and is there a discount if I pay yearly?") are rewritten into standalone questions before retrieval.
  - Dialectal Arabic is rewritten into MSA for retrieval only; the reply still mirrors the user's register.
  - Requests about the conversation itself ("translate the summary", "make it shorter") are routed to the LLM without a document search.
- **Same-language replies.** The bot answers in the language and register of the question, including Arabic questions over English documents.
- **Map-Reduce summarisation.** Long documents are summarised in parallel sections, then merged recursively. Summaries are available in the document's language, Arabic or English. Each one is posted into the chat, so it can be discussed or translated.
- **Persistent, deduplicated index on Supabase.** Chunks and embeddings live in Postgres with **pgvector** (HNSW index); vector search runs in the database through an RPC. Documents are keyed by the file's SHA-256 hash, so re-uploading a file costs nothing. Summaries are cached in the same table.
- **Pluggable LLM provider.** Claude (`claude-sonnet-5-5`, default) or OpenAI. Both use their official SDKs and map errors to clear messages.
- **Quality checks.**
  - 56 unit tests cover the loaders, chunker, vector store and LLM pipeline. They use fakes, so they need no API keys and no network.
  - An eval harness measures retrieval hit-rate, MRR with and without reranking, LLM-as-judge answer accuracy, refusal accuracy and language match.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U[Upload PDF / DOCX / TXT] --> H{SHA-256 already<br/>in index?}
        H -- yes --> SKIP[Reuse stored embeddings]
        H -- no --> L[loaders.py<br/>text per page]
        L -- page has no text --> OCR[Tesseract OCR<br/>ara+eng]
        OCR --> C
        L --> C[chunking.py<br/>paragraph → sentence<br/>800 chars / 150 overlap]
        C --> E["vectorstore.py<br/>e5 embeddings ('passage: ')"]
        E --> DB[(Supabase Postgres<br/>pgvector · HNSW)]
    end

    subgraph Question answering
        Q[User question + chat history] --> CQ[llm.py query rewrite<br/>resolve follow-ups<br/>dialect → MSA]
        CQ -- "about the chat itself<br/>(translate / shorten)" --> CH[LLM over chat history<br/>no retrieval]
        CQ -- document question --> QE["e5 query embedding ('query: ')"]
        QE --> DB
        DB -- "docchat_match_chunks RPC<br/>top 20" --> RR[retrieval.py<br/>bge-reranker-v2-m3]
        RR -- top 5 --> G{best score ≥<br/>threshold?}
        G -- no --> NF[“Not found in the files”]
        G -- yes --> A[LLM answer<br/>excerpts only, cites n]
        A --> CIT[Answer + sources<br/>file · page · excerpt]
    end

    subgraph Summarisation
        S[“لخّص” button<br/>auto / AR / EN] --> SZ{doc length}
        SZ -- short --> S1[single-pass summary]
        SZ -- long --> MAP[map: summarise sections in parallel] --> RED[reduce: merge, recurse if needed]
    end
```

## Project structure

```
├── app.py                 # Streamlit UI
├── config.py              # All settings (env-overridable)
├── loaders.py             # PDF / DOCX / TXT readers + OCR fallback, user-facing errors
├── chunking.py            # Paragraph/sentence-aware chunker with whole-sentence overlap
├── vectorstore.py         # e5 embeddings, Supabase/pgvector storage, hash-based dedup, ingest pipeline
├── retrieval.py           # Vector search → cross-encoder rerank → relevance gate
├── llm.py                 # Claude/OpenAI clients, prompts, grounded Q&A, map-reduce summaries
├── evals/
│   ├── make_sample_data.py  # Generates the fictional corpus: targets, hard negatives, a scanned page, a 26k-char report
│   ├── questions.json       # 10 labelled questions (EN, MSA, Egyptian, follow-up, unanswerable)
│   ├── run_evals.py         # Retrieval + LLM-as-judge evaluation
│   └── results/             # report.md / report.json from the latest run
├── supabase/
│   └── schema.sql           # Tables, HNSW index, docchat_match_chunks RPC, RLS
├── tests/                 # pytest: loaders, chunking, vector store (fake Supabase), LLM pipeline (fake LLM)
├── Dockerfile
├── constraints-macos-intel.txt  # Version pins for Intel Macs (PyTorch 2.2.2)
├── requirements.txt
└── .env.example
```

## Getting started

### Local

Requirements: Python 3.11+, Tesseract with the Arabic language pack, and a Supabase project.

**Supabase setup (once):**
1. Create a project at [supabase.com](https://supabase.com).
2. Open **SQL Editor**, paste [`supabase/schema.sql`](supabase/schema.sql) and run it. This enables `pgvector` and creates the tables, the HNSW index and the search function.
3. From **Project Settings → API**, copy the project URL and the `service_role` key into `.env`. The key is used server-side only; Row Level Security is enabled with no policies, so the public `anon` key cannot read anything.

```bash
# 1. System dependency for OCR (any one of these)
brew install tesseract tesseract-lang                 # macOS (Apple Silicon has prebuilt bottles)
conda install -c conda-forge tesseract                # any OS, prebuilt, all languages incl. Arabic
# sudo apt install tesseract-ocr tesseract-ocr-ara    # Debian/Ubuntu

# 2. Python environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Configuration
cp .env.example .env        # set SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY and ANTHROPIC_API_KEY
                            # (or LLM_PROVIDER=openai + OPENAI_API_KEY)

# 4. Run
streamlit run app.py
```

The first run downloads the embedding model (~1.1 GB) and the reranker (~2.3 GB) from Hugging Face.

**One-click start/stop on macOS:**
- Double-click `start.command` in Finder. It starts the server and opens the browser once the app is ready.
- Double-click `stop.command`, or close the Terminal window, to stop it.

> **Intel Macs:**
> - PyTorch's last macOS x86_64 build is 2.2.2, which supports Python ≤ 3.12. Use Python 3.11 or 3.12 and install with `pip install -r requirements.txt -c constraints-macos-intel.txt`.
> - On recent macOS versions Homebrew builds Tesseract from source, which can take hours. The conda-forge package installs in minutes.
>
> The app finds `tesseract` on `PATH` or next to the Python interpreter. Set `TESSERACT_CMD` to point elsewhere.

### Docker

```bash
docker build -t docchat .
docker run --rm -p 8501:8501 --env-file .env docchat
```

Open <http://localhost:8501>. The image bundles Tesseract with Arabic and pre-downloads both models; build with `--build-arg PRELOAD_MODELS=0` to skip that. All state lives in Supabase, so the container itself is stateless.

### Tests and evals

```bash
pytest                                   # unit tests (no API keys, no Supabase, no model downloads)
python evals/make_sample_data.py         # regenerate the sample corpus (already committed)
python evals/run_evals.py --retrieval-only   # retrieval metrics only, no API key needed
python evals/run_evals.py                # full evaluation with LLM-as-judge
```

## Design decisions

| Decision | Why |
|---|---|
| **`intfloat/multilingual-e5-base` embeddings** | Strong multilingual retrieval (Arabic and English share one vector space, so Arabic questions retrieve English passages) at 278M parameters, which runs on CPU. The model is trained with asymmetric `query:` / `passage:` prefixes; using them is required for its reported quality, and `config.py` centralises them. |
| **~800-character chunks, 150 overlap** | About 150–200 tokens: small enough that a chunk usually holds a single idea (precise citations, high reranker scores) and large enough to keep a sentence's context. The overlap is built from **whole trailing sentences**, so a fact split across a boundary still appears intact in one chunk and no chunk begins mid-sentence. Chunks never span pages, so every citation has exactly one page number. |
| **Retrieve 20 → rerank → keep 5** | Bi-encoder search is fast and good at recall but coarse at ranking. The `bge-reranker-v2-m3` cross-encoder reads the question and the chunk together, which is more precise but too slow to run over a whole corpus. Running it on 20 candidates and keeping 5 keeps the prompt small. On CPU it is quantised to int8 (about 2× faster, same ranking). See the evaluation results for what it actually bought on this corpus. |
| **Relevance gate on reranker scores** | If the best reranker score is below `MIN_RELEVANCE` (0.02), the bot answers "not found" without calling the LLM, so it cannot hallucinate and costs nothing. The gate uses reranker scores, not cosine similarity. On the eval set, cosine scores of relevant and irrelevant chunks overlapped (0.76–0.88). Reranker scores separated them cleanly: 0.18–0.99 for correct passages, about 0.00 for off-topic questions. |
| **Dialect → MSA query rewriting** | The reranker under-scores Egyptian Arabic. A colloquial question scored 0.009 on its correct passage, which would have tripped the gate. Rewriting the *search query* into MSA raised that to about 0.7. The reply still mirrors the user's own register. |
| **Routing chat-about-chat requests** | "قول التلخيص بالعربي" or "make it shorter" is not a document question. Searching for it returns nothing and wrongly triggers "not found". The query-rewriting step emits a `<<CHAT>>` token for such requests, and the LLM answers from the conversation history alone, with instructions to add no new facts. |
| **`<<NOT_FOUND>>` sentinel** | Gives a machine-checkable refusal instead of free-text phrases. The UI shows a localised message and the eval scores refusals exactly. |
| **Condense-then-retrieve memory** | Retrieving on the raw follow-up ("is there a discount?") misses the subject. Rewriting it with the chat history ("Is there a discount on the Sahab business plan for annual payment?") fixes retrieval. The answer call still receives the recent turns for coherence. |
| **Map-Reduce summaries** | Documents beyond about 24k characters are split into sections and summarised in parallel (map), then merged (reduce, recursively if needed). This scales to long files without truncation. |
| **Supabase (Postgres + pgvector)** | A managed, persistent database instead of a local file store. The app container is stateless, so it can scale or redeploy freely. Search is plain SQL (`ORDER BY embedding <=> query`) behind an RPC with an HNSW index. Metadata filters (collection, selected files) are ordinary `WHERE` clauses, and `ON DELETE CASCADE` keeps documents and chunks consistent. |
| **SHA-256 deduplication** | Content-addressed: the same file under a different name is not re-embedded, and a changed file with the same name is re-indexed. |
| **Per-page OCR fallback** | OCR runs only on pages with almost no text layer, so mixed digital/scanned PDFs stay fast and accurate. |
| **Pluggable LLM provider** | Claude is the default. OpenAI is a separate first-class implementation behind the same `LLMClient` protocol, so the rest of the pipeline is provider-agnostic. |

## Evaluation results

Run on 2026-12-10 with `gpt-4.1-mini` (via `LLM_PROVIDER=openai`) and Supabase. Full report: [`evals/results/report.md`](evals/results/report.md).

**Corpus:**
- Three target documents (PDF with one scanned page, DOCX, TXT).
- Three hard negatives: another company's HR rules, a competing Arabic storage product with different prices, and a 12-page, 26k-character report.
- 58 chunks in total.

**Questions:** 10, covering English, MSA, Egyptian Arabic, a cross-lingual question, a follow-up, an OCR-only answer and 2 unanswerable questions.

| Metric | Result |
|---|---|
| Retrieval hit@5 (correct page among the 5 chunks sent to the LLM) | **100%** (8/8) |
| Retrieval MRR@5, dense only → with reranker | 1.00 → 0.94 |
| Answer accuracy (LLM-as-judge, answerable questions) | **100%** (8/8) |
| Refusal accuracy (unanswerable questions) | **100%** (2/2) |
| Reply in the question's language | **100%** |
| Mean end-to-end latency (Intel i7 laptop, CPU only) | ~9 s |

**Notes on the results:**
- **The reranker did not improve ranking here.** Dense retrieval alone already ranked every correct page first. With the reranker, one Egyptian question (q06) ranked the competitor's "deleted files are kept 60 days" passage 0.01 above the correct "30 days" one. The LLM still answered correctly, because both passages reached it with their file names. On a corpus this small, the reranker's measurable value is the calibrated score that makes the relevance gate work, not ranking.
- **Development fixes the evals caught:**
  - The dialect → MSA rewrite fixed q06, which the first version refused.
  - A missing OCR binary failed q04.
  - Mixed Arabic/English questions were detected as English.
- **Latency:** most of the time is the CPU reranker plus two LLM calls. A GPU, or a smaller reranker via `RERANKER_MODEL`, brings it down sharply.

## Limitations and future work

- **DOCX page numbers are approximate.** DOCX has no fixed layout, so pages come from explicit page breaks and Word's last-rendered-page-break markers. Converting to PDF via LibreOffice would give exact pages.
- **Small eval set.** 10 questions on a synthetic corpus is a smoke test, not a benchmark. A 100% score here says the pipeline works end to end, not that it is perfect. Next steps:
  - A larger labelled set from real documents.
  - Tuning `MIN_RELEVANCE` on a validation split.
  - Measuring whether the reranker earns its latency at scale.
- **Reranker vs. entity names.** The cross-encoder sometimes under-weights which product or company a question is about (q06). Mitigations: metadata-aware prompts, or hybrid BM25 on named entities.
- **CPU latency.** The 568M-parameter reranker dominates response time on a laptop CPU. Options: a GPU, a smaller multilingual reranker, or skipping reranking when the dense top-1 margin is large.
- **No hybrid search.** Adding BM25 alongside dense retrieval would help exact identifiers (invoice numbers, codes).
- **Single-tenant storage.** All users share one `collection`. Multi-user deployments should add Supabase Auth with a `user_id` column and RLS policies, so each user sees only their own documents.
- **OCR quality.** Tesseract handles clean scans well but struggles with handwriting and low-quality Arabic scans. A layout-aware OCR or a vision-capable LLM would do better.
- **Streaming responses** and **token/cost tracking** in the UI.
- **Tables and images** are extracted as plain text; structure-aware table parsing would improve answers about tabular data.
