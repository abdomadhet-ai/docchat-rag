"""Streamlit UI: upload documents, summarise them, and chat with grounded, cited answers."""

from __future__ import annotations

import logging

import streamlit as st

from config import settings
from llm import Answer, LLMClient, LLMError, ask, detect_language, get_llm, summarize_document
from loaders import SUPPORTED_EXTENSIONS, DocumentLoadError
from vectorstore import VectorStore, VectorStoreError, ingest_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "httpcore", "hpack"):  # one line per HTTP request otherwise
    logging.getLogger(noisy).setLevel(logging.WARNING)

st.set_page_config(page_title="DocChat — RAG over your files", page_icon="📄", layout="wide")


# ----------------------------------------------------------------------------- cached resources


@st.cache_resource(show_spinner="Connecting to Supabase…")
def get_store() -> VectorStore:
    return VectorStore()


@st.cache_resource(show_spinner="Loading embedding & reranking models (first run downloads them)…")
def warm_models() -> bool:
    from retrieval import get_reranker
    from vectorstore import get_embedder

    get_embedder()
    get_reranker()
    return True


def get_llm_or_error() -> LLMClient | None:
    try:
        return get_llm()
    except LLMError as exc:
        st.error(str(exc))
        return None


# ----------------------------------------------------------------------------- rendering helpers


def is_rtl(text: str) -> bool:
    return detect_language(text) == "ar"


def render_text(text: str) -> None:
    if is_rtl(text):
        st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{text}\n\n</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


def render_sources(answer: Answer) -> None:
    if not answer.found or not answer.citations:
        return
    with st.expander(f"Sources · المصادر ({len(answer.citations)})"):
        for c in answer.citations:
            st.markdown(f"**[{c.number}] {c.file_name}** — page {c.page_number} · relevance {c.score:.2f}")
            direction = "rtl" if is_rtl(c.snippet) else "ltr"
            st.markdown(
                f'<blockquote dir="{direction}" style="font-size:0.9em">{_escape(c.snippet)}</blockquote>',
                unsafe_allow_html=True,
            )


def _escape(text: str) -> str:
    import html

    return html.escape(text).replace("\n", "<br>")


# ----------------------------------------------------------------------------- state

state = st.session_state
state.setdefault("messages", [])  # [{"role", "content", "answer"?}]
state.setdefault("processed_uploads", set())  # (name, size) already ingested this session

SUMMARY_LANGUAGES = {"auto": "Same as document · نفس لغة الملف", "ar": "العربية", "en": "English"}

try:
    store = get_store()
    documents = store.list_documents()
except VectorStoreError as exc:
    st.error(str(exc))
    st.info("Setup: create a Supabase project, run `supabase/schema.sql` in its SQL editor, "
            "then set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in `.env`.")
    st.stop()

# Load the embedding + reranking models once per server, up front, so the first question isn't slow.
warm_models()

# ----------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("📁 Documents · الملفات")
    provider_model = settings.anthropic_model if settings.llm_provider == "anthropic" else settings.openai_model
    st.caption(f"LLM: `{settings.llm_provider}/{provider_model}`")

    uploads = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    for upload in uploads or []:
        key = (upload.name, upload.size)
        if key in state.processed_uploads:
            continue
        with st.spinner(f"Indexing {upload.name}…"):
            try:
                result = ingest_file(store, upload.name, upload.getvalue())
            except (DocumentLoadError, VectorStoreError) as exc:
                st.error(str(exc))
            except Exception:  # unexpected: keep the app alive and log the traceback
                logging.exception("Indexing failed for %s", upload.name)
                st.error(f"Unexpected error while indexing '{upload.name}'. See logs for details.")
            else:
                if result.already_indexed:
                    st.info(f"'{upload.name}' was indexed before — reusing stored embeddings.")
                else:
                    ocr_note = f" ({result.ocr_pages} page(s) via OCR)" if result.ocr_pages else ""
                    st.success(f"Indexed '{upload.name}': {result.num_chunks} chunks{ocr_note}.")
        state.processed_uploads.add(key)

    documents = store.list_documents()
    st.divider()
    summary_language = st.radio(
        "Summary language · لغة الملخص",
        options=list(SUMMARY_LANGUAGES),
        format_func=SUMMARY_LANGUAGES.get,
        horizontal=True,
    )
    if not documents:
        st.info("No documents yet. Upload a file to start. · ارفع ملف عشان نبدأ.")
    selected_hashes: list[str] = []
    for doc in documents:
        col_check, col_sum, col_del = st.columns([6, 2, 1])
        with col_check:
            if st.checkbox(f"{doc.file_name}", value=True, key=f"sel-{doc.file_hash}", help=f"{doc.num_chunks} chunks"):
                selected_hashes.append(doc.file_hash)
        with col_sum:
            summarize_clicked = st.button("لخّص", key=f"sum-{doc.file_hash}", help="Summarise this file")
        with col_del:
            if st.button("🗑", key=f"del-{doc.file_hash}", help="Remove from index"):
                try:
                    store.delete_document(doc.file_hash)
                except VectorStoreError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        if summarize_clicked:
            try:
                summary = store.get_summary(doc.file_hash, summary_language)
            except VectorStoreError as exc:
                st.error(str(exc))
                summary = None
            if summary is None and (llm := get_llm_or_error()) is not None:
                with st.status(f"Summarising {doc.file_name}…", expanded=False) as status:
                    try:
                        summary = summarize_document(
                            llm,
                            store.get_document_chunks(doc.file_hash),
                            language=None if summary_language == "auto" else summary_language,
                            on_progress=status.write,
                        )
                    except (LLMError, VectorStoreError) as exc:
                        status.update(label="Summary failed", state="error")
                        st.error(str(exc))
                    else:
                        try:
                            store.save_summary(doc.file_hash, summary, summary_language)
                        except VectorStoreError as exc:  # summary still shown, just not cached
                            st.warning(str(exc))
                        status.update(label="Summary ready", state="complete")
            if summary:
                # The summary becomes part of the chat, so follow-ups ("translate it", "explain point 2") work.
                title = f"📝 ملخص: {doc.file_name}" if is_rtl(summary) else f"📝 Summary: {doc.file_name}"
                state.messages.append({"role": "assistant", "content": f"**{title}**\n\n{summary}"})

    st.divider()
    if st.button("Clear chat · مسح المحادثة", use_container_width=True):
        state.messages = []
        st.rerun()

# ----------------------------------------------------------------------------- main area

st.title("📄 DocChat")
st.caption("Ask questions about your files in Arabic or English. Answers come only from the documents, with sources.")

for message in state.messages:
    with st.chat_message(message["role"]):
        render_text(message["content"])
        if message.get("answer"):
            render_sources(message["answer"])

placeholder = "Ask about your files… · اسأل عن ملفاتك…"
if question := st.chat_input(placeholder, disabled=not documents):
    if not selected_hashes:
        st.warning("Select at least one document in the sidebar. · اختار ملف واحد على الأقل.")
        st.stop()
    with st.chat_message("user"):
        render_text(question)

    history = [{"role": m["role"], "content": m["content"]} for m in state.messages]
    state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        llm = get_llm_or_error()
        if llm is None:
            st.stop()
        with st.spinner("Thinking… · بفكّر…"):
            try:
                answer = ask(llm, store, question, history=history, file_hashes=selected_hashes)
            except (LLMError, VectorStoreError) as exc:
                st.error(str(exc))
                state.messages.pop()  # don't keep an unanswered question in the memory
                st.stop()
        render_text(answer.text)
        render_sources(answer)
        if answer.standalone_question and answer.standalone_question != question:
            st.caption(f"Interpreted as: {answer.standalone_question}")
    state.messages.append({"role": "assistant", "content": answer.text, "answer": answer})
