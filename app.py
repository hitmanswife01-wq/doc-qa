"""Document Q&A web app, with an abbreviation-index tool.

Run with:  streamlit run app.py
"""
import os
from pathlib import Path

import requests
import streamlit as st

import abbrev
import rag

st.set_page_config(page_title="Input to AI", page_icon="💬", layout="centered")

def setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets (cloud), then env vars (local)."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml at all
        pass
    return os.getenv(name, default)


API_KEY = setting("LLM_API_KEY", "ollama")
HOSTED = API_KEY != "ollama"  # a real key means we're using a hosted provider


@st.cache_data(ttl=600, show_spinner=False)
def cached_models(url: str, key: str) -> list[str]:
    try:
        return rag.list_models(url, key)
    except requests.RequestException:
        return []


# ---------------- Sidebar: model settings ----------------
with st.sidebar:
    st.header("Model settings")
    if HOSTED:
        # Never let visitors change the URL: the API key would be sent to it.
        base_url = setting("LLM_BASE_URL")
        st.caption(f"Model server: `{base_url}`")
    else:
        base_url = st.text_input(
            "LLM server URL (OpenAI-compatible)",
            value=setting("LLM_BASE_URL", "http://localhost:11434/v1"),
            help="Default is a local Ollama server. vLLM, LM Studio and llama.cpp also work.",
        )
    models = cached_models(base_url, API_KEY)
    allowed = [m.strip() for m in setting("LLM_ALLOWED_MODELS").split(",") if m.strip()]
    if allowed and models:
        models = [m for m in allowed if m in models] or models
    default_model = setting("LLM_MODEL", "llama3.2")
    if models:
        idx = models.index(default_model) if default_model in models else 0
        model = st.selectbox("Model", models, index=idx)
        st.success(f"Connected — {len(models)} model(s) available")
    else:
        model = st.text_input("Model", value=default_model)
        st.warning(
            "Can't reach the model server. Check the API key in the app's secrets."
            if HOSTED
            else "Can't reach the LLM server. Is Ollama running? (`ollama serve`)"
        )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Document excerpts sent to the model (Q&A)", 1, 10, 4)


@st.cache_data(show_spinner="Reading document…")
def load_document(name: str, data: bytes):
    text = rag.clean_text(rag.extract_text(name, data))
    return text, rag.chunk_text(text)


CONNECT_HELP = (
    "Please try again in a moment."
    if HOSTED
    else "Start Ollama (`ollama serve`) and pull a model (`ollama pull llama3.2`)."
)

st.title("Input to AI")
qa_tab, abbr_tab = st.tabs(["Ask a question", "Abbreviation index"])

# ======================= Tab 1: question answering =======================
with qa_tab:
    with st.form("qa_form"):
        question = st.text_input("Enter your question:")
        upload = st.file_uploader("Upload attachment:", type=rag.SUPPORTED_TYPES)
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question.strip():
            st.error("Please enter a question.")
            st.stop()

        context = None
        if upload is not None:
            try:
                text, chunks = load_document(upload.name, upload.getvalue())
            except Exception as e:  # corrupt or unreadable file
                st.error(f"Couldn't read **{upload.name}**: {e}")
                st.stop()
            if not text:
                st.warning(
                    f"No text found in **{upload.name}** (it may be a scanned PDF). "
                    "Answering without the document."
                )
            else:
                context = rag.retrieve(question, chunks, k=top_k)
                st.caption(
                    f"📄 {upload.name} — {len(text.split()):,} words, "
                    f"{len(chunks)} chunk(s); {len(context)} sent to the model."
                )

        st.header("AI Response:")
        messages = rag.build_messages(question, context)
        try:
            st.write_stream(rag.stream_chat(base_url, model, messages, temperature, api_key=API_KEY))
        except requests.ConnectionError:
            st.error(f"Couldn't connect to the LLM server at `{base_url}`. {CONNECT_HELP}")
        except Exception as e:
            st.error(f"Error from the model: {e}")

        if context:
            with st.expander("Document excerpts used as context"):
                for i, c in enumerate(context, start=1):
                    st.markdown(f"**Excerpt {i}**")
                    st.text(c)

# ======================= Tab 2: abbreviation index =======================
with abbr_tab:
    st.write(
        "Upload one or more articles. The model reads each article in full and "
        "lists every abbreviation defined as *full term (ABBR)*."
    )
    with st.form("abbr_form"):
        files = st.file_uploader(
            "Upload articles:", type=rag.SUPPORTED_TYPES, accept_multiple_files=True
        )
        use_llm = st.checkbox(
            "Use the LLM (recommended). Untick for a fast rule-based index only.",
            value=True,
        )
        show_source = st.checkbox("Show how each entry was found", value=False)
        go = st.form_submit_button("Generate abbreviation index")

    if go:
        if not files:
            st.error("Please upload at least one article.")
            st.stop()

        def ask(msgs):
            return rag.chat(base_url, model, msgs, temperature=0.0, api_key=API_KEY, json_mode=True)

        all_txt = []
        for f in files:
            st.subheader(f"Abbreviation index: {f.name}")
            try:
                text, _ = load_document(f.name, f.getvalue())
            except Exception as e:
                st.error(f"Couldn't read **{f.name}**: {e}")
                continue
            if not text:
                st.warning(f"No text found in **{f.name}** (it may be a scanned PDF).")
                continue

            # Bigger chunks than Q&A: fewer model calls, and definitions rarely split.
            chunks = rag.chunk_text(abbrev.prepare_text(text), chunk_words=600, overlap=60)
            bar = st.progress(0.0, text=f"Reading {f.name}…")
            try:
                rows = abbrev.build_index(
                    text,
                    chunks,
                    ask=ask if use_llm else None,
                    progress=lambda i, n: bar.progress(i / n, text=f"Chunk {i} of {n}"),
                )
            except requests.ConnectionError:
                st.error(f"Couldn't connect to the LLM server at `{base_url}`. {CONNECT_HELP}")
                st.stop()
            bar.empty()

            if not rows:
                st.info("No abbreviation definitions found.")
                continue
            st.markdown(
                "\n".join(
                    f"- **{a}**: {t}" + (f"  _({s})_" if show_source else "")
                    for a, t, s in rows
                )
            )
            body = abbrev.format_index(rows, title=f.name)
            all_txt.append(body)
            st.download_button(
                "Download this index (.txt)",
                body,
                file_name=f"{Path(f.name).stem}_abbreviations.txt",
                key=f"dl_{f.name}",
            )

        if len(all_txt) > 1:
            st.download_button(
                "Download all indexes (.txt)",
                "\n\n".join(all_txt),
                file_name="abbreviation_indexes.txt",
                key="dl_all",
            )
