# Document Q&A ("Input to AI")

A Streamlit web app that answers a question with an open-source LLM. You can
attach a document (TXT, PDF, Word .docx, or HTML) and the model uses it as context.

## How it works

1. **Extract**: the uploaded file is turned into plain text
   (`pypdf` for PDF, `python-docx` for Word, including tables, and
   `BeautifulSoup` for HTML, with scripts and styles removed).
2. **Chunk**: the text is split into overlapping ~250-word chunks.
3. **Retrieve**: the chunks most relevant to the question are picked with BM25
   keyword scoring, so long documents still fit in the model's context window.
4. **Generate**: the question and those excerpts go to an open-source LLM
   served locally, and the answer streams back to the page.
   With no document, the question is sent on its own with a plain prompt.

## Abbreviation index (second tab)

Upload one or more articles and click **Generate abbreviation index**. Each
article gets a list in the form `• WDC: weighted degree centrality`, sorted
alphabetically, with a .txt download for each article and one for all of them.

Unlike Q&A, this mode reads the **whole** article, because definitions can be
anywhere in it:

1. **LLM pass**: the article is split into ~600-word chunks. The model gets each
   chunk with an instruction to return the defined abbreviations as JSON.
2. **Grounding check**: an LLM answer is kept only if both the abbreviation and
   the full term actually appear in the article, so made-up expansions are dropped.
3. **Rule-based pass**: the Schwartz & Hearst (2003) algorithm also scans for
   `full term (ABBR)` patterns. It catches anything a small model misses.
4. **Merge and clean**: duplicates are combined, plurals are normalised
   (`PRIs` → `PRI: public research institute`), a capital letter that only
   starts a sentence is lowered (`Age of organization` → `age of organization`),
   and proper names keep their capitals.

PDF artefacts such as hyphenated line breaks (`organ-ization`) and ligatures are
repaired before extraction. Citations like `(Burt, 1992)` and equation numbers
like `(4)` are ignored.

## Setup

```bash
# 1. Install Ollama (https://ollama.com) and pull an open-source model
ollama pull llama3.2          # or: mistral, qwen2.5, gemma2, phi3 ...

# 2. Install Python dependencies (Python 3.9+)
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Then open http://localhost:8501.

## Deploy to the internet (free)

An online app can't reach Ollama on your laptop, so the deployed version calls an
open-source model hosted by **Groq**, which runs Meta's Llama models with a free
tier. Hosting is on **Streamlit Community Cloud**, which is also free. It takes
about 10 minutes.

1. **Get a Groq API key.** Sign in at https://console.groq.com/keys, click
   *Create API Key*, and copy the key (it starts with `gsk_`).
2. **Put the code on GitHub.** Create a new repository, e.g. `doc-qa`, at
   https://github.com/new. Then click *uploading an existing file* and drag in
   everything from this folder: `app.py`, `rag.py`, `abbrev.py`,
   `requirements.txt`, `README.md`, `.gitignore` and the `.streamlit` folder.
   **Never upload a file containing your key.**
3. **Deploy.** Go to https://share.streamlit.io, sign in with GitHub, click
   *Create app → Deploy a public app from GitHub*, and fill in:
   - Repository: `your-username/doc-qa`, Branch: `main`, Main file: `app.py`
   - App URL: choose a name, e.g. `osu-doc-qa` → `https://osu-doc-qa.streamlit.app`
   - *Advanced settings → Secrets*: paste the contents of
     `.streamlit/secrets.toml.example`, with your real key in place of the placeholder.
4. Click **Deploy**. The first build takes 2–5 minutes, and then the app is live.

To update the app later, change the files on GitHub and it redeploys automatically.

**Safety notes for the public app**
- The key lives only in Streamlit's encrypted secrets. When a key is set, the
  server address is hidden and can't be changed, so visitors can't redirect
  requests and capture the key.
- Groq's free tier has rate limits. The app waits and retries automatically
  when it hits one, so a long article's abbreviation index may just take longer.
- Apps on the free plan go to sleep after a period with no visitors, and wake
  up when someone opens the link.

## Configuration

The sidebar lets you change the server URL, model, temperature and the number of
excerpts sent. You can also set defaults with environment variables:

| Variable       | Default                     |
|----------------|-----------------------------|
| `LLM_BASE_URL` | `http://localhost:11434/v1` |
| `LLM_MODEL`    | `llama3.2`                  |
| `LLM_API_KEY`  | *(none; set it for hosted providers like Groq)* |
| `LLM_ALLOWED_MODELS` | *(all; comma-separated list to restrict the menu)* |

These can also go in `.streamlit/secrets.toml` (see `secrets.toml.example`).

Any **OpenAI-compatible** server works in place of Ollama, for example vLLM
(`http://localhost:8000/v1`), LM Studio (`http://localhost:1234/v1`) or
llama.cpp's `llama-server`.

## Files

- `app.py`: the Streamlit interface
- `abbrev.py`: abbreviation-index logic (LLM pass, grounding check, Schwartz-Hearst rules)
- `rag.py`: text extraction, chunking, retrieval, prompt building, and the LLM call
- `requirements.txt`: Python dependencies

## Limitations

- Scanned (image-only) PDFs contain no text layer. The app warns you and answers
  without the document. You would need OCR to read them.
- Older binary `.doc` files aren't supported. Save them as `.docx` first.
- Retrieval matches keywords. A question worded very differently from the
  document may pull weaker excerpts. You can open the "Document excerpts used
  as context" panel to see exactly what the model received.
