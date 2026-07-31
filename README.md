# RAG-Based Document Q&A Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions about
an uploaded PDF using semantic search + Gemini, with source-chunk citations
shown for every answer.

## How it works

1. **Extract** — pulls raw text out of the uploaded PDF (`pypdf`)
2. **Chunk** — splits the text into overlapping ~500-character chunks so
   context isn't cut off mid-sentence
3. **Embed** — converts each chunk into a vector using a free local
   embedding model (`sentence-transformers`, `all-MiniLM-L6-v2`)
4. **Index** — stores the vectors in a FAISS index for fast similarity search
5. **Retrieve** — on each question, embeds the question and finds the
   top-3 most similar chunks
6. **Generate** — sends the question + retrieved chunks to Gemini, which
   answers using only that context (reducing hallucination vs. asking
   Gemini directly)

## Setup

1. **Get a free Gemini API key**
   Go to https://aistudio.google.com/apikey and create a key (no cost for
   the free tier, which is enough for demo/resume purposes).

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Note: the first run will download the embedding model (~90MB), so it
   needs an internet connection once.

3. **Run the app**
   ```bash
   streamlit run app.py
   ```
   This opens the app in your browser (usually at http://localhost:8501).

4. **Use it**
   - Paste your Gemini API key into the sidebar
   - Upload a PDF (a syllabus, research paper, report — anything text-based)
   - Ask a question — the answer + the exact source chunks it was based on
     will be shown

## Notes for your resume / interview prep

- The API key is only kept in the browser session — it's never written to
  disk, so this is safe to demo without exposing your key in code.
- If you want to swap Gemini for a fully offline/free setup, you can
  replace `generate_answer()` with a local model (e.g. via `transformers`),
  though answer quality will typically be lower than Gemini's.
- To measure real retrieval quality for your resume (rather than an
  unverified accuracy claim), try writing 10-15 test questions with known
  answers from your test PDF, and track how often the correct chunk shows
  up in the top-3 retrieved results. That's a real, defensible metric you
  can quote (e.g. "retrieved the correct source chunk in 12/15 test
  questions").

## Security & Privacy

This app includes several mitigations, not just warnings:

| Risk | Mitigation in this app |
|---|---|
| Document content leaves your machine (sent to Gemini API) | **Active consent gate** — an explicit warning + checkbox must be acknowledged before the upload UI even appears; this isn't a passive banner, it blocks the app until agreed to |
| PII accidentally sent to the API | Optional PII redaction toggle (on by default) strips likely emails, phone numbers, and ID/card-like number patterns from chunks before they're sent |
| Prompt injection via malicious PDF content | Context is wrapped in `<document_context>` tags with an explicit system instruction telling the model to treat it as data, never as instructions to obey |
| API key exposure | Key is entered via a masked `type="password"` field, held only in Streamlit's in-memory session state, never written to disk or logged |
| Oversized/abusive uploads | Files over 15MB are rejected; documents are capped at 400 chunks before embedding |
| Stale session data | "Clear session data" button in the sidebar wipes all in-memory state on demand, including consent — re-acknowledgment is required after clearing |

**What this does NOT fully solve** (be upfront about these if asked in an interview):
- PII redaction is regex-based and best-effort — it will miss unusual formats and isn't a substitute for not uploading sensitive documents in the first place
- Prompt-injection mitigation reduces but doesn't eliminate the risk; a sufficiently obfuscated injection could still get through, since the underlying model ultimately decides how to weigh instructions
- Once your key is in Gemini's request, standard Google API data-handling terms apply — read them if you plan to use this beyond a demo

## Project structure

```
rag_chatbot/
├── app.py              # main Streamlit app
├── requirements.txt    # dependencies
└── README.md           # this file
```
