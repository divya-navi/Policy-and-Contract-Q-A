# Policy & Contract Q&A — Citation-Grounded RAG Chatbot

Upload a policy or contract PDF and ask questions about it. Every answer shows the **page number** and the
**quoted source passage**. If the answer isn't in the document, the app replies **"Not found in document"**
instead of guessing.

**Author:** [Your Name] · [USN]
**Institute:** Ramaiah Institute of Technology, Bengaluru — Information Science & Engineering
**Course:** [Course name and code]

## Problem
HR, legal and compliance teams get the same questions about long documents (leave policy, vendor contracts,
security policies) again and again. A chatbot that makes up answers is a legal risk, so every answer must be
grounded in the source document.

## Features
- PDF upload (several documents at once), parsed with `pypdf`
- Chunking: ~500 tokens per chunk with ~100-token overlap; page numbers kept
- BM25 retrieval of the top 4 passages
- Strict "answer only from context, else say not found" prompt
- Chat box with an expandable source panel and the supporting quote highlighted
- Built-in evaluation: 15 questions (10 answerable, 5 unanswerable) with hallucination rate
- Preloaded sample handbook (fictional), so the app works immediately

## How it avoids hallucination
1. **Retrieval gate:** if too few of the question's keywords appear in the best passage, the app declines without calling the model.
2. **Strict prompt:** the model may use only the numbered passages and must return `found: false` when they don't contain the answer.
3. **Quote check:** the model must copy a word-for-word quote from a passage it cites; answers whose quote isn't in the document are rejected.

## Pipeline
```
PDF ──pypdf──▶ page text ──▶ ~500-token chunks (100 overlap, page kept) ──▶ BM25 index
Question ──▶ top 4 chunks ──┬─ too few keywords match ──▶ Not found (no model call)
                            └─ strict prompt ──▶ LLM ──▶ JSON {found, answer, citations, quote}
                                  └─▶ quote checked against cited chunk ──▶ answer + sources
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

**Answer model (optional):** paste a free Groq API key (console.groq.com) into the sidebar to get answers
written by Llama 3.1. Without a key, the app runs in passage-only mode and shows the best-matching sentence
from the document.

## Screenshots
![Ask tab](screenshots/ask.png)
![Evaluation tab](screenshots/evaluation.png)

## Evaluation
Open the **Evaluation** tab and click **Run evaluation**.

| Metric | Result |
|---|---|
| Answerable answered correctly | 10 / 10 |
| Answerable falsely declined | 0 / 10 |
| Unanswerable correctly declined | 5 / 5 |
| Hallucination rate | 0 / 15 = 0.0% |

Built a citation-grounded RAG system; correctly declined 5 of 5 out-of-scope questions with a
hallucination rate of 0.0% on a 15-question test set.

## Tech stack
Python · Streamlit · pypdf · BM25 (pure Python) · Groq API (Llama 3.1, optional)

## Limitations
- Scanned PDFs need OCR first (they have no text layer).
- Keyword retrieval can miss questions phrased with very different words from the document.
- Answer grading uses expected keywords, so answers marked "check" are reviewed by hand.
