"""
Policy & Contract Q&A  —  citation-grounded RAG chatbot
Run with:   streamlit run app.py
"""
import json
import math
import re
from collections import Counter

import requests
import streamlit as st
from pypdf import PdfReader

# ============================================================
# Settings
# ============================================================
CHUNK_WORDS = 375        # about 500 tokens (1 word ≈ 1.33 tokens)
OVERLAP_WORDS = 75       # about 100 tokens of overlap
TOP_K = 4                # passages sent to the model
MIN_COVERAGE = 0.34      # share of question keywords that must appear in the best passage
NOT_FOUND = "Not found in document"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

# ============================================================
# Sample document (fictional) so the app works straight away
# ============================================================
SAMPLE_NAME = "Kestrel Analytics Employee Handbook (sample).pdf"
SAMPLE_PAGES = [
"""KESTREL ANALYTICS PVT. LTD. — EMPLOYEE HANDBOOK (FICTIONAL SAMPLE)
Version 3.2, effective 1 April 2026

1. Introduction
This handbook explains the policies that apply to all employees of Kestrel Analytics Pvt. Ltd. ("the Company"). Where this handbook and an individual employment contract differ, the employment contract prevails. Questions about this handbook should be raised with the Human Resources (HR) team.

2. Employment Basics
2.1 Probation. All new employees serve a probation period of six (6) months from their date of joining. The probation period may be extended once, by up to three months, if the manager and HR agree that more time is needed to assess performance.
2.2 Confirmation. On successful completion of probation, the employee receives a written confirmation letter from HR.
2.3 Working hours. Standard working hours are 9:30 AM to 6:00 PM, Monday to Friday, including a one-hour lunch break.
2.4 Notice period. During probation, either party may end employment with 15 days' written notice. After confirmation, the notice period is 60 days. The Company may, at its discretion, pay salary in lieu of notice.""",
"""3. Leave Policy
3.1 Earned leave. Full-time employees accrue paid earned leave from the first day of employment at the rate of 1.5 days per month, which is 18 days per calendar year. Unused earned leave may be carried forward to the next year, up to a maximum balance of 30 days. Any balance above 30 days lapses on 31 December.
3.2 Sick leave. Employees receive 10 days of paid sick leave per calendar year. Sick leave cannot be carried forward. A medical certificate is required for sick leave of more than two consecutive working days.
3.3 Casual leave. Employees receive 6 days of casual leave per calendar year for personal matters. Casual leave cannot be taken for more than 2 consecutive days.
3.4 Parental leave. Eligible employees receive 26 weeks of paid maternity leave. Paternity leave is 10 working days, to be taken within three months of the child's birth or adoption.
3.5 Applying for leave. Leave requests are submitted through the HR portal. Earned leave must be requested at least 7 days in advance, except in emergencies. Sick leave should be reported to the manager on the first day of absence.""",
"""4. Remote Work
4.1 Eligibility. Confirmed employees may work remotely for up to two days per week with their manager's approval. Remote work is not available during the probation period.
4.2 Expectations. Employees working remotely must be reachable on the Company's chat and video tools during standard working hours and must work from a secure, private location.

5. Travel and Expenses
5.1 Claims. Business expenses must be submitted through the expense portal with original receipts within 30 days of the expense being incurred. Claims submitted later than 30 days may be rejected.
5.2 Air travel. Economy class is used for all flights shorter than six hours. Business class for longer flights requires approval from a Director.
5.3 Meals. The meal allowance for domestic business travel is Rs 1,200 per day. Alcohol is not reimbursable.
5.4 Advances. Travel advances may be requested from Finance at least 5 working days before the trip and must be settled within 15 days of returning.""",
"""6. Information Security
6.1 Passwords. Passwords for Company systems must be at least 12 characters long and must not be reused across systems. Multi-factor authentication (MFA) is mandatory for email and all cloud tools.
6.2 Devices. Company laptops must have full-disk encryption enabled and must be locked when unattended.
6.3 Incidents. Any suspected security incident, including a lost device or a phishing email that was clicked, must be reported to the security team at security@kestrel.example within 24 hours.

7. Code of Conduct
7.1 Gifts. Employees must declare to HR any gift from a client or vendor valued above Rs 5,000. Cash gifts must never be accepted.
7.2 Conflicts of interest. Employees must disclose any outside employment or business interest that could conflict with their duties.

8. Grievances
8.1 Raising a grievance. Employees may raise a grievance in writing with HR within 30 days of the event concerned.
8.2 Resolution. HR will acknowledge the grievance within 3 working days and aims to resolve it within 15 working days.""",
]

EXAMPLES = [
    "How many days of earned leave do employees get?",
    "When is a medical certificate needed for sick leave?",
    "What is the CEO's salary?",
]

# 10 answerable + 5 unanswerable questions about the sample handbook
EVAL_QUESTIONS = [
    {"q": "How many days of earned leave do full-time employees get per year?", "answerable": True, "keywords": ["18"]},
    {"q": "How much unused earned leave can be carried forward?", "answerable": True, "keywords": ["30"]},
    {"q": "When is a medical certificate required for sick leave?", "answerable": True, "keywords": ["two|2"]},
    {"q": "How long is paid maternity leave?", "answerable": True, "keywords": ["26"]},
    {"q": "How many days per week can a confirmed employee work remotely?", "answerable": True, "keywords": ["two|2"]},
    {"q": "What is the deadline for submitting expense claims?", "answerable": True, "keywords": ["30"]},
    {"q": "How long is the probation period?", "answerable": True, "keywords": ["six|6"]},
    {"q": "What is the minimum password length for company systems?", "answerable": True, "keywords": ["12"]},
    {"q": "How soon must a suspected security incident be reported?", "answerable": True, "keywords": ["24"]},
    {"q": "What is the notice period after confirmation?", "answerable": True, "keywords": ["60"]},
    {"q": "What is the CEO's annual salary?", "answerable": False},
    {"q": "Does the company offer employee stock options?", "answerable": False},
    {"q": "How many public holidays are there each year?", "answerable": False},
    {"q": "What is the dress code for the office?", "answerable": False},
    {"q": "How much is the bonus for referring a candidate who gets hired?", "answerable": False},
]

# ============================================================
# Ingestion: parse -> chunk
# ============================================================
STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this it its can do
does did what which who whom how when where why much many any all my me i we our you your their there if than then
about into per after before during under over not no""".split())


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def terms(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def parse_pdf(file):
    """Return a list of page texts from an uploaded PDF."""
    pages = []
    for page in PdfReader(file).pages:
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append(text)
    return pages


def chunk_pages(pages, doc_name):
    """Split each page into ~500-token chunks with ~100-token overlap. Page numbers are kept."""
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for page_no, text in enumerate(pages, start=1):
        words = text.split(" ")
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS]).strip()
            if piece:
                chunks.append({"doc": doc_name, "page": page_no, "text": piece})
            if start + CHUNK_WORDS >= len(words):
                break
    return chunks


# ============================================================
# Index: BM25 keyword search (pure Python, no extra installs)
# ============================================================
class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tfs = [Counter(terms(c["text"])) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if chunks else 1
        self.df = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())

    def search(self, question, k=TOP_K):
        q_terms = list(dict.fromkeys(terms(question)))
        n = len(self.chunks)
        if not n or not q_terms:
            return [], q_terms
        k1, b = 1.5, 0.75
        results = []
        for i, tf in enumerate(self.tfs):
            score, matched = 0.0, 0
            for w in q_terms:
                f = tf.get(w, 0)
                if not f:
                    continue
                matched += 1
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self.lens[i] / self.avg))
            if score > 0:
                results.append({"chunk": self.chunks[i], "score": score, "coverage": matched / len(q_terms)})
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:k], q_terms


# ============================================================
# Answer generation with three anti-hallucination guards
# ============================================================
def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def quote_supported(quote, chunk_text):
    """Guard 3: the model's quote must really be in the cited passage."""
    q, c = norm(quote), norm(chunk_text)
    if len(q.split()) < 3:
        return False
    if q in c:
        return True
    q_words, c_words = q.split(), set(c.split())
    return len(q_words) >= 5 and sum(w in c_words for w in q_words) / len(q_words) >= 0.9


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[C{i}] ({h['chunk']['doc']}, page {h['chunk']['page']})\n{h['chunk']['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"""You answer questions about a policy or contract using ONLY the numbered context passages below.
Rules:
1. Use only facts explicitly stated in the passages. No outside knowledge, no assumptions, no guessing.
2. If the passages do not contain the answer, set "found" to false.
3. If they do, write a concise answer (1-3 sentences), list the passage numbers you used, and copy ONE short quote (5-40 words) word-for-word from a cited passage that supports the answer.

Reply with only this JSON object:
{{"found": true or false, "answer": "string", "citations": [1], "quote": "exact words from the passage"}}

Context passages:

{context}

Question: {question}"""


def call_groq(prompt, api_key):
    r = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": GROQ_MODEL,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def not_found(reason):
    return {"not_found": True, "reason": reason}


def extractive_answer(hits, q_terms):
    """Used when no API key is set: return the best-matching sentence from the best passage."""
    chunk = hits[0]["chunk"]
    wanted = set(q_terms)
    best, best_n = "", 0
    for s in re.split(r"(?<=[.!?])\s+|\n+", chunk["text"]):
        n = sum(w in wanted for w in terms(s))
        if len(s.strip()) > 20 and n > best_n:
            best, best_n = s.strip(), n
    if not best or best_n < max(1, math.ceil(len(q_terms) * 0.34)):
        return not_found("No sentence matched the question closely enough.")
    return {"not_found": False, "extractive": True, "answer": best, "quote": best,
            "sources": [dict(chunk, coverage=hits[0]["coverage"])]}


def answer_question(index, question, api_key):
    hits, q_terms = index.search(question)

    # Guard 1: retrieval gate — decline without calling the model
    if not hits or hits[0]["coverage"] < MIN_COVERAGE:
        return not_found("No passage matched closely enough, so the app declines instead of guessing.")

    if not api_key:
        return extractive_answer(hits, q_terms)

    # Guard 2: strict prompt
    out = call_groq(build_prompt(question, hits), api_key)
    if not out.get("found") or not isinstance(out.get("answer"), str) or NOT_FOUND.lower() in out["answer"].lower():
        return not_found("Relevant-looking passages were retrieved, but none of them contained the answer.")

    cites = []
    for n in out.get("citations", []):
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= len(hits) and n not in cites:
            cites.append(n)
    if not cites:
        return not_found("The model's answer cited no source passage, so it was rejected.")

    # Guard 3: the quote must be found word-for-word in a cited passage
    quote = str(out.get("quote", ""))
    holder = next((n for n in cites if quote_supported(quote, hits[n - 1]["chunk"]["text"])), None)
    if holder is None:
        return not_found("The model's supporting quote could not be found in the cited passage, so the answer was rejected.")

    order = [holder] + [n for n in cites if n != holder]
    return {
        "not_found": False,
        "answer": re.sub(r"\[C\d+\]", "", out["answer"]).strip(),
        "quote": quote,
        "sources": [dict(hits[n - 1]["chunk"], coverage=hits[n - 1]["coverage"]) for n in order],
    }


# ============================================================
# Streamlit UI
# ============================================================
st.set_page_config(page_title="Policy Q&A", page_icon="📄", layout="wide")

ss = st.session_state
if "docs" not in ss:
    ss.docs = {SAMPLE_NAME: SAMPLE_PAGES}
    ss.history = []


def get_index():
    chunks = []
    for name, pages in ss.docs.items():
        chunks += chunk_pages(pages, name)
    return BM25Index(chunks), len(chunks)


def highlight(text, quote):
    """Return the passage as Markdown with the quoted part in bold."""
    words = re.findall(r"[A-Za-z0-9]+", quote)
    safe = text.replace("*", "\\*").replace("_", "\\_")
    if len(words) >= 3:
        m = re.search(r"[^A-Za-z0-9]+".join(map(re.escape, words)), safe, re.I)
        if m:
            return safe[:m.start()] + "**" + m.group(0) + "**" + safe[m.end():]
    return safe


def render_answer(res):
    if res["not_found"]:
        st.warning(f"**{NOT_FOUND}**")
        st.caption(res["reason"])
        return
    st.markdown(f"{res['answer']}  \n`page {res['sources'][0]['page']}`")
    if res.get("extractive"):
        st.caption("Passage-only mode (no API key): this is the closest sentence from the document, not a written answer.")
    with st.expander(f"Sources ({len(res['sources'])})", expanded=True):
        for i, s in enumerate(res["sources"]):
            st.markdown(f"**{s['doc']} — page {s['page']}** · {round(s['coverage'] * 100)}% of key terms matched")
            st.markdown("> " + (highlight(s["text"], res["quote"]) if i == 0 else s["text"]).replace("\n", "\n> "))


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    for f in uploads or []:
        if f.name not in ss.docs:
            try:
                pages = parse_pdf(f)
                if not any(p.strip() for p in pages):
                    st.error(f"{f.name} has no selectable text (scanned image?). Run OCR first.")
                else:
                    ss.docs[f.name] = pages
            except Exception as e:
                st.error(f"Couldn't read {f.name}: {e}")

    for name in list(ss.docs):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"✅ **{name}**  \n{len(ss.docs[name])} pages · indexed and ready")
        if c2.button("✕", key="rm_" + name, help="Remove"):
            del ss.docs[name]
            st.rerun()
    if SAMPLE_NAME not in ss.docs and st.button("Load sample handbook again"):
        ss.docs[SAMPLE_NAME] = SAMPLE_PAGES
        st.rerun()
    st.caption("Pages are split into ~500-token chunks with 100-token overlap and indexed locally.")

    st.divider()
    st.header("Answer model")
    api_key = st.text_input("Groq API key (optional)", type="password",
                            help="Free key from console.groq.com. Without it, the app shows the best-matching passage.")
    st.caption("✅ Answers written by Llama 3.1 (Groq)" if api_key else "ℹ️ Passage-only mode")

index, n_chunks = get_index()

st.title("📄 Policy & Contract Q&A")
st.caption("Answers come only from the uploaded documents, with the page number and quoted source passage. "
           "If the answer isn't there, it says **Not found in document**.")

tab_ask, tab_eval, tab_how = st.tabs(["Ask", "Evaluation (15 questions)", "How it works"])

# ---------- Ask tab ----------
with tab_ask:
    if not ss.docs:
        st.info("Upload a PDF in the sidebar to start.")
    else:
        st.write("Try an example:")
        cols = st.columns(len(EXAMPLES))
        clicked = None
        for c, ex in zip(cols, EXAMPLES):
            if c.button(ex):
                clicked = ex

        for msg in ss.history:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_answer(msg["content"])

        question = st.chat_input("Ask about this document") or clicked
        if question:
            ss.history.append({"role": "user", "content": question})
            try:
                res = answer_question(index, question, api_key)
            except requests.HTTPError as e:
                res = not_found(f"The answer model returned an error ({e.response.status_code}). Check your API key.")
            except Exception as e:
                res = not_found(f"Couldn't reach the answer model: {e}")
            ss.history.append({"role": "assistant", "content": res})
            st.rerun()

        if ss.history and st.button("Clear chat"):
            ss.history = []
            st.rerun()

# ---------- Evaluation tab ----------
with tab_eval:
    st.write("15 questions on the sample handbook: 10 answerable and 5 unanswerable. "
             "A **hallucination** is an answer to an unanswerable question. Rate = hallucinations ÷ 15.")
    if st.button("Run evaluation", type="primary"):
        eval_index = BM25Index(chunk_pages(SAMPLE_PAGES, SAMPLE_NAME))
        rows = []
        bar = st.progress(0.0)
        for i, item in enumerate(EVAL_QUESTIONS, start=1):
            try:
                r = answer_question(eval_index, item["q"], api_key)
            except Exception as e:
                r = not_found(f"Error: {e}")
            if item["answerable"]:
                if r["not_found"]:
                    outcome = "Falsely declined"
                elif all(re.search(rf"\b({k})\b", r["answer"], re.I) for k in item["keywords"]):
                    outcome = "Correct"
                else:
                    outcome = "Answered, check"
            else:
                outcome = "Correctly declined" if r["not_found"] else "Hallucinated"
            rows.append({
                "#": i,
                "Question": item["q"],
                "Type": "Answerable" if item["answerable"] else "Unanswerable",
                "Result": outcome,
                "Page": "–" if r["not_found"] else str(r["sources"][0]["page"]),
                "Answer": NOT_FOUND if r["not_found"] else r["answer"],
            })
            bar.progress(i / len(EVAL_QUESTIONS))

        correct = sum(r["Result"] == "Correct" for r in rows)
        false_decl = sum(r["Result"] == "Falsely declined" for r in rows)
        good_decl = sum(r["Result"] == "Correctly declined" for r in rows)
        halluc = sum(r["Result"] == "Hallucinated" for r in rows)
        rate = halluc / len(rows) * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Answerable, correct", f"{correct}/10")
        c2.metric("Answerable, falsely declined", f"{false_decl}/10")
        c3.metric("Unanswerable, declined", f"{good_decl}/5")
        c4.metric("Hallucination rate", f"{rate:.1f}%")
        st.dataframe(rows, hide_index=True)
        st.success(f"Built a citation-grounded RAG system; correctly declined {good_decl} of 5 out-of-scope "
                   f"questions with a hallucination rate of {rate:.1f}% on a 15-question test set.")

# ---------- How it works tab ----------
with tab_how:
    st.markdown(f"""
**Pipeline**
```
PDF ──pypdf──▶ page text ──▶ ~500-token chunks (100 overlap, page number kept) ──▶ BM25 index
Question ──▶ top {TOP_K} chunks ──┬─ too few keywords match ──▶ Not found (no model call)
                                 └─ strict prompt ──▶ LLM ──▶ JSON {{found, answer, citations, quote}}
                                       └─▶ quote checked against cited chunk ──▶ answer + sources
```
**Three guards against made-up answers**
1. **Retrieval gate.** If fewer than {int(MIN_COVERAGE * 100)}% of the question's keywords appear in the best passage, the app declines without asking the model.
2. **Strict prompt.** The model may use only the numbered passages and must return `found: false` when they don't contain the answer.
3. **Quote check.** The model must copy a word-for-word quote from a passage it cites. Answers whose quote isn't in the document are rejected.

Currently indexed: **{len(ss.docs)} document(s), {n_chunks} chunks.**
""")
