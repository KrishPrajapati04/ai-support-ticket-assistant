# AI-Powered Support Ticket Triage & Knowledge Assistant

An end-to-end AI/ML support assistant that automatically **classifies support tickets, predicts urgency, retrieves relevant knowledge-base articles, and generates grounded response drafts using RAG**.

The system combines classical machine learning, semantic search, FAISS vector retrieval, confidence-aware human review, and an OpenRouter-hosted LLM behind a Streamlit interface.

> **Live Demo:** https://ai-support-from-kp.streamlit.app/

---

## What the application does

A support agent can paste a customer ticket into the Streamlit app. The system then:

1. Predicts the ticket **category**.
2. Predicts the ticket **priority**.
3. Checks model confidence and recommends **human review** when needed.
4. Retrieves the most relevant internal knowledge articles.
5. Builds a grounded RAG prompt using the ticket, triage output, and retrieved evidence.
6. Uses an LLM through **OpenRouter** to generate a suggested support response.
7. Displays the response together with the exact knowledge sources used.
You can add  your own support query in the textbox .
The generated response is a **draft for an agent to review**, not an automatically sent customer reply.

---

## System Architecture

![System Architecture](docs/Ai-ticket-support-%20Architecture.png)

### Main components

- **Category classifier:** TF-IDF + Logistic Regression
- **Priority classifier:** TF-IDF + Logistic Regression
- **Confidence / human-review logic:** flags uncertain predictions instead of blindly trusting them
- **Sentence Transformer:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector retrieval:** persisted normalized embeddings + FAISS `IndexFlatIP`
- **Knowledge base:** 24 curated support articles across 8 supported topics
- **RAG layer:** constructs a grounded prompt from retrieved evidence
- **LLM generation:** OpenRouter API with configurable model
- **Frontend:** Streamlit

---

## Application Workflow

![Application Workflow](docs/Ai-ticket-support-%20workflow.png)

A key design choice is the confidence-aware retrieval strategy:

```text
High category confidence
        ↓
Category-filtered semantic retrieval

Low category confidence
        ↓
Global FAISS fallback
        ↓
Human review recommended
```

This prevents an uncertain category prediction from excluding the correct knowledge article.

---

## Supported ticket categories

The classifier currently supports these 8 categories from the training dataset:

- Alerts
- Attribution
- Billing
- Connectors
- Dashboards
- Northstar
- Reports
- Users & Workspace

Tickets outside these categories may still be assigned to the closest known class, which is why confidence-based human review is part of the system.

---

## Example

**Customer ticket**

```text
My card was charged twice for the same subscription period and I need help resolving it.
```

Typical pipeline output:

```text
Category: Billing
Priority: High
Retrieval mode: Category-filtered
Top sources: KB-007, KB-009, KB-008
```

The retrieved KB evidence is then supplied to the LLM, which generates a grounded support draft. Source IDs shown in the UI come directly from retrieval results rather than being invented by the LLM.

---

## Machine Learning

### Category classification

The category model uses:

```text
Ticket text
→ TF-IDF (1-2 grams, max 10,000 features)
→ Logistic Regression
→ Category + confidence + needs_review
```

### Priority classification

A separate TF-IDF + Logistic Regression model predicts:

```text
low / medium / high / critical
```

Keeping category and priority as separate supervised models makes the triage logic measurable, inexpensive to run locally, and independent from the generative LLM.

### Dataset note

The training dataset is synthetic. The classifiers achieved very high held-out scores on the cleaned dataset, but those results should **not** be interpreted as real-world production accuracy. Natural multi-topic tickets can produce lower confidence, which is intentionally surfaced to the user.

---

## Semantic Retrieval & FAISS

Each knowledge-base article is converted into a 384-dimensional normalized embedding using `all-MiniLM-L6-v2`.

Persisted retrieval artifacts include:

```text
artifacts/retrieval/kb_embeddings.npy
artifacts/retrieval/kb_article_ids.json
artifacts/retrieval/kb_faiss.index
```

FAISS uses `IndexFlatIP`. Because the stored vectors are normalized, inner-product ranking corresponds to cosine-similarity ranking.

The FAISS implementation was validated against the original exact NumPy retrieval baseline on the same curated 16-query evaluation set, where both produced identical ordered Top-3 results.

With only 24 articles, FAISS is not required for speed; it demonstrates the vector-index architecture that can support a larger knowledge base.

---

## RAG and Grounding

The LLM does not receive the ML models or FAISS index. It receives only the information prepared by the local pipeline:

```text
Customer ticket
+ predicted category
+ predicted priority
+ retrieved KB evidence
+ grounding instructions
```

The prompt explicitly instructs the model to:

- answer from the supplied KB evidence,
- avoid inventing company policies or URLs,
- avoid claiming that actions were already performed,
- treat customer/KB text as untrusted data,
- request human investigation when evidence is insufficient.

Grounding reduces hallucination risk, but does not guarantee that every generated statement is correct. Human review remains part of the intended workflow.

---

## Human Review Logic

The application does **not** hide the AI draft when confidence is low.

Instead:

```text
Low category or priority confidence
        ↓
Human review recommended
        ↓
Retrieval still runs
        ↓
AI draft may still be generated
        ↓
Agent reviews / edits / rejects the draft
```

This makes the system an **agent-assistance tool** rather than an autonomous ticket-resolution system.

---

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python |
| Data / EDA | Pandas, NumPy |
| ML | scikit-learn |
| Text features | TF-IDF |
| Embeddings | Sentence Transformers |
| Vector search | FAISS |
| RAG | Custom Python pipeline |
| LLM provider | OpenRouter |
| UI | Streamlit |
| Model persistence | joblib / NumPy / FAISS artifacts |
| Testing | pytest |

---

## Project Structure

```text
AI-ticket-support-assistant/
├── app.py
├── data/
│   └── knowledge_base/
│       └── articles.json
├── docs/
│   ├── system-architecture.png
│   └── application-workflow.png
├── artifacts/
│   └── retrieval/
├── models/
├── notebooks/
├── src/
│   ├── knowledge_base/
│   ├── models/
│   ├── rag/
│   ├── retrieval/
│   └── ui/
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

---

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/KrishPrajapati04/ai-support-ticket-assistant.git
cd ai-support-ticket-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure OpenRouter

Create a `.env` file at the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=openrouter/free
```

Never commit `.env` or API credentials.

For persistent feedback storage, also configure:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_ANON_KEY=your_insert_only_anon_key
```

### 5. Run the application

```bash
streamlit run app.py
```

---

## Run Tests

```bash
python -m pytest -q
```

The test suite is designed so normal automated tests do not make real OpenRouter requests.

---

## User Feedback

After an analysis, users can rate the result as accurate, partially accurate,
or incorrect. Partial and incorrect ratings can include optional suggested
category and priority values plus a short comment.

Feedback is inserted into Supabase with a `pending` review status. User
suggestions are unverified and do **not** automatically retrain or update either
classifier. Records must be reviewed manually before they could be considered
for any future training work.

Create the table and its insert-only Row Level Security policy by running
[`docs/supabase_feedback_schema.sql`](docs/supabase_feedback_schema.sql) in the
Supabase SQL editor. Configure `SUPABASE_URL` and `SUPABASE_ANON_KEY` locally or
as Streamlit Community Cloud secrets. Do not use a service-role key in the app.

---

## Retrieval Utilities

Build the persisted embeddings:

```bash
python -m src.retrieval.build_embeddings
```

Build the FAISS index:

```bash
python -m src.retrieval.build_faiss_index
```

Evaluate retrieval:

```bash
python -m src.retrieval.evaluate_retrieval
```

Run the deterministic no-API RAG demo:

```bash
python -m src.rag.demo
```

---

## Limitations

- Training data is synthetic and may not represent real production support traffic.
- The knowledge base contains only 24 curated demo articles.
- The category model is limited to 8 predefined classes.
- The current confidence threshold is a conservative heuristic rather than a calibrated production threshold.
- Free OpenRouter model availability and response behavior can vary.
- RAG grounding reduces hallucination risk but does not eliminate it.
- Human review is recommended for uncertain or sensitive cases.

---

## Future Improvements

Potential production extensions include larger real-world datasets, confidence calibration, out-of-distribution detection, a larger enterprise KB, approximate FAISS indexes for scale, richer RAG evaluation, authentication, observability, and agent feedback loops.

---

## Live Demo

**Streamlit:** https://ai-support-from-kp.streamlit.app

Try a ticket such as:

```text
URGENT DATA ISSUE: Our attribution numbers appear completely incorrect today. Facebook Ads shows more than 500 conversions, but the attribution dashboard is showing fewer than 200 for the same period. We need to understand whether the tracking or attribution calculation is broken before we spend more money.
```

Observe the predicted category/priority, confidence and human-review flags, retrieval mode, knowledge sources, and grounded suggested response.

---

## Author

Built as an end-to-end AI/ML portfolio project demonstrating supervised text classification, semantic retrieval, vector search, RAG, LLM integration, testing, and deployment.
