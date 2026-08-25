# AI-Powered Support Ticket Triage & Knowledge Assistant

An AI/ML project for automatically classifying customer support tickets,
predicting their priority, retrieving relevant knowledge-base articles,
and generating grounded support-response suggestions.

## Status

Project currently under development. A local Streamlit application is available
for the completed triage, retrieval, and response-generation workflow.

## Run the Streamlit App

Create and activate a Python virtual environment, install the dependencies,
and configure the project-root `.env` file from `.env.example`:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in `.env`. The API key is used
only by the existing OpenRouter client and is never displayed by the app.

The visible workflow is:

```text
Ticket -> triage -> knowledge retrieval -> AI suggested response -> sources
       -> human-review signal
```

The interface includes synthetic example tickets, category and priority model
confidence, review flags, retrieval details, structured KB sources, and a
suggested response draft. If OpenRouter is unavailable or not configured,
triage and retrieval remain visible while generation is reported as unavailable.

The training dataset is synthetic and the 24-article knowledge base is a
curated demonstration resource. Generated responses are drafts, not final
answers; human review remains important. Availability of OpenRouter free models
can vary. This command runs the app locally and does not represent a completed
deployment.

## Current Progress

### Category Classification

The project currently includes an automated support-ticket topic classifier.

#### Input

The classifier uses a combined ticket text representation containing the
ticket subject and body.

#### Model Pipeline

```text
Ticket Text
    ↓
TF-IDF Vectorization
    ↓
Balanced Logistic Regression
    ↓
Topic Prediction + Confidence
```

The TF-IDF vectorizer uses up to 10,000 unigram and bigram features.

Supported Topics
alerts
attribution
billing
connectors
dashboards
northstar
reports
users_workspace
Model Evaluation

The final category classifier achieved approximately:

Accuracy: 99.82%
Macro Precision: 99.86%
Macro Recall: 99.80%
Macro F1-score: 99.83%

The evaluation was performed using a stratified 80/20 train-test split.

Before the final evaluation, duplicate ticket-text records were removed so
that identical ticket text could not occur in both the training and test
sets.

Confidence-Based Review

The predictor also returns a confidence score.

Predictions below the current confidence threshold of 60% are marked for
human review instead of being treated as reliable automatic routing
decisions.

Note: The current dataset is synthetic. Model performance on real-world
support-ticket data may be lower and would require additional validation.


### Priority Classification

The project also includes an automated support-ticket priority classifier.

#### Input

The classifier uses the combined ticket subject and body stored as
`Ticket_Text`.

#### Model Pipeline

```text
Ticket Text
    ↓
TF-IDF Vectorization
    ↓
Balanced Logistic Regression
    ↓
Priority Prediction + Confidence
```

The priority classifier uses a separate TF-IDF vectorizer with up to
10,000 unigram and bigram features.

Supported Priorities
critical
high
medium
low
Model Evaluation

The final balanced priority classifier achieved approximately:

Accuracy: 99.84%
Macro Precision: 99.81%
Macro Recall: 99.91%
Macro F1-score: 99.86%
Critical Recall: 100%
High Recall: 100%

The evaluation uses a stratified 80/20 train-test split.
Duplicate ticket texts were removed before splitting, and no identical
ticket text appears in both the training and test sets.

No conflicting priority labels were found for identical ticket text.

Additional Validation

Because the dataset is synthetic and the evaluation scores are unusually
high, additional checks were performed.

The model was inspected for obvious priority-label leakage, and phrases
such as "high priority", "medium priority", and "low priority" were not
present in the ticket text.

Custom same-topic tests were also used to verify that the model changes
priority based on urgency signals rather than assigning one fixed priority
to each ticket topic.

Confidence-Based Review

The priority predictor returns a confidence score and marks predictions
below the current 60% confidence threshold for human review.

Note: The current dataset is synthetic and highly structured.
Performance on real-world support-ticket data may be lower and would
require additional validation.

### Semantic Knowledge-Base Retrieval

The project includes semantic retrieval over a demonstration knowledge base
of 24 curated support articles. Article titles, summaries, content, and tags
are converted into embeddings with
`sentence-transformers/all-MiniLM-L6-v2`. Each embedding has 384 dimensions.

Article embeddings are normalized, generated ahead of time, and persisted in
`artifacts/retrieval/kb_embeddings.npy`. The matching article IDs are stored in
exact row order in `artifacts/retrieval/kb_article_ids.json`, allowing every
retrieved embedding row to resolve back to its article metadata.

At runtime, only the incoming query is embedded and normalized. Retrieval uses
dot-product similarity, which is equivalent to cosine similarity for normalized
vectors. NumPy exact similarity search remains the transparent reference
baseline. A persisted FAISS `IndexFlatIP` provides the vector-index
implementation and performs the same exact, non-approximate search.

Two retrieval modes are available:

- **Global retrieval:** searches all knowledge-base articles.
- **Confidence-aware hybrid retrieval:** searches only the predicted category
  when the category classifier does not require review. Low-confidence category
  predictions use global retrieval as a fallback so an uncertain category does
  not exclude the correct article.

#### Retrieval Evaluation

The production retriever reproduces the notebook evaluation results:

| Evaluation | Top-1 | Top-3 |
| --- | ---: | ---: |
| NumPy global retrieval | 16/16 | 16/16 |
| FAISS `IndexFlatIP` global retrieval | 16/16 | 16/16 |
| Confidence-aware hybrid retrieval | 16/16 | 16/16 |

FAISS and NumPy were verified to return the same Top-1 IDs, ordered Top-3 IDs,
and numerically equivalent scores across all 16 evaluation queries. FAISS is
not needed for speed with only 24 articles; it demonstrates the vector-index
architecture used when scaling to a larger knowledge base.

On the same queries, the category classifier was correct for 12/16 queries.
Seven queries were below the confidence threshold, and `needs_review` caught
all four incorrect category predictions.

These results come from a small, curated evaluation of 16 paraphrased queries
against a 24-article demonstration knowledge base. They should not be
interpreted as production-level accuracy. Approximate FAISS indexes such as
IVF, HNSW, and PQ are not implemented.

#### Useful Commands

```bash
# Build or refresh the persisted article embeddings
python -m src.retrieval.build_embeddings

# Build the exact FAISS index from persisted embeddings
python -m src.retrieval.build_faiss_index

# Compare NumPy and FAISS with the real-model retrieval evaluation
python -m src.retrieval.evaluate_retrieval

# Run the full test suite
python -m pytest -v
```

### Grounded RAG Support Assistant

The reusable assistant pipeline now connects local triage and retrieval to
OpenRouter for final response generation:

```text
Ticket
    -> Category and priority prediction
    -> Confidence-aware FAISS retrieval
    -> Grounded knowledge-base context
    -> OpenRouter LLM
    -> Suggested response, sources, and human-review signal
```

The classifiers, embedding model, and FAISS retrieval run locally. OpenRouter
is used only to generate the final support text. The model is configured with
`OPENROUTER_MODEL`; `openrouter/free` is suitable for development and demos.
Keep the API key in the ignored project-root `.env` file, using `.env.example`
as the safe configuration template.

The prompt instructs the model to use only retrieved KB evidence and treats
ticket and article text as untrusted data. Canonical sources are constructed
programmatically from retrieval results rather than generated by the LLM.
Low-confidence category or priority predictions trigger human review. Provider
failures also trigger review while preserving completed triage, retrieval, and
source results.

Automated tests inject deterministic fake LLM clients and never call external
APIs. A no-API end-to-end demo is available:

```bash
python -m src.rag.demo
```

Limitations remain: the training data is synthetic, the KB contains only 24
curated demonstration articles, and free OpenRouter model availability and
behavior can vary. Grounding reduces hallucination risk but cannot guarantee
zero hallucinations, so human review remains important. Deployment is not
implemented yet.
