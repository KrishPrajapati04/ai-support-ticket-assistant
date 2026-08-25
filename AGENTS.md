# Project Instructions

This is a portfolio-quality AI Support Ticket Triage & Knowledge Assistant.

## Development style

- Work incrementally.
- Do not implement future phases unless explicitly requested.
- Preserve the existing project structure.
- Do not modify trained model behavior unless requested.
- Never modify files in data/raw or data/processed.
- Do not retrain models unless explicitly requested.
- Prefer simple readable Python suitable for a final-year engineering student.
- Avoid unnecessary abstractions and frameworks.
- Add or update pytest tests for production code.
- Run relevant tests after every change.
- Do not commit or push unless explicitly requested.

## Explanation requirements

After completing a task, report:
1. Files created or modified.
2. What each change does.
3. Commands/tests run.
4. Test results.
5. Any design decisions or assumptions.

For important code, explain the flow in beginner-friendly terms.

## Current architecture

Ticket
→ Category classifier
→ Priority classifier
→ Semantic knowledge-base retrieval
→ RAG response generation

Category and priority predictors already exist under src/models/.

Knowledge-base articles are stored in:
data/knowledge_base/articles.json

Semantic retrieval uses:
sentence-transformers/all-MiniLM-L6-v2

Do not break existing tests.