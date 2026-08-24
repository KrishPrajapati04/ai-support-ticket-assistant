# Knowledge Base Schema

The knowledge base contains curated support documentation used by the
retrieval and RAG components of the AI Support Ticket Assistant.

Knowledge-base records are stored in:

`data/knowledge_base/articles.json`

## Article Schema

Each article contains:

- `article_id`: Unique and stable article identifier.
- `title`: Human-readable support article title.
- `topic`: Support topic associated with the article.
- `summary`: Short explanation of the issue covered.
- `content`: Detailed troubleshooting or support instructions.
- `tags`: Keywords associated with the article.

## Supported Topics

The `topic` field must use one of the same topic labels used by the
category classifier:

- alerts
- attribution
- billing
- connectors
- dashboards
- northstar
- reports
- users_workspace

## Example

```json
{
  "article_id": "KB-001",
  "title": "Troubleshooting Blank Dashboards",
  "topic": "dashboards",
  "summary": "Steps for diagnosing dashboards that fail to display charts or metrics.",
  "content": "Detailed support instructions go here.",
  "tags": [
    "dashboard",
    "blank dashboard",
    "charts",
    "metrics"
  ]
}