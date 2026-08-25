import json
from collections import Counter

import numpy as np

from src.retrieval.article_text import DEFAULT_KB_PATH
from src.retrieval.semantic_retriever import (
    retrieve_articles,
    retrieve_articles_category_aware,
    retrieve_articles_faiss,
)


RETRIEVAL_EVALUATION_CASES = [
    {
        "query": (
            "The alert should have triggered when sales dropped, "
            "but nobody received any notification."
        ),
        "expected_article_id": "KB-002",
    },
    {
        "query": (
            "I'm getting the same alert notification several "
            "times and want to stop the duplicates."
        ),
        "expected_article_id": "KB-003",
    },
    {
        "query": (
            "Conversions are being credited to the wrong "
            "marketing campaign."
        ),
        "expected_article_id": "KB-004",
    },
    {
        "query": (
            "Our GA4 conversion numbers have not updated "
            "with the latest data."
        ),
        "expected_article_id": "KB-005",
    },
    {
        "query": (
            "My card was charged twice for the same "
            "subscription period."
        ),
        "expected_article_id": "KB-007",
    },
    {
        "query": (
            "I need a PDF copy of the invoice from "
            "last month's payment."
        ),
        "expected_article_id": "KB-008",
    },
    {
        "query": (
            "The Salesforce integration says authorization "
            "expired and needs to be connected again."
        ),
        "expected_article_id": "KB-010",
    },
    {
        "query": (
            "Customer information from our integration has "
            "stopped updating since yesterday."
        ),
        "expected_article_id": "KB-011",
    },
    {
        "query": (
            "Every chart on the dashboard is empty even "
            "though we should have data."
        ),
        "expected_article_id": "KB-013",
    },
    {
        "query": (
            "The dashboard loads, but all of the numbers "
            "are from yesterday."
        ),
        "expected_article_id": "KB-014",
    },
    {
        "query": (
            "Our main Northstar metric is showing an "
            "unexpected value today."
        ),
        "expected_article_id": "KB-017",
    },
    {
        "query": (
            "A teammate can view Northstar but cannot "
            "change its configuration."
        ),
        "expected_article_id": "KB-018",
    },
    {
        "query": (
            "I want the weekly performance report to be "
            "automatically emailed every Monday."
        ),
        "expected_article_id": "KB-019",
    },
    {
        "query": (
            "The scheduled report never arrived in "
            "the recipient's inbox."
        ),
        "expected_article_id": "KB-021",
    },
    {
        "query": (
            "I invited a new employee but they never "
            "received the workspace invitation."
        ),
        "expected_article_id": "KB-022",
    },
    {
        "query": (
            "A user is in the workspace but doesn't have "
            "permission to edit the dashboard."
        ),
        "expected_article_id": "KB-023",
    },
]


NOTEBOOK_REFERENCE = {
    "category_correct": 12,
    "category_accuracy": 0.75,
    "needs_review_count": 7,
    "confident_count": 9,
    "correct_confident_count": 9,
    "confident_accuracy": 1.0,
    "incorrect_caught_by_review": 4,
    "global_top_1_correct": 16,
    "global_top_3_correct": 16,
    "hybrid_top_1_correct": 16,
    "hybrid_top_3_correct": 16,
    "category_filtered_count": 9,
    "global_fallback_count": 7,
}


def _summarize_retrieval(
    evaluation_rows: list[dict],
) -> dict:
    total = len(evaluation_rows)

    top_1_correct = sum(
        row["top_1_correct"]
        for row in evaluation_rows
    )
    top_3_correct = sum(
        row["top_3_correct"]
        for row in evaluation_rows
    )

    return {
        "total_queries": total,
        "top_1_correct": top_1_correct,
        "top_1_accuracy": top_1_correct / total,
        "top_3_correct": top_3_correct,
        "top_3_accuracy": top_3_correct / total,
        "top_1_misses": [
            row
            for row in evaluation_rows
            if not row["top_1_correct"]
        ],
        "top_3_misses": [
            row
            for row in evaluation_rows
            if not row["top_3_correct"]
        ],
    }


def evaluate_retrieval() -> dict:
    """Run the notebook evaluation cases through production retrieval."""

    with open(
        DEFAULT_KB_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        articles = json.load(file)

    article_topic_lookup = {
        article["article_id"]: article["topic"]
        for article in articles
    }

    global_rows = []
    faiss_rows = []
    parity_rows = []
    hybrid_rows = []
    category_rows = []

    for test_case in RETRIEVAL_EVALUATION_CASES:
        query = test_case["query"]
        expected_id = test_case[
            "expected_article_id"
        ]
        expected_topic = article_topic_lookup[
            expected_id
        ]

        global_results = retrieve_articles(
            query,
            top_k=3,
        )
        global_ids = [
            result["article_id"]
            for result in global_results
        ]
        global_scores = [
            result["score"]
            for result in global_results
        ]

        global_rows.append({
            "query": query,
            "expected_article_id": expected_id,
            "retrieved_article_ids": global_ids,
            "top_1_correct": global_ids[0] == expected_id,
            "top_3_correct": expected_id in global_ids,
        })

        faiss_results = retrieve_articles_faiss(
            query,
            top_k=3,
        )
        faiss_ids = [
            result["article_id"]
            for result in faiss_results
        ]
        faiss_scores = [
            result["score"]
            for result in faiss_results
        ]

        faiss_rows.append({
            "query": query,
            "expected_article_id": expected_id,
            "retrieved_article_ids": faiss_ids,
            "top_1_correct": faiss_ids[0] == expected_id,
            "top_3_correct": expected_id in faiss_ids,
        })

        score_differences = [
            abs(numpy_score - faiss_score)
            for numpy_score, faiss_score in zip(
                global_scores,
                faiss_scores,
            )
        ]

        parity_rows.append({
            "query": query,
            "numpy_article_ids": global_ids,
            "faiss_article_ids": faiss_ids,
            "top_1_id_match": global_ids[0] == faiss_ids[0],
            "top_3_order_match": global_ids == faiss_ids,
            "scores_close": bool(
                np.allclose(
                    global_scores,
                    faiss_scores,
                    rtol=1e-6,
                    atol=1e-6,
                )
            ),
            "maximum_score_difference": max(
                score_differences,
                default=0.0,
            ),
        })

        hybrid_result = (
            retrieve_articles_category_aware(
                query,
                top_k=3,
            )
        )
        hybrid_ids = [
            result["article_id"]
            for result in hybrid_result["results"]
        ]

        hybrid_rows.append({
            "query": query,
            "expected_article_id": expected_id,
            "retrieved_article_ids": hybrid_ids,
            "search_mode": hybrid_result["search_mode"],
            "top_1_correct": hybrid_ids[0] == expected_id,
            "top_3_correct": expected_id in hybrid_ids,
        })

        predicted_topic = hybrid_result[
            "predicted_category"
        ]
        needs_review = hybrid_result[
            "category_needs_review"
        ]

        category_rows.append({
            "query": query,
            "expected_topic": expected_topic,
            "predicted_topic": predicted_topic,
            "confidence": hybrid_result[
                "category_confidence"
            ],
            "needs_review": needs_review,
            "correct": predicted_topic == expected_topic,
        })

    global_metrics = _summarize_retrieval(
        global_rows
    )
    faiss_metrics = _summarize_retrieval(
        faiss_rows
    )
    hybrid_metrics = _summarize_retrieval(
        hybrid_rows
    )

    parity_metrics = {
        "total_queries": len(parity_rows),
        "top_1_id_matches": sum(
            row["top_1_id_match"]
            for row in parity_rows
        ),
        "top_3_order_matches": sum(
            row["top_3_order_match"]
            for row in parity_rows
        ),
        "scores_close_count": sum(
            row["scores_close"]
            for row in parity_rows
        ),
        "maximum_score_difference": max(
            row["maximum_score_difference"]
            for row in parity_rows
        ),
        "score_tolerance": {
            "relative": 1e-6,
            "absolute": 1e-6,
        },
        "mismatches": [
            row
            for row in parity_rows
            if not (
                row["top_1_id_match"]
                and row["top_3_order_match"]
                and row["scores_close"]
            )
        ],
    }
    parity_metrics["all_queries_match"] = (
        not parity_metrics["mismatches"]
    )

    search_mode_counts = Counter(
        row["search_mode"]
        for row in hybrid_rows
    )

    category_correct = sum(
        row["correct"]
        for row in category_rows
    )
    needs_review_count = sum(
        row["needs_review"]
        for row in category_rows
    )
    confident_rows = [
        row
        for row in category_rows
        if not row["needs_review"]
    ]
    correct_confident_count = sum(
        row["correct"]
        for row in confident_rows
    )
    incorrect_caught_by_review = sum(
        not row["correct"] and row["needs_review"]
        for row in category_rows
    )

    category_metrics = {
        "correct": category_correct,
        "total_queries": len(category_rows),
        "accuracy": category_correct / len(category_rows),
        "needs_review_count": needs_review_count,
        "confident_count": len(confident_rows),
        "correct_confident_count": correct_confident_count,
        "confident_accuracy": (
            correct_confident_count / len(confident_rows)
        ),
        "incorrect_caught_by_review": (
            incorrect_caught_by_review
        ),
        "incorrect_predictions": [
            row
            for row in category_rows
            if not row["correct"]
        ],
    }

    hybrid_metrics["category_filtered_count"] = (
        search_mode_counts["category_filtered"]
    )
    hybrid_metrics["global_fallback_count"] = (
        search_mode_counts["global_fallback"]
    )

    actual_reference_values = {
        "category_correct": category_metrics["correct"],
        "category_accuracy": category_metrics["accuracy"],
        "needs_review_count": category_metrics[
            "needs_review_count"
        ],
        "confident_count": category_metrics["confident_count"],
        "correct_confident_count": category_metrics[
            "correct_confident_count"
        ],
        "confident_accuracy": category_metrics[
            "confident_accuracy"
        ],
        "incorrect_caught_by_review": category_metrics[
            "incorrect_caught_by_review"
        ],
        "global_top_1_correct": global_metrics["top_1_correct"],
        "global_top_3_correct": global_metrics["top_3_correct"],
        "hybrid_top_1_correct": hybrid_metrics["top_1_correct"],
        "hybrid_top_3_correct": hybrid_metrics["top_3_correct"],
        "category_filtered_count": hybrid_metrics[
            "category_filtered_count"
        ],
        "global_fallback_count": hybrid_metrics[
            "global_fallback_count"
        ],
    }

    differences = {
        name: {
            "notebook": NOTEBOOK_REFERENCE[name],
            "production": actual_value,
        }
        for name, actual_value in actual_reference_values.items()
        if actual_value != NOTEBOOK_REFERENCE[name]
    }

    return {
        "category": category_metrics,
        "global_retrieval": global_metrics,
        "faiss_global_retrieval": faiss_metrics,
        "numpy_faiss_parity": parity_metrics,
        "hybrid_retrieval": hybrid_metrics,
        "notebook_comparison": {
            "matches": not differences,
            "differences": differences,
        },
    }


if __name__ == "__main__":
    evaluation = evaluate_retrieval()

    print(
        json.dumps(
            evaluation,
            indent=2,
        )
    )
