# AI-Powered Support Ticket Triage & Knowledge Assistant

An AI/ML project for automatically classifying customer support tickets,
predicting their priority, retrieving relevant knowledge-base articles,
and generating grounded support-response suggestions.

## Status

Project currently under development.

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