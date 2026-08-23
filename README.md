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