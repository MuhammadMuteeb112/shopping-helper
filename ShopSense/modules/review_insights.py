from collections import Counter

from nltk.util import bigrams

from modules.preprocessing import preprocess_text
from modules.sentiment_analysis import LABELS, predict_multiple_reviews


def classify_reviews(reviews, model):
    classified = reviews.copy()
    classified["sentiment"] = predict_multiple_reviews(reviews.review_text, model)
    return classified


def get_review_statistics(reviews):
    ratings = reviews.rating.dropna()
    answers = reviews.recommended.dropna()
    labels = reviews.sentiment.dropna()
    stats = {
        "total_reviews": len(reviews),
        "rated_reviews": len(ratings),
        "average_rating": float(ratings.mean()) if len(ratings) else None,
        "classified_reviews": len(labels),
        "recommendation_percentage": 100 * float(answers.mean()) if len(answers) else None,
    }
    for label in LABELS:
        count = int((labels == label).sum())
        stats[label + "_count"] = count
        stats[label + "_percentage"] = 100 * count / len(labels) if len(labels) else None
    return stats


def common_terms(reviews, label, limit):
    counts = Counter()
    for text in reviews.loc[reviews.sentiment == label, "review_text"]:
        words = preprocess_text(text).split()
        counts.update(words)
        counts.update(" ".join(pair) for pair in bigrams(words))
    return counts.most_common(limit)


def get_common_positive_terms(reviews, limit=10):
    return common_terms(reviews, "positive", limit)


def get_common_negative_terms(reviews, limit=10):
    return common_terms(reviews, "negative", limit)


def get_product_review_insights(product_id, reviews, model=None, include_terms=True):
    selected = reviews[reviews.product_id == product_id]
    if "sentiment" not in selected:
        selected = classify_reviews(selected, model)
    stats = get_review_statistics(selected)
    if include_terms:
        stats["positive_terms"] = get_common_positive_terms(selected)
        stats["negative_terms"] = get_common_negative_terms(selected)
    return stats
