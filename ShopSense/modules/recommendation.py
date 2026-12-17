import numpy as np
import pandas as pd

import config
from modules.review_insights import get_product_review_insights


def calculate_product_score(similarity, average_rating=None, positive_ratio=None):
    factors = {
        "similarity": similarity,
        "rating": average_rating / 5 if pd.notna(average_rating) else None,
        "positive": positive_ratio,
    }
    breakdown = {}
    for name, value in factors.items():
        if pd.isna(value):
            breakdown[name] = 0.0
        else:
            breakdown[name] = config.WEIGHTS[name] * float(np.clip(value, 0, 1))
    score = float(np.clip(sum(breakdown.values()), 0, 1))
    return score, breakdown


def rank_products(results, reviews):
    if results.empty:
        return results.copy()

    ranked = []
    unique = results.sort_values("similarity", ascending=False).drop_duplicates("product_id")
    for product in unique.to_dict("records"):
        stats = get_product_review_insights(product["product_id"], reviews, include_terms=False)
        rating = stats["average_rating"]
        source = "individual ratings" if rating is not None else None
        if rating is None and pd.notna(product.get("amazon_average_rating")):
            rating = product["amazon_average_rating"]
            source = "Amazon aggregate"

        ratio = None
        if stats["classified_reviews"]:
            ratio = stats["positive_count"] / stats["classified_reviews"]
        score, breakdown = calculate_product_score(product["similarity"], rating, ratio)
        product.update(stats)
        product.update(average_rating=rating, rating_source=source, positive_ratio=ratio,
                       final_score=score, score_breakdown=breakdown)
        ranked.append(product)
    return pd.DataFrame(ranked).sort_values("final_score", ascending=False).reset_index(drop=True)


def get_top_recommendations(results, reviews, count=config.TOP_N):
    return rank_products(results, reviews).head(count)
