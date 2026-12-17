import sys
from textwrap import fill

import joblib
import pandas as pd

import config
from modules.data_loader import prepare_data
from modules.preprocessing import preprocess_text
from modules.product_search import build_search_corpus, build_tfidf_index, search_products
from modules.recommendation import get_top_recommendations
from modules.requirement_extraction import extract_requirements
from modules.review_insights import classify_reviews
from modules.sentiment_analysis import train_sentiment_model


def load_model(reviews):
    if config.MODEL.exists() and config.MODEL.stat().st_mtime >= config.REVIEWS.stat().st_mtime:
        return joblib.load(config.MODEL)
    print("Training sentiment model...")
    try:
        model, metrics = train_sentiment_model(reviews)
    except ValueError as error:
        print(f"Sentiment unavailable. {error}")
        return None
    print(f"Accuracy {metrics['accuracy']:.2%} | Macro F1 {metrics['macro_f1']:.3f}")
    return model


def display_product(number, product):
    print()
    print(fill(f"{number}. {product.product_name}", width=90, subsequent_indent="   "))
    brand = product.brand if pd.notna(product.brand) else "unknown"
    print(f"   Brand {brand} | Device {product.device} | ID {product.product_id}")
    price = "unavailable"
    if pd.notna(product.price):
        unit = product.currency if pd.notna(product.currency) else "(currency unknown)"
        price = f"{product.price:,.2f} {unit}"
    rating = "unavailable"
    if pd.notna(product.average_rating):
        rating = f"{product.average_rating:.2f}/5 ({product.rating_source})"
    print(f"   Price {price} | Average rating {rating}")
    print(f"   Review records {product.total_reviews} | Classified {product.classified_reviews}")
    if product.classified_reviews:
        print(f"   Positive {product.positive_percentage:.1f}% | Neutral {product.neutral_percentage:.1f}%"
              f" | Negative {product.negative_percentage:.1f}%")
    else:
        print("   Sentiment unavailable")
    if pd.notna(product.recommendation_percentage):
        print(f"   Would recommend {product.recommendation_percentage:.1f}% of respondents")
    print(f"   Similarity {product.similarity:.4f} | Final score {product.final_score:.4f}")
    parts = product.score_breakdown
    print(f"   Points from similarity {parts['similarity']:.4f}, rating {parts['rating']:.4f},"
          f" positive feedback {parts['positive']:.4f}")
    specs = ", ".join(f"{k} = {v}" for k, v in product.specifications.items())
    print("   Specifications |", specs or "unavailable")
    print("   Listing matches |", ", ".join(product.matched_features) or "none")
    print("   Unverified |", ", ".join(product.unverified_requirements) or "none flagged")


def main():
    print("ShopSense | Electronics shopping assistant")
    try:
        products, reviews, features = prepare_data()
    except (FileNotFoundError, pd.errors.EmptyDataError, ValueError) as error:
        print("Check the files in data/raw.", error)
        return
    print(f"Products {len(products):,} | Reviews {len(reviews):,} | Feature rows {len(features):,}")
    print(f"Missing ratings {reviews.rating.isna().sum()} | Missing review text {reviews.review_text.isna().sum()}")
    if products.empty:
        print("The catalogue is empty.")
        return
    if not config.AMAZON.exists():
        print("Using Datafiniti only. Amazon data is unavailable.")
    print("Preparing search and review predictions...", flush=True)
    corpus = build_search_corpus(products, reviews, features)
    index = build_tfidf_index(corpus)
    reviews = classify_reviews(reviews, load_model(reviews))
    print("Enter a device and preferences. Type quit or exit to finish.")

    while True:
        try:
            query = input("\nShopSense > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            print("Please enter a shopping query.")
            continue
        requirements = extract_requirements(query)
        print("Original query |", query)
        print("Cleaned words |", preprocess_text(query))
        for name, value in requirements.items():
            if name != "original_query" and value is not None and value != []:
                print(f"  {name.title()} |", ", ".join(value) if isinstance(value, list) else value)
        results = search_products(query, corpus, index, requirements)
        print(f"Products searched {len(corpus):,} | Candidates {len(results)}")
        if results.empty:
            print("No matching products. Try headphones, a laptop, a mouse or a speaker.")
            continue
        top = get_top_recommendations(results, reviews)
        print("Recommendations", len(top))
        if requirements["budget"] is not None and products.currency.isna().all():
            print("Budget unverified. Catalogue prices have no currency.")
        for number, product in enumerate(top.itertuples(), 1):
            display_product(number, product)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    main()
