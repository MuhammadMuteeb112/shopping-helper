from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
PRODUCTS = RAW / "ShopSense_Master_Products.csv"
REVIEWS = RAW / "ShopSense_Reviews.csv"
FEATURES = RAW / "ShopSense_Product_Features.csv"
AMAZON = RAW / "train-00000-of-00001.parquet"
CLEAN_PRODUCTS = PROCESSED / "products.csv"
CLEAN_REVIEWS = PROCESSED / "reviews.csv"
CLEAN_FEATURES = PROCESSED / "product_features.csv"
MODEL = BASE / "models" / "sentiment.joblib"
IMAGE_CACHE = PROCESSED / "product_images.parquet"

SEED = 42
TFIDF = {"ngram_range": (1, 2), "max_features": 10000, "lowercase": True}
WEIGHTS = {"similarity": 0.60, "rating": 0.25, "positive": 0.15}
TOP_N = 3
