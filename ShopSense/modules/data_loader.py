import pandas as pd

import config


def inspect_dataset(table):
    print(f"{len(table)} rows, {len(table.columns)} columns")
    print(pd.DataFrame({"type": table.dtypes, "missing": table.isna().sum()}))
    print("Duplicate rows:", table.duplicated().sum())


def clean_product_data(products):
    products = products.dropna(subset=["product_id"]).copy()
    products = products.drop_duplicates("product_id")
    for column in ["price", "amazon_average_rating", "amazon_rating_count"]:
        if column in products:
            products[column] = pd.to_numeric(products[column], errors="coerce")
    return products.reset_index(drop=True)


def load_products():
    return clean_product_data(pd.read_csv(config.PRODUCTS))


def load_reviews():
    reviews = pd.read_csv(config.REVIEWS)
    for column in ["rating", "helpful_votes"]:
        reviews[column] = pd.to_numeric(reviews[column], errors="coerce")
    reviews["rating"] = reviews.rating.where(reviews.rating.isin([1, 2, 3, 4, 5]))
    reviews["recommended"] = reviews.recommended.astype("boolean")
    return reviews


def load_product_features():
    features = pd.read_csv(config.FEATURES)
    return features.drop_duplicates("product_id").reset_index(drop=True)


def read_amazon():
    amazon = pd.read_parquet(config.AMAZON)
    for column, separator in [("features", " "), ("description", " "), ("categories", " > ")]:
        amazon[column] = amazon[column].apply(lambda items: separator.join(items))
    return amazon.rename(columns={
        "parent_asin": "asin", "title": "amazon_title", "store": "amazon_store",
        "price_numeric": "price_amazon", "features": "features_amazon",
        "description": "description_amazon", "categories": "category_amazon",
        "average_rating": "average_rating_amazon", "rating_number": "rating_count_amazon"
    }).drop(columns=["images", "price", "main_category", "category"])


def add_amazon(products, features):
    amazon = read_amazon()
    # Only join unique, complete identifiers.
    if not amazon.asin.str.fullmatch("[A-Z0-9]{10}", na=False).all():
        raise ValueError("Check Amazon identifiers before merging.")
    catalogue = products.merge(amazon, on="asin", how="outer", validate="one_to_one")
    matched = catalogue.product_id.notna() & catalogue.amazon_title.notna()
    catalogue["amazon_match_status"] = "Datafiniti only"
    catalogue.loc[catalogue.product_id.isna(), "amazon_match_status"] = "Amazon only"
    catalogue.loc[matched, "amazon_match_status"] = "Matched"
    catalogue["product_id"] = catalogue.product_id.fillna("amazon-" + catalogue.asin)

    # Keep source details once in the features table.
    details = catalogue[["product_id", "asin", "amazon_match_status"]].merge(
        amazon, on="asin", how="left", validate="one_to_one"
    )
    details["amazon_parent_asin"] = details.asin.where(details.amazon_title.notna())
    original = features.filter(regex="_datafiniti$").copy()
    original["product_id"] = features.product_id
    details = details.merge(original, on="product_id", how="left", validate="one_to_one")
    details["currency_amazon"] = pd.NA

    for target, source in [("product_name", "amazon_title"), ("category", "category_amazon"),
                           ("price", "price_amazon"), ("amazon_average_rating", "average_rating_amazon"),
                           ("amazon_rating_count", "rating_count_amazon")]:
        catalogue[target] = catalogue[target].fillna(catalogue[source])
    return catalogue[products.columns], details


def save_processed_data(products, reviews, features):
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    products.to_csv(config.CLEAN_PRODUCTS, index=False)
    reviews.to_csv(config.CLEAN_REVIEWS, index=False)
    features.to_csv(config.CLEAN_FEATURES, index=False)


def load_processed_data():
    products = pd.read_csv(config.CLEAN_PRODUCTS)
    reviews = pd.read_csv(config.CLEAN_REVIEWS, dtype={"recommended": "boolean"})
    features = pd.read_csv(config.CLEAN_FEATURES)
    if products.empty or "product_name" not in products:
        raise pd.errors.EmptyDataError("No product names available.")
    products = products.dropna(subset=["product_id", "product_name"])
    if products.empty:
        raise pd.errors.EmptyDataError("No products with identifiers.")
    return products, reviews, features


def prepare_data():
    products = load_products()
    reviews = load_reviews()
    features = load_product_features()
    if config.AMAZON.exists():
        products, features = add_amazon(products, features)
    if not reviews.product_id.isin(products.product_id).all():
        raise ValueError("A review links to an unknown product.")
    save_processed_data(products, reviews, features)
    return products, reviews, features
