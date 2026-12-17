import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from modules.preprocessing import preprocess_text
from modules.requirement_extraction import (
    BRANDS, DEVICES, FEATURES, PURPOSES, contains, extract_capacities,
    extract_requirements, first_match,
)


def identify_device(row):
    title = row.product_name.lower()
    accessories = (r"\badapter\b|phone ringer|speaker wire|channel kit|mouse (?:feet|pad|skatez)"
                   r"|handle strap|switch tester|keycaps set|carrying case|link cable")
    if re.search(accessories, title):
        return None
    if row.amazon_match_status == "Amazon only":
        category = str(row.category).split(" > ")[-1].lower()
        if category in ["traditional laptops", "laptops"]:
            return "laptop"
        if category in ["tablets", "smartwatches", "smartphones", "cell phones"]:
            return first_match(category, DEVICES)
        if category.endswith(("headphones", "headsets")):
            return "headphones"
        if category.endswith("speakers"):
            return "speaker"
        if category in ["mice", "gaming mice", "keyboards", "gaming keyboards"]:
            return first_match(category, DEVICES)
        return None
    # Datafiniti categories mix accessories and related products. Use the title.
    return first_match(title, DEVICES)


def listing_brand(row):
    if pd.notna(row.brand):
        return row.brand
    for brand in BRANDS:
        if re.match(re.escape(brand) + r"\b", row.product_name, re.I):
            return brand
    return None


def build_search_corpus(products, reviews, features):
    items = products.drop_duplicates("product_id").copy()
    fields = ["product_id", "features_amazon", "description_amazon", "category_amazon"]
    items = items.merge(features[fields], how="left", on="product_id", validate="one_to_one")
    items["device"] = items.apply(identify_device, axis=1)
    items["brand"] = items.apply(listing_brand, axis=1)

    review_text = reviews.review_title.fillna("") + " " + reviews.review_text.fillna("")
    grouped = review_text.groupby(reviews.product_id).agg(" ".join)
    columns = ["product_name", "description", "features_amazon", "description_amazon"]
    items["listing"] = items[columns].fillna("").astype(str).agg(" ".join, axis=1)
    metadata = items[["brand", "device", "category", "category_amazon"]].fillna("")
    text = items.listing + " " + metadata.agg(" ".join, axis=1)
    text = text + " " + items.product_id.map(grouped).fillna("")
    items["search_text"] = text.apply(preprocess_text)
    return items


def build_tfidf_index(corpus):
    vectorizer = TfidfVectorizer(**config.TFIDF)
    matrix = vectorizer.fit_transform(corpus.search_text)
    return vectorizer, matrix


def calculate_similarity(query, vectorizer, matrix):
    query_vector = vectorizer.transform([preprocess_text(query)])
    return cosine_similarity(query_vector, matrix).ravel()


def aggregate_product_scores(results):
    if results.empty:
        return results
    return (results.sort_values("similarity", ascending=False)
            .drop_duplicates("product_id").reset_index(drop=True))


def listing_mentions(text, feature):
    for phrase in FEATURES[feature]:
        pattern = r"\b(?:no|not|without|non)\s+" + re.escape(phrase) + r"\b"
        if contains(text, phrase) and not re.search(pattern, text):
            return True
    return False


def check_requirements(row, requirements):
    matched, unknown = [], []
    specs = {}
    text = re.sub(r"[-\s]+", " ", row.listing.lower())
    brand = requirements["brand"]
    if brand:
        if pd.isna(row.brand):
            unknown.append("brand " + brand)
        elif row.brand.lower() != brand.lower():
            return None

    budget = requirements["budget"]
    currency = requirements["currency"]
    if budget is not None:
        if pd.isna(row.price) or not currency or pd.isna(row.currency) or row.currency != currency:
            unknown.append("budget (price or comparable currency unavailable)")
        else:
            strict = re.search(r"\b(under|below|less than)\b", requirements["original_query"], re.I)
            if row.price > budget or (strict and row.price == budget):
                return None

    capacities = extract_capacities(text) if row.device in ["laptop", "tablet", "smartphone"] else {}
    for key, value in capacities.items():
        specs[key] = f"{value:g} GB"
    for name in ["wireless", "wired", "wifi", "ssd", "microphone", "waterproof", "noise cancelling"]:
        if listing_mentions(text, name):
            specs[name] = "listed"
    if pd.notna(row.color):
        colors = ["white", "black", "red", "blue", "silver", "green", "grey", "gray"]
        title_colors = [color for color in colors if contains(row.product_name, color)]
        if title_colors and not any(color in row.color.lower() for color in title_colors):
            unknown.append("color (title and color field disagree)")
        else:
            specs["color"] = row.color
    for key in ["dimension", "weight"]:
        if pd.notna(row[key]):
            specs[key] = row[key]

    for feature in requirements["features"]:
        requested = extract_capacities(feature)
        if requested:
            key, minimum = next(iter(requested.items()))
            if key not in capacities:
                unknown.append(feature)
            elif capacities[key] < minimum:
                return None
            else:
                matched.append(feature)
            continue
        if listing_mentions(text, feature):
            matched.append(feature)
        elif (feature == "wireless" and contains(text, "wired")) or (
                feature == "wired" and contains(text, "wireless")):
            return None
        else:
            unknown.append(feature)

    purpose = requirements["purpose"]
    if purpose and not any(contains(text, word) for word in PURPOSES[purpose]):
        unknown.append(purpose)
    if contains(requirements["original_query"], "bluetooth") and not contains(text, "bluetooth"):
        unknown.append("Bluetooth")
    return matched, unknown, specs


def search_products(query, corpus, index, requirements=None):
    requirements = requirements or extract_requirements(query)
    device = requirements["device"]
    candidates = corpus[corpus.device == device].copy()
    if not device or candidates.empty:
        return pd.DataFrame()

    eligible = []
    for _, item in candidates.iterrows():
        details = check_requirements(item, requirements)
        if details is not None:
            row = item.to_dict()
            row["matched_features"], row["unverified_requirements"], row["specifications"] = details
            eligible.append(row)
    if not eligible:
        return pd.DataFrame()

    results = pd.DataFrame(eligible)
    vectorizer, matrix = index
    positions = corpus.product_id.isin(results.product_id)
    expanded = " ".join([query, device] + requirements["features"])
    results["similarity"] = calculate_similarity(expanded, vectorizer, matrix[positions.to_numpy()])
    results = aggregate_product_scores(results[results.similarity > 0])

    # Prefer explicit connection evidence when it can fill the shortlist.
    connections = [name for name in requirements["features"] if name in ["wired", "wireless", "wifi"]]
    if contains(query, "bluetooth"):
        connections.append("Bluetooth")
    if connections:
        confirmed = results.unverified_requirements.apply(
            lambda unknown: all(name not in unknown for name in connections)
        )
        if confirmed.sum() >= config.TOP_N:
            return results.loc[confirmed].reset_index(drop=True)
    return results
