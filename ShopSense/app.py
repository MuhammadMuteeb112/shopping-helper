from io import BytesIO
from textwrap import shorten

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

import config
from modules.data_loader import load_processed_data, prepare_data
from modules.product_images import download_photo, image_sources
from modules.requirement_extraction import extract_requirements

st.set_page_config(page_title="ShopSense", page_icon=":material/local_mall:", layout="wide")

MISSING = "Not available in catalogue"
TABLES = [config.CLEAN_PRODUCTS, config.CLEAN_REVIEWS, config.CLEAN_FEATURES]
PLACEHOLDER = (
    "Describe the device you need. Example: I need a laptop for programming with 16GB RAM under $800."
)


@st.cache_resource(max_entries=1, show_spinner=False)
def search_index(version):
    from modules.product_search import build_search_corpus, build_tfidf_index

    products, reviews, features = load_processed_data()
    corpus = build_search_corpus(products, reviews, features)
    return corpus, build_tfidf_index(corpus), reviews


@st.cache_resource(max_entries=1, show_spinner=False)
def predictions(review_version, model_version, _reviews):
    from modules.review_insights import classify_reviews

    model = joblib.load(config.MODEL)
    return classify_reviews(_reviews, model)


def find_products(request):
    if not all(path.is_file() for path in TABLES):
        prepare_data()
        st.success("Rebuilt the missing catalogue files from the original data.")

    version = tuple(path.stat().st_mtime_ns for path in TABLES)
    corpus, index, reviews = search_index(version)
    from modules.product_search import search_products
    from modules.recommendation import get_top_recommendations

    query = request["original_query"]
    hits = search_products(query, corpus, index, request)
    has_reviews = reviews.product_id.isin(hits.product_id).any() if not hits.empty else False
    if has_reviews and config.MODEL.is_file():
        reviews = predictions(config.CLEAN_REVIEWS.stat().st_mtime_ns,
                              config.MODEL.stat().st_mtime_ns, reviews)
    else:
        reviews = reviews.assign(sentiment=None)

    top = get_top_recommendations(hits, reviews)
    selected = reviews[reviews.product_id.isin(top.product_id)] if not top.empty else reviews.iloc[:0]
    return top, selected, len(hits)


@st.cache_resource(max_entries=1, show_spinner=False)
def photo_library(version):
    if version:
        try:
            return pd.read_parquet(config.IMAGE_CACHE).set_index("asin").photo.to_dict()
        except (OSError, ValueError, KeyError):
            return {}
    return {}


@st.cache_data(max_entries=160, show_spinner=False)
def online_photo(asin):
    try:
        _, content = download_photo(image_sources().get(asin, [])[:4])
        return content
    except (OSError, ValueError):
        return None


def show_photo(asin, height):
    version = config.IMAGE_CACHE.stat().st_mtime_ns if config.IMAGE_CACHE.is_file() else None
    library = photo_library(version)
    content = library.get(asin) if asin in library else online_photo(asin)
    with st.container(height=height + 8, border=False, vertical_alignment="center", horizontal_alignment="center"):
        if isinstance(content, bytes) and content:
            try:
                with Image.open(BytesIO(content)) as image:
                    width = round(height * image.width / image.height)
                    st.image(image, width=width)
                return
            except (OSError, ValueError, Image.DecompressionBombError):
                pass
        st.caption(":material/hide_image:  Image unavailable")


def price_text(product):
    if pd.isna(product.price):
        return MISSING
    currency = product.currency if pd.notna(product.currency) else "currency unknown"
    return f"{product.price:,.2f} ({currency})"


def rating_text(product):
    if pd.isna(product.average_rating):
        return MISSING
    return f"{product.average_rating:.2f} / 5"


def percentage(value):
    return f"{value:.1f}%" if pd.notna(value) else MISSING


def review_panel(product, reviews):
    from modules.review_insights import get_product_review_insights

    stats = get_product_review_insights(product.product_id, reviews)
    st.markdown(f"**{stats['total_reviews']:,} review records** · Average rating **{rating_text(product)}**")
    st.caption(rating_source(product))
    if not stats["total_reviews"]:
        st.info("There are no individual reviews for this product. Sentiment is unavailable.")
        return

    st.caption(f"Would recommend (survey responses) · {percentage(stats['recommendation_percentage'])}")
    if stats["classified_reviews"]:
        st.markdown("**Predicted sentiment**")
        st.caption(f"The model classified {stats['classified_reviews']:,} reviews with usable text.")
        chart = pd.DataFrame({
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Share": [stats["positive_percentage"], stats["neutral_percentage"], stats["negative_percentage"]],
            "Color": ["#078461", "#6082b6", "#d05c52"],
        })
        chart["Label"] = chart.Sentiment + "   " + chart.Share.map(percentage)
        st.bar_chart(chart, x="Label", y="Share", color="Color", horizontal=True,
                     x_label="", y_label="Percentage of classified reviews", sort=False, height=160)

        st.markdown("**Frequent words and phrases**")
        st.caption("Counts show how often terms occur in each predicted group. Read the context before drawing conclusions.")
        for label in ["positive", "negative"]:
            terms = stats[label + "_terms"][:6]
            words = ", ".join(f"{term} ({count})" for term, count in terms)
            st.markdown(f"**{label.title()}** · {words or 'No terms available'}")
    else:
        st.info("No sentiment predictions are available for these reviews.")

    st.markdown("**Original customer reviews**")
    rows = reviews[reviews.product_id == product.product_id].dropna(subset=["review_text"])
    if rows.empty:
        st.caption(MISSING)
    for row in rows.head(3).itertuples():
        stars = f"{row.rating:g} / 5" if pd.notna(row.rating) else "No rating"
        with st.container(border=True, gap="xsmall"):
            st.caption(f"Customer rating · {stars}    |    Predicted sentiment · {row.sentiment or 'Unavailable'}")
            st.text(row.review_text, width="stretch")


def specifications(product):
    names = {"ram": "RAM", "ssd": "SSD", "wifi": "Wi-Fi"}
    return [f"{names.get(key, key.title())} · {value}" for key, value in product.specifications.items()]


def rating_source(product):
    if product.rating_source == "Amazon aggregate":
        count = product.amazon_rating_count
        return f"Amazon average from {count:,.0f} ratings" if pd.notna(count) else "Amazon average"
    if product.rated_reviews:
        return f"Average from {product.rated_reviews:,} individual ratings"
    return MISSING


@st.dialog("Product details", width="medium")
def show_details(product, reviews):
    st.markdown(f"**{product.product_name}**")
    summary, feedback, scoring = st.tabs(["Overview", "Review insights", "Score breakdown"],
                                         key=f"tabs-{product.product_id}", on_change="rerun")
    if summary.open:
        with summary:
            left, right = st.columns([1, 1.6], vertical_alignment="center")
            with left:
                show_photo(product.asin, 180)
            with right:
                brand = product.brand if pd.notna(product.brand) else MISSING
                st.markdown(f"**Brand** · {brand}  \n**Category** · {product.device.title()}  \n"
                            f"**Price** · {price_text(product)}  \n**Rating** · {rating_text(product)}  \n"
                            f"**Individual reviews** · {product.total_reviews:,}")
                st.caption(rating_source(product))
                st.caption(f"Similarity {product.similarity:.4f}   ·   Score {product.final_score:.4f}")
            st.markdown("**Specifications**")
            st.text("   •   ".join(specifications(product)) or MISSING, width="stretch")
            st.markdown("**Description**")
            description = product.description if pd.notna(product.description) else product.description_amazon
            st.text(description if pd.notna(description) else MISSING, width="stretch")
            if pd.notna(product.features_amazon):
                with st.expander("Full feature list"):
                    st.text(product.features_amazon, width="stretch")
            if product.unverified_requirements:
                st.caption("Unverified · " + ", ".join(product.unverified_requirements))
            st.caption(f"Product ID {product.product_id}   ·   ASIN {product.asin}")
    if feedback.open:
        with feedback:
            review_panel(product, reviews)
    if scoring.open:
        with scoring:
            st.markdown(f"**Recommendation score  ·  {product.final_score:.4f} / 1**")
            parts = product.score_breakdown
            st.table(pd.DataFrame({
                "Factor": ["Text similarity", "Rating divided by 5", "Predicted positive share"],
                "Weight": [f"{config.WEIGHTS[k]:.0%}" for k in parts],
                "Points": [f"{value:.4f}" for value in parts.values()],
            }), hide_index=True)
            st.caption("The score adds the three contributions before rounding. "
                       "A missing rating or sentiment contributes zero points.")


def product_card(rank, product):
    with st.container(border=True, height="stretch", vertical_alignment="distribute"):
        with st.container(gap="xsmall"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                if rank == 1:
                    st.badge("Best match", color="green", icon=":material/verified:")
                else:
                    st.badge(f"Rank {rank}", color="gray")
                st.markdown(f"Score **{product.final_score:.4f}**", width="content")
            show_photo(product.asin, 145)
            brand = product.brand if pd.notna(product.brand) else "Brand unavailable"
            st.caption(f"{brand}  ·  {product.device.title()}")
            st.subheader(shorten(product.product_name, width=76, placeholder="…"), anchor=False)
            st.markdown(f":orange[:material/star:] **{rating_text(product)}**  ·  {product.total_reviews:,} reviews")
            st.markdown(f"**Price**  ·  {price_text(product)}")
            st.caption(f"Text similarity  {product.similarity:.4f}")
            if product.matched_features:
                st.markdown(":green[:material/check_circle:]  Listed matches · " + ", ".join(product.matched_features))
            if product.classified_reviews:
                st.caption(f"{product.positive_percentage:.1f}% of {product.classified_reviews:,} classified reviews "
                           "were predicted positive.")
            else:
                st.caption("Ranked using text similarity and any available rating.")
            if product.unverified_requirements:
                st.caption(":orange[:material/info:] Unverified · " + ", ".join(product.unverified_requirements))
        return st.button("Details & reviews", key=f"details-{product.product_id}",
                         width="stretch", icon=":material/arrow_forward:", icon_position="right")


def comparison_fields(product):
    return {
        "Product": product.product_name,
        "Brand": product.brand if pd.notna(product.brand) else MISSING,
        "Price": price_text(product),
        "Rating": rating_text(product),
        "Rating source": rating_source(product),
        "Individual reviews": f"{product.total_reviews:,}",
        "Text similarity": f"{product.similarity:.4f}",
        "Recommendation score": f"{product.final_score:.4f}",
        "Listed matches": ", ".join(product.matched_features) or "None identified",
        "Specifications": " • ".join(specifications(product)) or MISSING,
        "Unverified": ", ".join(product.unverified_requirements) or "None flagged",
        "Predicted positive": percentage(product.positive_percentage),
        "Predicted neutral": percentage(product.neutral_percentage),
        "Predicted negative": percentage(product.negative_percentage),
        "Would recommend": percentage(product.recommendation_percentage),
    }


@st.dialog("Compare devices", icon=":material/compare_arrows:", width="large")
def compare_devices(top):
    names = {}
    for rank, product in enumerate(top.itertuples(), 1):
        names[product.product_id] = f"{rank}. {shorten(product.product_name, width=32, placeholder='…')}"
    selected = st.pills("Select two or three products", list(names), selection_mode="multi",
                        default=list(names), format_func=names.get)
    if len(selected) < 2:
        st.info("Select at least two devices to compare them.")
        return

    chosen = top[top.product_id.isin(selected)]
    columns = {}
    for item in chosen.itertuples():
        fields = comparison_fields(item)
        for attribute, label in [("average_rating", "Rating"), ("similarity", "Text similarity"),
                                 ("final_score", "Recommendation score")]:
            values = chosen[attribute]
            if values.nunique() > 1 and getattr(item, attribute) == values.max():
                fields[label] = f":green[**{fields[label]}**]"
        columns[names[item.product_id]] = fields
    st.caption("Green marks the highest available rating and scores when values differ.")
    st.table(pd.DataFrame(columns).replace(MISSING, "Not available"))


def show_recommendations(top, reviews, count):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.header("Your recommendations", anchor=False, width="content")
        if len(top) >= 2 and st.button("Compare devices", icon=":material/compare_arrows:"):
            compare_devices(top)
    if len(top) < 2:
        st.caption("Only one match. Comparison requires two or more products.")
    else:
        st.caption(f"Showing {len(top)} of {count} matching products")
    for rank, (column, product) in enumerate(zip(st.columns(len(top)), top.itertuples()), 1):
        with column:
            if product_card(rank, product):
                show_details(product, reviews)


def browse_devices():
    examples = {
        "Headphones": "B09ZKKMMW8", "Laptops": "B08157248B", "Smartwatches": "B0BHFX8L75",
        "Keyboards": "B0B7BSBCSC", "Speakers": "B08K2T4JFQ",
    }
    st.space(16)
    st.subheader("Explore by device", anchor=False)
    for column, (device, asin) in zip(st.columns(5), examples.items()):
        with column.container(border=True, gap="xsmall"):
            show_photo(asin, 110)
            st.button(device, icon=":material/arrow_forward:", icon_position="right",
                      type="tertiary", width="stretch", on_click=choose_query, args=(device,))


def show_requirements(request):
    st.subheader("Here's what we understood from your request.", anchor=False)
    with st.container(horizontal=True, gap="xsmall"):
        if request["device"]:
            st.badge(request["device"].capitalize(), icon=":material/devices:")
        if request["budget"] is not None:
            currency = request["currency"] or "currency unspecified"
            amount = f"{request['budget']:,.2f}".removesuffix(".00")
            st.badge(f"Budget {amount} {currency}", icon=":material/payments:")
        if request["purpose"]:
            st.badge(request["purpose"].capitalize(), icon=":material/target:")
        if request["brand"]:
            st.badge(request["brand"], icon=":material/sell:")
        for feature in request["features"]:
            st.badge(feature.replace("ram", "RAM").replace("ssd", "SSD"), color="gray")


@st.dialog("How ShopSense works", width="medium", icon=":material/psychology:")
def how_it_works():
    steps = [
        ("Your query", "Describe a device, what you will use it for and any limits."),
        ("Text preprocessing", "NLTK cleans the words and keeps important negatives such as “not”."),
        ("Requirement extraction", "Patterns and keywords read the original sentence for a device, "
         "budget, currency, brand, purpose and features."),
        ("TF-IDF", "The search index gives distinctive words and word pairs more weight. "
         "The query uses the same vocabulary as product listings and reviews."),
        ("Cosine similarity", "The angle between the query and each eligible product vector measures text similarity."),
        ("Product search", "We filter out known conflicts before scoring similarity. "
         "Each matching product appears once, with gaps labelled as unverified."),
        ("Sentiment analysis", "A logistic regression model trained on star-based labels predicts "
         "positive, neutral or negative sentiment from individual reviews."),
        ("Ranking", "The score combines 60% similarity, 25% average rating divided by five, "
         "and 15% predicted positive share. Missing feedback earns no points."),
        ("Recommendations", "Explore up to three products. Check their evidence and compare them side by side."),
    ]
    for number, (name, description) in enumerate(steps, 1):
        st.markdown(f"**:primary[{number}.] {name}**  \n{description}")


def reset_search():
    st.session_state.query = ""
    st.session_state.pop("submitted", None)
    st.session_state.pop("results", None)


def show_search(submitted):
    request = extract_requirements(submitted)
    if any([request["device"], request["features"], request["purpose"],
            request["brand"], request["budget"] is not None]):
        show_requirements(request)
    if not request["device"]:
        st.info("Please specify a device, such as a laptop, headphones or a keyboard.")
        return

    if "results" not in st.session_state:
        try:
            with st.spinner("Searching the catalogue and checking reviews…", show_time=True):
                st.session_state.results = find_products(request)
        except FileNotFoundError as error:
            st.error(f"Missing file · {error.filename}. Restore the original files in data/raw and search again.")
            return
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            st.error("A catalogue table is empty or unreadable. Run py main.py to rebuild it from data/raw.")
            return
        except PermissionError:
            st.error("ShopSense could not access the data files. Close any open CSV files and try again.")
            return

    top, reviews, count = st.session_state.results
    if top.empty:
        st.info("No matching products. Try a different device or fewer requirements.")
        return
    if not config.MODEL.is_file():
        st.warning("The saved sentiment model is missing. Results use text similarity and ratings only. "
                   "Run py main.py to train the model, then search again.")
    if request["budget"] is not None and any(
        "budget" in gap for gaps in top.unverified_requirements for gap in gaps
    ):
        st.warning("Budget unverified. A price or comparable currency is missing. Check the price before buying.")
    show_recommendations(top, reviews, count)


def choose_query(example):
    st.session_state.query = example
    st.session_state.submitted = example
    st.session_state.pop("results", None)


def submit_search():
    st.session_state.submitted = st.session_state.query.strip()
    st.session_state.pop("results", None)


def search_box(compact=False):
    with st.form("search", border=False):
        with st.container(horizontal=compact, vertical_alignment="center"):
            st.text_area("Describe your device", key="query", height=72 if compact else 96,
                         label_visibility="collapsed", placeholder=PLACEHOLDER)
            with st.container(horizontal=True, horizontal_alignment="distribute",
                              width="content" if compact else "stretch", vertical_alignment="center"):
                if not compact:
                    st.caption(":material/lightbulb:  Include your budget, preferred brand or must-have features.")
                st.form_submit_button("Find My Device", type="primary", icon=":material/search:",
                                      on_click=submit_search, width=178)


with st.container(horizontal_alignment="center"):
    page = st.container(width=1120, horizontal_alignment="left")

with page:
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.header(":primary[:material/local_mall:] Shop:primary[Sense]", width="content", anchor=False)
        with st.container(horizontal=True, width="content", vertical_alignment="center"):
            if st.session_state.get("submitted") is not None:
                st.button("New search", icon=":material/refresh:", type="tertiary", on_click=reset_search)
            if st.button("How it works", icon=":material/help_outline:", type="tertiary"):
                how_it_works()

    submitted = st.session_state.get("submitted")
    if submitted is None:
        st.space(12)
        st.title("Find the right device with the :primary[power of NLP.]", text_alignment="center", anchor=False)
        st.markdown("Describe what you need and compare devices using product details and customer reviews.",
                    text_alignment="center")
        st.space(4)
        with st.container(horizontal_alignment="center"):
            with st.container(width=940, horizontal_alignment="left"):
                search_box()
        browse_devices()
    else:
        search_box(compact=True)
        if submitted:
            show_search(submitted)
        else:
            st.warning("Describe a device before searching. Try “wireless headphones”.")
