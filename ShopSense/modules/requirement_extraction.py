import re

DEVICES = {
    "laptop": ["laptop", "laptops", "notebook", "notebooks", "macbook"],
    "smartphone": ["smartphone", "smartphones", "phone", "phones", "iphone", "mobile phone"],
    "headphones": ["headphones", "headphone", "earbuds", "earphones", "headset", "headsets"],
    "keyboard": ["keyboard", "keyboards"],
    "mouse": ["mouse", "mice"],
    "speaker": ["speaker", "speakers"],
    "tablet": ["tablet", "tablets", "ipad"],
    "smartwatch": ["smartwatch", "smartwatches", "smart watch", "smart watches"],
}

PURPOSES = {
    "programming": ["programming", "coding", "software development"],
    "gaming": ["gaming", "games"],
    "university": ["university", "college"],
    "online classes": ["online classes", "online class", "online learning"],
    "photography": ["photography", "taking photos"],
    "music": ["music", "listening to songs"],
    "office work": ["office work", "office"],
}

FEATURES = {
    "wireless": ["wireless", "bluetooth", "cordless"],
    "wired": ["wired"],
    "comfortable": ["comfortable", "soft", "cushioned", "ergonomic", "comfort"],
    "good battery": ["good battery", "long battery life", "lasts long", "long lasting battery"],
    "good sound": ["good sound", "clear sound", "audio quality", "great sound"],
    "lightweight": ["lightweight", "portable", "low weight", "light weight"],
    "noise cancelling": ["noise cancelling", "noise cancellation", "noise canceling", "anc"],
    "microphone": ["microphone", "mic"],
    "waterproof": ["waterproof"],
    "wifi": ["wifi", "wi fi"],
    "ssd": ["ssd", "solid state drive"],
}

BRANDS = [
    "Sony", "Dell", "HP", "Apple", "Samsung", "Lenovo", "Acer", "ASUS", "Bose",
    "JBL", "Logitech", "Microsoft", "Razer", "Corsair", "Anker", "Beats",
    "Sennheiser", "Toshiba", "Motorola", "Ultimate Ears", "House of Marley",
    "MEE audio", "Bowers & Wilkins", "JVC", "Yamaha", "Huawei", "Xiaomi",
    "HyperX", "SteelSeries", "Skullcandy", "Turtle Beach", "Philips", "Jabra",
    "Withings", "Google", "LucidSound", "ROCCAT", "Anivia", "iClever",
]
CURRENCIES = {
    "$": "USD", "usd": "USD", "dollars": "USD", "dollar": "USD",
    "£": "GBP", "gbp": "GBP", "€": "EUR", "eur": "EUR", "euros": "EUR",
    "pkr": "PKR", "inr": "INR", "₹": "INR", "aed": "AED", "cad": "CAD",
    "aud": "AUD", "rs": "Rs", "rupees": "Rs",
}
MONEY = "|".join(re.escape(key) for key in CURRENCIES)
LIMIT = r"under|below|less than|budget(?: of| is| under)?|maximum|max|up to|at most|no more than"
NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d.,]\d)"


def contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I))


def first_match(text, groups):
    for name, phrases in groups.items():
        if any(contains(text, phrase) for phrase in phrases):
            return name
    return None


def extract_budget(text):
    text = " ".join(text.lower().split())
    prefix = rf"\b(?:{LIMIT})\s*:?\s*"
    currency = rf"({MONEY})\.?\s*"
    # A bare number needs a limit phrase. A currency can stand alone.
    match = re.search(r"(?<!\w)" + currency + NUMBER + r"\b", text)
    if match:
        unit, amount = match.groups()
    else:
        match = re.search(r"(?<!\w)" + NUMBER + rf"\s*({MONEY})(?!\w)", text)
        if match:
            amount, unit = match.groups()
        else:
            match = re.search(prefix + NUMBER + r"\b(?!\s*(?:gb|tb|mb|hz|inch|hours?)\b)", text)
            if not match:
                return None, None
            amount, unit = match.group(1), None
    return float(amount.replace(",", "")), CURRENCIES.get(unit)


def extract_capacities(text):
    capacities = {}
    size = r"(\d+(?:\.\d+)?)\s*(gb|tb)\b"
    for name, label in [("ram", r"ram|sdram|memory|(?:lp)?ddr\d*"),
                        ("storage", r"storage|rom|ssd|hdd|nvme|emmc|solid state")]:
        match = re.search(rf"\b{size}\s*(?:{label})\b|\b(?:{label})\s*:?\s*{size}", text, re.I)
        if match:
            value, unit = match.groups()[:2] if match[1] else match.groups()[2:]
            capacities[name] = float(value) * (1024 if unit.lower() == "tb" else 1)
    return capacities


def extract_requirements(query):
    query = query or ""
    text = re.sub(r"[-\s]+", " ", query.lower())
    budget, currency = extract_budget(query)
    features = []
    for feature, phrases in FEATURES.items():
        for phrase in phrases:
            pattern = r"\b(?:no|not|without)\s+" + re.escape(phrase) + r"\b"
            if contains(text, phrase) and not re.search(pattern, text):
                features.append(feature)
                break
    for name, value in extract_capacities(text).items():
        features.append(f"{value:g} GB {name}")
    return {
        "device": first_match(text, DEVICES),
        "budget": budget,
        "currency": currency,
        "purpose": first_match(text, PURPOSES),
        "features": features,
        "brand": next((brand for brand in BRANDS if contains(query, brand)), None),
        "original_query": query,
    }
