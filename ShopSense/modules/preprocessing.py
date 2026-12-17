import re
from functools import lru_cache

from nltk import download
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def load_stopwords():
    try:
        words = stopwords.words("english")
        lemmatizer.lemmatize("products")
    except LookupError:
        download("stopwords", quiet=True, raise_on_error=True)
        download("wordnet", quiet=True, raise_on_error=True)
        words = stopwords.words("english")
        lemmatizer.lemmatize("products")
    return set(words) - {"no", "not", "never", "nor"}


STOPWORDS = load_stopwords()


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("’", "'")
    text = text.replace("won't", "will not").replace("can't", "can not")
    text = text.replace("n't", " not")
    return re.sub(r"[\W_]+", " ", text).strip()


def tokenize_text(text):
    return wordpunct_tokenize(normalize_text(text))


def remove_stopwords(tokens):
    return [word for word in tokens if word not in STOPWORDS]


def stem_tokens(tokens):
    return [stemmer.stem(word) for word in tokens]


@lru_cache(maxsize=50000)
def lemma(word):
    return lemmatizer.lemmatize(word)


def lemmatize_tokens(tokens):
    return [lemma(word) for word in tokens]


def preprocess_text(text, method="lemma"):
    tokens = remove_stopwords(tokenize_text(text))
    if method == "stem":
        tokens = stem_tokens(tokens)
    elif method == "lemma":
        tokens = lemmatize_tokens(tokens)
    else:
        raise ValueError("Choose 'stem' or 'lemma'.")
    return " ".join(tokens)
