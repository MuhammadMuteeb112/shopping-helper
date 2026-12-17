from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urlsplit
from urllib.request import urlopen

import pandas as pd
from PIL import Image

import config

IMAGE_HOSTS = {
    "m.media-amazon.com", "images-na.ssl-images-amazon.com", "i5.walmartimages.com",
    "pisces.bbystatic.com", "i.ebayimg.com", "static.bhphoto.com",
}


def image_sources():
    sources = {}
    if config.CLEAN_PRODUCTS.is_file():
        products = pd.read_csv(config.CLEAN_PRODUCTS, usecols=["asin", "image_urls"])
        for row in products.dropna().itertuples():
            urls = row.image_urls.split(",")
            # Prefer plain product photos to promotional slides.
            sources[row.asin] = sorted(urls, key=lambda url: "bbystatic.com" not in url)
    if config.AMAZON.is_file():
        amazon = pd.read_parquet(config.AMAZON, columns=["parent_asin", "images"])
        for row in amazon.itertuples():
            images = row.images
            urls = [images[size][0] for size in ("large", "hi_res") if len(images[size])]
            sources[row.parent_asin] = urls + sources.get(row.parent_asin, [])
    return sources


def download_photo(urls):
    for url in urls:
        if not url or not url.startswith("https://") or "placeholder" in url.lower():
            continue
        try:
            if urlsplit(url).hostname not in IMAGE_HOSTS:
                continue
            with urlopen(url, timeout=4) as response:
                content = response.read(5_000_000)
            with Image.open(BytesIO(content)) as image:
                if min(image.size) < 100 or image.width * image.height > 16_000_000:
                    continue
                image.load()
            return url, content
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return None, None


def prepare_images():
    from modules.product_search import identify_device

    products = pd.read_csv(config.CLEAN_PRODUCTS)
    devices = products[products.apply(identify_device, axis=1).notna()]
    sources = image_sources()
    links = [sources.get(asin, []) for asin in devices.asin]
    # Download a few photos at a time for the offline demo.
    with ThreadPoolExecutor(max_workers=5) as pool:
        photos = list(pool.map(download_photo, links))
    cache = pd.DataFrame(photos, columns=["source_url", "photo"])
    cache["asin"] = devices.asin.to_list()
    print(f"Downloaded {cache.photo.count()} of {len(cache)} product photos.")
    if cache.photo.count():
        cache.to_parquet(config.IMAGE_CACHE, index=False)


if __name__ == "__main__":
    prepare_images()
