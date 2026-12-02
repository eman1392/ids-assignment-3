"""
Medium article scraper.

Examples:
    python scraper.py                                  # scrape url_technology.csv -> scrapping_results.csv
    python scraper.py --input new_urls.txt             # scrape a different URL list (.csv or .txt)
    python scraper.py --urls https://medium.com/...    # scrape one or more URLs given directly
    python scraper.py --limit 100 --workers 5          # small test run
    python scraper.py --overwrite                      # start fresh instead of resuming

Output columns: URL, Title, Subtitle, Text, No. of images, Image URLs,
No. of external links, Author Name, Author URL, Claps, reading time, Keywords.
URLs that could not be scraped are written to failed_urls.csv with the reason.
"""
import argparse
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
COLUMNS = [
    "URL", "Title", "Subtitle", "Text", "No. of images", "Image URLs",
    "No. of external links", "Author Name", "Author URL", "Claps",
    "reading time", "Keywords",
]
WORDS_PER_MINUTE = 265          # what Medium uses for its own reading-time estimate
MAX_RETRIES = 3                 # for 429 / 5xx / network errors
BLOCK_THRESHOLD = 25            # stop after this many 403s in a row (we are being blocked)

_thread_local = threading.local()
_stop_event = threading.Event()
_block_lock = threading.Lock()
_consecutive_403 = 0


# ---------------------------------------------------------------- helpers

def get_session():
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update(HEADERS)
        _thread_local.session = s
    return _thread_local.session


def extract_keywords(text, top_n=5):
    """Top keywords of the article text (TF-IDF with English stop words removed)."""
    if not text or len(text.split()) < 10:
        return ""
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=top_n,
                                     token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
        vectorizer.fit_transform([text])
        return ", ".join(vectorizer.get_feature_names_out())
    except Exception:
        return ""


def parse_claps(clap_str):
    """Converts '1.2K', '3M' or '500' into an integer."""
    if not clap_str:
        return 0
    clap_str = str(clap_str).strip().upper().replace(",", "")
    try:
        if clap_str.endswith("K"):
            return int(float(clap_str[:-1]) * 1_000)
        if clap_str.endswith("M"):
            return int(float(clap_str[:-1]) * 1_000_000)
        return int(re.sub(r"[^\d]", "", clap_str) or 0)
    except ValueError:
        return 0


def post_id_from_url(url):
    """Medium post IDs are the 8-12 hex chars at the end of the slug."""
    path = urlparse(url).path.rstrip("/")
    m = re.search(r"(?:^|[-/])([0-9a-f]{8,12})$", path)
    return m.group(1) if m else None


def load_apollo_state(html):
    """Medium embeds its data store as `window.__APOLLO_STATE__ = {...}`."""
    m = re.search(r"window\.__APOLLO_STATE__\s*=\s*", html)
    if not m:
        return {}
    try:
        state, _ = json.JSONDecoder().raw_decode(html, m.end())
        return state if isinstance(state, dict) else {}
    except ValueError:
        return {}


def find_post(state, post_id, title):
    if post_id and f"Post:{post_id}" in state:
        return state[f"Post:{post_id}"]
    for key, val in state.items():   # fallback: match by title
        if key.startswith("Post:") and isinstance(val, dict) and title and val.get("title") == title:
            return val
    return {}


def image_key(url):
    """Last path segment identifies the image regardless of resize options."""
    return urlparse(url).path.rstrip("/").split("/")[-1]


def best_from_srcset(srcset):
    """Pick the widest candidate from a srcset attribute."""
    best, best_w = None, -1
    for part in srcset.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        w = int(bits[1][:-1]) if len(bits) > 1 and bits[1].endswith("w") and bits[1][:-1].isdigit() else 0
        if w > best_w:
            best, best_w = bits[0], w
    return best


# ---------------------------------------------------------------- parsing

def parse_article(html, url):
    """Extract all fields from an article page. Returns a dict, or None if it is not an article."""
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("article") or soup

    # Title
    title_tag = (root.select_one('[data-testid="storyTitle"]') or root.select_one("h1.pw-post-title")
                 or root.find("h1"))
    title = title_tag.get_text(" ", strip=True) if title_tag else ""
    if not title:
        og = soup.find("meta", property="og:title")
        title = og["content"].strip() if og and og.get("content") else ""
    if not title:
        return None

    # Subtitle: only the real subtitle element. Many posts have none -> empty string.
    sub_tag = root.select_one(".pw-subtitle-paragraph") or root.select_one(".graf--subtitle")
    subtitle = sub_tag.get_text(" ", strip=True) if sub_tag else ""

    # Body elements (paragraphs, headings, lists, quotes, code). Skips the header
    # (author bar, "Member-only story", "Listen", "Share") and the footer.
    body = root.select("[data-selectable-paragraph]")
    if not body:
        body = root.select(".pw-post-body-paragraph, .graf")
    if not body:
        body = [p for p in root.find_all(["p", "h2", "h3", "li", "blockquote", "pre"])]
    skip = {id(t) for t in (title_tag, sub_tag) if t is not None}
    body = [el for el in body if id(el) not in skip]
    text = "\n".join(t for t in (re.sub(r"\s+([.,;:!?)\]])", r"\1", el.get_text(" ", strip=True))
                                 for el in body) if t)

    # Images: only those inside <figure> (article images), not avatars/logos.
    img_urls, seen = [], set()
    for fig in root.find_all("figure"):
        candidates = []
        for src in fig.find_all("source"):
            if src.get("srcset") or src.get("srcSet"):
                candidates.append(best_from_srcset(src.get("srcset") or src.get("srcSet")))
        for img in fig.find_all("img"):
            candidates.append(img.get("src") or img.get("data-src")
                              or (best_from_srcset(img["srcset"]) if img.get("srcset") else None))
        for c in candidates:
            if not c or c.startswith("data:"):
                continue
            c = urljoin(url, c)
            k = image_key(c)
            if k and k not in seen:
                seen.add(k)
                img_urls.append(c)
                break   # one URL per figure

    # External links: links in the body/captions pointing outside Medium and this publication.
    own_host = urlparse(url).netloc.lower()
    ext_links = set()
    for el in body + root.find_all("figcaption"):
        for a in el.find_all("a", href=True):
            href = urljoin(url, a["href"])
            host = urlparse(href).netloc.lower()
            if not href.startswith("http") or not host:
                continue
            if host == own_host or host == "medium.com" or host.endswith(".medium.com"):
                continue
            ext_links.add(href)

    # Medium's embedded data store: claps, reading time, author
    state = load_apollo_state(html)
    post = find_post(state, post_id_from_url(url), title)

    claps = post.get("clapCount")
    if claps is None:
        btn = (soup.select_one(".pw-multi-vote-count") or
               soup.find("button", {"data-testid": "headerClapButton"}))
        claps = parse_claps(btn.get_text(strip=True)) if btn else 0
    claps = int(claps or 0)

    # Author: JSON-LD first, then the Apollo store, then page links/meta
    author_name, author_url = "", ""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("author"):
            a = data["author"][0] if isinstance(data["author"], list) else data["author"]
            if isinstance(a, dict):
                author_name = author_name or a.get("name", "")
                author_url = author_url or a.get("url", "")
    creator_ref = (post.get("creator") or {}).get("__ref") if isinstance(post.get("creator"), dict) else None
    user = state.get(creator_ref, {}) if creator_ref else {}
    if not author_name:
        author_name = user.get("name", "")
    if not author_url and user.get("username"):
        author_url = f"https://medium.com/@{user['username']}"
    if not author_url:
        a = root.select_one('a[data-testid="authorName"]') or root.find("a", href=re.compile(r"/@[\w.-]+"))
        if a:
            author_url = urljoin(url, a["href"]).split("?")[0]
    if not author_name:
        meta = soup.find("meta", {"name": "author"})
        author_name = meta["content"] if meta and meta.get("content") else ""

    # Reading time
    if post.get("readingTime"):
        reading_time = f"{max(1, math.ceil(post['readingTime']))} min read"
    else:
        rt = soup.find(string=re.compile(r"\d+\s+min read"))
        if rt:
            reading_time = re.search(r"\d+\s+min read", rt).group(0)
        else:
            reading_time = f"{max(1, math.ceil(len(text.split()) / WORDS_PER_MINUTE))} min read"

    return {
        "URL": url,
        "Title": title,
        "Subtitle": subtitle,
        "Text": text,
        "No. of images": len(img_urls),
        "Image URLs": ", ".join(img_urls),
        "No. of external links": len(ext_links),
        "Author Name": author_name,
        "Author URL": author_url,
        "Claps": claps,
        "reading time": reading_time,
        "Keywords": extract_keywords(text),
    }


# ---------------------------------------------------------------- fetching

def fetch(url, delay):
    """Returns (html, None) on success or (None, reason) on failure."""
    global _consecutive_403
    for attempt in range(MAX_RETRIES + 1):
        if _stop_event.is_set():
            return None, "skipped (run stopped: blocked)"
        time.sleep(delay * random.uniform(0.5, 1.5))
        try:
            r = get_session().get(url, timeout=20)
        except requests.RequestException as e:
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt * 5)
                continue
            return None, f"network error: {type(e).__name__}"

        if r.status_code == 200:
            with _block_lock:
                _consecutive_403 = 0
            return r.text, None
        if r.status_code == 403:
            with _block_lock:
                _consecutive_403 += 1
                if _consecutive_403 >= BLOCK_THRESHOLD:
                    _stop_event.set()
            return None, "HTTP 403 (blocked)"
        if r.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
            retry_after = r.headers.get("Retry-After", "")
            time.sleep(int(retry_after) if retry_after.isdigit() else 2 ** attempt * 10)
            continue
        return None, f"HTTP {r.status_code}"
    return None, "gave up after retries"


def scrape_article(url, delay=1.0):
    """Returns (row_dict, None) or (None, reason)."""
    html, err = fetch(url, delay)
    if err:
        return None, err
    try:
        row = parse_article(html, url)
    except Exception as e:
        return None, f"parse error: {type(e).__name__}: {e}"
    return (row, None) if row else (None, "no article title found")


# ---------------------------------------------------------------- I/O

def load_urls(filepath):
    """Loads URLs from a .csv (column containing 'url', else first column) or a .txt (one per line)."""
    if filepath.lower().endswith(".csv"):
        df = pd.read_csv(filepath)
        col = next((c for c in df.columns if "url" in c.lower()), df.columns[0])
        urls = df[col].dropna().astype(str).str.strip().tolist()
    else:
        with open(filepath, encoding="utf-8") as f:
            urls = [line.strip() for line in f]
    urls = [u for u in urls if u.startswith("http")]
    return list(dict.fromkeys(urls))   # dedupe, keep order


def append_csv(rows, path, columns):
    if not rows:
        return
    pd.DataFrame(rows, columns=columns).to_csv(
        path, mode="a", header=not os.path.exists(path), index=False)


def parse_args():
    p = argparse.ArgumentParser(description="Scrape Medium articles into a CSV.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--input", "-i", default="url_technology.csv",
                     help="CSV or TXT file of URLs (default: url_technology.csv)")
    src.add_argument("--urls", nargs="+", help="URLs to scrape, given directly")
    p.add_argument("--output", "-o", default="scrapping_results.csv", help="output CSV")
    p.add_argument("--failed", default="failed_urls.csv", help="where failed URLs are logged")
    p.add_argument("--workers", "-w", type=int, default=5, help="concurrent requests (default 5)")
    p.add_argument("--delay", type=float, default=1.0,
                   help="average seconds each worker waits before a request (default 1.0)")
    p.add_argument("--limit", type=int, help="only scrape the first N pending URLs")
    p.add_argument("--batch-size", type=int, default=50, help="rows written to disk at a time")
    p.add_argument("--overwrite", action="store_true",
                   help="delete existing output and start fresh (default: resume)")
    return p.parse_args()


def main():
    args = parse_args()
    all_urls = list(dict.fromkeys(args.urls)) if args.urls else load_urls(args.input)
    print(f"Total URLs loaded: {len(all_urls)}")

    if args.overwrite:
        for path in (args.output, args.failed):
            if os.path.exists(path):
                os.remove(path)

    done = set()
    if os.path.exists(args.output):
        done = set(pd.read_csv(args.output, usecols=["URL"])["URL"].dropna())
        print(f"Resuming: {len(done)} already scraped (use --overwrite to start fresh).")

    todo = [u for u in all_urls if u not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"Scraping {len(todo)} URLs with {args.workers} workers...")

    rows, fails = [], []
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(scrape_article, u, args.delay): u for u in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            url = futures[fut]
            row, err = fut.result()
            if row:
                rows.append(row)
                ok += 1
            else:
                fails.append({"URL": url, "Reason": err})
                failed += 1
            if len(rows) >= args.batch_size or len(fails) >= args.batch_size:
                append_csv(rows, args.output, COLUMNS)
                append_csv(fails, args.failed, ["URL", "Reason"])
                rows, fails = [], []
            if i % 50 == 0 or i == len(todo):
                print(f"Progress: {i}/{len(todo)} checked | {ok} saved | {failed} failed")

    append_csv(rows, args.output, COLUMNS)
    append_csv(fails, args.failed, ["URL", "Reason"])

    print(f"Done. {ok} articles saved to {args.output}; {failed} failures logged to {args.failed}.")
    if _stop_event.is_set():
        print(f"\nSTOPPED EARLY: {BLOCK_THRESHOLD} requests in a row were refused with HTTP 403. "
              "Medium is blocking this machine/IP. Wait a while, lower --workers, raise --delay, "
              "or run from a different network, then re-run to resume.")


if __name__ == "__main__":
    main()
