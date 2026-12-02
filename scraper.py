import os
import re
import json
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.feature_extraction.text import TfidfVectorizer

# --- CONFIGURATION ---
INPUT_FILE = "url_technology.csv"      # Change to your instructor's filename (e.g., urls.txt or urls.csv)
OUTPUT_FILE = "scrapping_results.csv"
MAX_WORKERS = 10                 # Number of concurrent threads (keep between 5-15 to avoid IP ban)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

def extract_keywords(text, top_n=5):
    """Extracts top keywords from article text using TF-IDF."""
    if not text or len(text.split()) < 10:
        return ""
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=top_n)
        vectorizer.fit_transform([text])
        return ", ".join(vectorizer.get_feature_names_out())
    except Exception:
        return ""

def parse_claps(clap_str):
    """Converts '1.2K' or '500' into an integer."""
    if not clap_str:
        return 0
    clap_str = str(clap_str).strip().upper()
    try:
        if "K" in clap_str:
            return int(float(clap_str.replace("K", "")) * 1000)
        elif "M" in clap_str:
            return int(float(clap_str.replace("M", "")) * 1000000)
        return int(re.sub(r"[^\d]", "", clap_str) or 0)
    except Exception:
        return 0

def scrape_article(url):
    """Scrapes a single Medium URL for all required fields."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        if response.status_code != 200:
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        # 1. Title & Subtitle
        title_tag = soup.find("h1")
        title = title_tag.get_text(strip=True) if title_tag else ""

        subtitle_tag = soup.find("h2")
        subtitle = subtitle_tag.get_text(strip=True) if subtitle_tag else ""

        # 2. Article Text
        article_body = soup.find("article")
        paragraphs = article_body.find_all("p") if article_body else soup.find_all("p")
        text = " ".join([p.get_text(strip=True) for p in paragraphs])

        # 3. Images & Image URLs
        images = article_body.find_all("img") if article_body else []
        img_urls = [img.get("src") for img in images if img.get("src")]
        num_images = len(img_urls)

        # 4. External Links
        links = article_body.find_all("a", href=True) if article_body else []
        external_links = [
            a["href"] for a in links 
            if a["href"].startswith("http") and "medium.com" not in a["href"]
        ]
        num_external_links = len(external_links)

        # 5. Author Name & URL (via JSON-LD metadata or meta tags)
        author_name, author_url, claps = "", "", 0
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string)
                if isinstance(data, dict):
                    if "author" in data:
                        author_info = data["author"]
                        if isinstance(author_info, list):
                            author_info = author_info[0]
                        author_name = author_info.get("name", "")
                        author_url = author_info.get("url", "")
                    if "interactionStatistic" in data:
                        for stat in data["interactionStatistic"]:
                            if "LikeAction" in str(stat.get("interactionType", "")):
                                claps = int(stat.get("userInteractionCount", 0))
            except Exception:
                continue

        if not author_name:
            meta_author = soup.find("meta", {"name": "author"})
            author_name = meta_author["content"] if meta_author else "Unknown"

        # 6. Reading Time
        reading_time = ""
        rt_tag = soup.find(string=re.compile(r"\d+\s+min read"))
        if rt_tag:
            reading_time = rt_tag.strip()
        else:
            # Fallback calculation (~200 words per min)
            word_count = len(text.split())
            reading_time = f"{max(1, round(word_count / 200))} min read"

        # 7. Fallback Claps check from HTML if JSON-LD didn't have it
        if claps == 0:
            clap_btn = soup.find("button", {"data-testid": "headerClapButton"})
            if clap_btn:
                claps = parse_claps(clap_btn.get_text())

        # 8. Keywords
        keywords = extract_keywords(text)

        return {
            "URL": url,
            "Title": title,
            "Subtitle": subtitle,
            "Text": text,
            "No. of images": num_images,
            "Image URLs": ", ".join(img_urls),
            "No. of external links": num_external_links,
            "Author Name": author_name,
            "Author URL": author_url,
            "Claps": claps,
            "reading time": reading_time,
            "Keywords": keywords
        }
    except Exception:
        return None

def load_urls(filepath):
    """Loads URLs from either a .csv or .txt file."""
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
        # Assumes URLs are in the first column or a column named 'url'/'URL'
        col = next((c for c in df.columns if "url" in c.lower()), df.columns[0])
        return df[col].dropna().unique().tolist()
    else:
        with open(filepath, "r", encoding="utf-8") as f:
            return list(set([line.strip() for line in f if line.strip().startswith("http")]))

def main():
    all_urls = load_urls(INPUT_FILE)
    print(f"Total URLs loaded: {len(all_urls)}")

    # Resume capability: skip URLs already saved in scrapping_results.csv
    scraped_urls = set()
    if os.path.exists(OUTPUT_FILE):
        existing_df = pd.read_csv(OUTPUT_FILE)
        if "URL" in existing_df.columns:
            scraped_urls = set(existing_df["URL"].dropna().tolist())
        print(f"Resuming... {len(scraped_urls)} already scraped.")

    urls_to_scrape = [u for u in all_urls if u not in scraped_urls]
    batch = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(scrape_article, url): url for url in urls_to_scrape}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result and result["Title"]:
                batch.append(result)

            # Save to CSV every 50 articles so progress is never lost
            if len(batch) >= 50:
                df_batch = pd.DataFrame(batch)
                header = not os.path.exists(OUTPUT_FILE)
                df_batch.to_csv(OUTPUT_FILE, mode="a", header=header, index=False)
                print(f"Saved batch. Progress: {i}/{len(urls_to_scrape)} checked.")
                batch = []

    # Save remaining rows
    if batch:
        df_batch = pd.DataFrame(batch)
        header = not os.path.exists(OUTPUT_FILE)
        df_batch.to_csv(OUTPUT_FILE, mode="a", header=header, index=False)

    print("Scraping complete! Data saved to scrapping_results.csv")

if __name__ == "__main__":
    main()