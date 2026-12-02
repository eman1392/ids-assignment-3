"""
Builds api_data.csv.gz: a small copy of scrapping_results.csv for the API to load.
The full CSV is too big for GitHub (100 MB file limit) and for a free server's memory.

    python make_api_data.py
"""
import pandas as pd

SRC, DST, MAX_WORDS = "scrapping_results.csv", "api_data.csv.gz", 200

df = pd.read_csv(SRC, usecols=["URL", "Title", "Subtitle", "Keywords", "Text", "Claps"],
                 dtype=str, keep_default_na=False)
df["Text"] = df["Text"].astype(str).str.split().str[:MAX_WORDS].str.join(" ")
df.to_csv(DST, index=False, compression="gzip")
print(f"Wrote {len(df)} articles to {DST}")
