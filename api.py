"""
Medium article recommender API.

GET /recommend?query=<text or keywords>  ->  10 most-clapped articles similar to the query.

Data: api_data.csv.gz (small file made by `python make_api_data.py`), falling back to
scrapping_results.csv if the small file is not there.
"""
import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_FILES = ["api_data.csv.gz", "scrapping_results.csv"]
MIN_SIMILARITY = 0.05     # articles below this are not considered "similar"
CANDIDATES = 50           # most similar articles, re-ranked by claps
TOP_N = 10

app = FastAPI(title="Medium Article Recommender API")


def load_data():
    for path in DATA_FILES:
        if os.path.exists(path):
            cols = ["URL", "Title", "Subtitle", "Keywords", "Text", "Claps"]
            df = pd.read_csv(path, usecols=lambda c: c in cols, dtype=str, keep_default_na=False)
            df["Claps"] = pd.to_numeric(df["Claps"], errors="coerce").fillna(0).astype(int)
            return df, path
    return None, None


df, data_path = load_data()
vectorizer = tfidf_matrix = None
if df is not None and len(df):
    content = (df["Title"].astype(str) + " " + df["Subtitle"].astype(str) + " " +
               df["Keywords"].astype(str) + " " + df["Text"].astype(str))
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000,
                                 sublinear_tf=True, dtype=np.float32)
    tfidf_matrix = vectorizer.fit_transform(content)
    df = df[["URL", "Title", "Claps"]]   # free the text, it is no longer needed
    del content


@app.get("/")
def home():
    return {
        "message": "Medium article recommender. Use /recommend?query=your+text+or+keywords",
        "articles_loaded": 0 if df is None else len(df),
        "docs": "/docs",
    }


@app.get("/recommend")
def recommend_articles(query: str = Query(..., min_length=2, description="Input text or keywords")):
    if tfidf_matrix is None:
        raise HTTPException(503, "No scraped data loaded on the server.")

    sims = linear_kernel(vectorizer.transform([query]), tfidf_matrix).ravel()
    candidates = np.where(sims >= MIN_SIMILARITY)[0]
    candidates = candidates[np.argsort(-sims[candidates])][:CANDIDATES]

    top = df.iloc[candidates].assign(similarity=sims[candidates])
    top = top.sort_values(["Claps", "similarity"], ascending=False).head(TOP_N)

    return {
        "query": query,
        "count": len(top),
        "top_10_articles": [
            {"Title": r.Title, "URL": r.URL, "Claps": int(r.Claps),
             "similarity": round(float(r.similarity), 3)}
            for r in top.itertuples()
        ],
    }
