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
from fastapi.responses import HTMLResponse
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


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Medium Article Finder</title>
<style>
  :root { --fg:#1a1a1a; --muted:#6b6b6b; --line:#e6e6e6; --accent:#1a8917; --bg:#fff; }
  @media (prefers-color-scheme: dark) { :root { --fg:#ececec; --muted:#9a9a9a; --line:#2e2e2e; --accent:#4cc152; --bg:#121212; } }
  * { box-sizing: border-box; }
  body { margin:0; font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; color:var(--fg); background:var(--bg); }
  main { max-width: 760px; margin: 0 auto; padding: 48px 20px; }
  h1 { font-size: 28px; margin: 0 0 4px; }
  p.sub { color: var(--muted); margin: 0 0 24px; }
  form { display:flex; flex-direction:column; gap:10px; }
  textarea { width:100%; min-height:90px; padding:12px; font:inherit; color:inherit; background:transparent;
             border:1px solid var(--line); border-radius:8px; resize:vertical; }
  textarea:focus { outline:2px solid var(--accent); border-color:transparent; }
  button { align-self:flex-start; padding:10px 22px; font:inherit; font-weight:600; color:#fff; background:var(--accent);
           border:0; border-radius:999px; cursor:pointer; }
  button:disabled { opacity:.6; cursor:wait; }
  #status { color: var(--muted); margin: 24px 0 8px; min-height: 1.5em; }
  ol { list-style:none; padding:0; margin:0; counter-reset:n; }
  li { counter-increment:n; display:grid; grid-template-columns:32px 1fr; gap:4px 8px; padding:14px 0; border-top:1px solid var(--line); }
  li::before { content:counter(n); color:var(--muted); font-weight:600; font-variant-numeric:tabular-nums; }
  li a { color:inherit; font-weight:600; text-decoration:none; }
  li a:hover { text-decoration:underline; }
  .meta { grid-column:2; color:var(--muted); font-size:14px; word-break:break-all; }
</style></head>
<body><main>
  <h1>Medium Article Finder</h1>
  <p class="sub">Enter some text or keywords to get the 10 most-clapped similar articles.</p>
  <form id="f">
    <textarea id="q" placeholder="e.g. machine learning with python" required></textarea>
    <button id="b" type="submit">Find articles</button>
  </form>
  <div id="status" role="status"></div>
  <ol id="results"></ol>
</main>
<script>
const f = document.getElementById('f'), q = document.getElementById('q'), b = document.getElementById('b'),
      status = document.getElementById('status'), list = document.getElementById('results');
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); f.requestSubmit(); } });
f.addEventListener('submit', async e => {
  e.preventDefault();
  const query = q.value.trim();
  if (query.length < 2) return;
  b.disabled = true; status.textContent = 'Searching…'; list.replaceChildren();
  try {
    const r = await fetch('/recommend?query=' + encodeURIComponent(query));
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || ('Error ' + r.status));
    const items = data.top_10_articles;
    status.textContent = items.length ? `Top ${items.length} articles` : 'No similar articles found. Try other keywords.';
    for (const a of items) {
      const li = document.createElement('li'), link = document.createElement('a'), meta = document.createElement('div');
      link.href = a.URL; link.target = '_blank'; link.rel = 'noopener'; link.textContent = a.Title || a.URL;
      meta.className = 'meta';
      meta.textContent = `${a.Claps.toLocaleString()} claps · ${a.URL.split('?')[0]}`;
      li.append(link, meta); list.append(li);
    }
  } catch (err) {
    status.textContent = 'Something went wrong: ' + err.message;
  } finally { b.disabled = false; }
});
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/status")
def status():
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
