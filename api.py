import pandas as pd
from fastapi import FastAPI, Query
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Medium Article Recommender API")

DATA_FILE = "scrapping_results.csv"
df = pd.read_csv(DATA_FILE).fillna("")

df["Claps"] = pd.to_numeric(df["Claps"], errors="coerce").fillna(0).astype(int)

df["combined_content"] = (
    df["Title"].astype(str) + " " +
    df["Subtitle"].astype(str) + " " +
    df["Keywords"].astype(str) + " " +
    df["Text"].astype(str)
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
tfidf_matrix = vectorizer.fit_transform(df["combined_content"])

@app.get("/")
def home():
    return {"message": "API is running! Use /recommend?query=your_keywords to get top 10 articles."}

@app.get("/recommend")
def recommend_articles(query: str = Query(..., description="Input text or keywords")):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    df_temp = df.copy()
    df_temp["similarity"] = similarities
    similar_articles = df_temp[df_temp["similarity"] > 0.05]

    if len(similar_articles) < 10:
        similar_articles = df_temp.sort_values(by="similarity", ascending=False).head(50)
    else:
        similar_articles = similar_articles.sort_values(by="similarity", ascending=False).head(50)

    top_10 = similar_articles.sort_values(by="Claps", ascending=False).head(10)

    results = [
        {
            "Title": row["Title"],
            "URL": row["URL"],
            "Claps": int(row["Claps"])
        }
        for _, row in top_10.iterrows()
    ]

    return {"query": query, "top_10_articles": results}
