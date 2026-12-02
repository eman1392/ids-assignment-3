# IDS Assignment 3 – Medium scraper + recommender API

## Part A – scraper
    pip install -r requirements.txt
    python scraper.py                       # url_technology.csv -> scrapping_results.csv
    python scraper.py -i more_urls.txt      # any .csv/.txt list of URLs
    python scraper.py --urls <url> <url>    # URLs given directly
Failed URLs are logged to failed_urls.csv. Re-running resumes where it stopped.

## Part B – API
    python make_api_data.py                 # scrapping_results.csv -> api_data.csv.gz
    uvicorn api:app --reload                # run locally

Endpoint: `GET /recommend?query=machine learning python`
Returns the 10 most-clapped articles among those most similar to the query (Title + URL).
Interactive docs at `/docs`.
