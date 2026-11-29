# CineMatch 2.0
Install: `python -m pip install -r requirements.txt`. Open app.py in VS Code and click Run Code, or use `python -m streamlit run app.py` from this folder.

Five modes: similar movie (TF-IDF and cosine similarity), genre (fraction of requested genres matched), mood (predefined genre mapping), hybrid (weighted movie similarity and genre coverage), and random discovery. Genre filters can require any or all selected genres. The original 40-movie dataset is retained; fewer results may be returned when filters are restrictive. Scores are relevance measures, not ratings. HTML and CSS are separate. No API needed.

Updated: 55 movies; similar-movie ranking combines plot TF-IDF and genre overlap, excludes weak matches, and hides numerical scores on cards.

Expanded offline catalog: 504 titles (323 Hollywood, 181 Bollywood). Industry labels are broad production-market labels. New entries use manually curated group-level theme tags, not verified individual plot summaries or an external database. Similar films can tie in score; recommendations are approximate. Industry selector filters results in all five modes. No new dependencies.

## Ratings
The rating column contains approximate manually curated sample audience ratings, not verified IMDb data. Missing ratings remain blank and are displayed as Not rated. The model selects relevant movies first, then sorts the selected results by rating descending with missing ratings last. Replace the rating column with verified values if needed.
