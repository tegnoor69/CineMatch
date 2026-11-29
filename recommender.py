from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GENRES = ('Science Fiction','Action','Adventure','Animation','Comedy','Crime','Drama','Fantasy','Horror','Mystery','Romance','Musical','Thriller')
MOODS = {'Feel-good': ('Comedy','Animation'), 'Excited': ('Action','Adventure'), 'Scared': ('Horror','Thriller'), 'Romantic': ('Romance',), 'Thoughtful': ('Drama','Mystery','Science Fiction'), 'Magical': ('Fantasy',)}

class MovieRecommender:
    def __init__(self, path=None):
        self.movies = pd.read_csv(path or Path(__file__).with_name('movies.csv')).drop_duplicates('title').reset_index(drop=True)
        self.movies['rating'] = pd.to_numeric(self.movies['rating'], errors='coerce')
        self.tags = [set(g for g in GENRES if g in text) for text in self.movies.genres.fillna('')]
        features = self.movies.description.fillna('')
        self.vectors = TfidfVectorizer(stop_words='english', ngram_range=(1,2)).fit_transform(features)

    def recommend(self, title=None, genres=(), n=5, match_all=False, weight=0.65, industry=None):
        wanted = set(genres)
        if not title and not wanted:
            raise ValueError('Choose a movie or genre')
        scores = np.zeros(len(self.movies))
        idx = None
        if title:
            idx = self.movies.index[self.movies.title == title][0]
            content = cosine_similarity(self.vectors[idx], self.vectors).ravel()
            source = self.tags[idx]
            genre_similarity = np.array([len(source & tags) / max(1, len(source | tags)) for tags in self.tags])
            scores = 0.75 * content + 0.25 * genre_similarity
            if not wanted:
                # Avoid unrelated films that merely share generic words or a broad genre.
                scores[(genre_similarity == 0) | (content < 0.08)] = 0
        if wanted:
            coverage = np.array([len(wanted & tags)/len(wanted) for tags in self.tags])
            scores = weight*scores + (1-weight)*coverage if title else coverage
        eligible = [i for i,tags in enumerate(self.tags) if i != idx and (not industry or self.movies.industry.iloc[i] == industry) and (not wanted or (wanted <= tags if match_all else bool(wanted & tags))) and scores[i]>0]
        # Keep the most relevant candidates, then rank the selected recommendations by rating.
        ratings = self.movies.rating.fillna(-1).to_numpy()
        ranked = sorted(eligible, key=lambda i: (-scores[i], -ratings[i], self.movies.title.iloc[i]))[:n]
        result = self.movies.iloc[ranked].copy()
        result['similarity'] = scores[ranked]
        return result.sort_values('rating', ascending=False, na_position='last', kind='stable')

    def discover(self, n=5, industry=None):
        pool = self.movies if not industry else self.movies[self.movies.industry == industry]
        return pool.sample(n=min(n,len(pool))).sort_values('rating', ascending=False, na_position='last', kind='stable')
