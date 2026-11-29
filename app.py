import os
import sys
import subprocess
from pathlib import Path

# VS Code Run Code starts Python directly; relaunch through Streamlit once.
if __name__ == '__main__' and os.environ.get('MOVIE_APP_STREAMLIT') != '1':
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        env = dict(os.environ, MOVIE_APP_STREAMLIT='1')
        raise SystemExit(subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).resolve()), '--server.headless=false', '--browser.gatherUsageStats=false'], cwd=str(Path(__file__).resolve().parent), env=env))

import html
import streamlit as st
from recommender import MovieRecommender, GENRES, MOODS

st.set_page_config(page_title='CineMatch | Movie Discovery', page_icon='🎬', layout='wide')
@st.cache_resource
def load_model():
    return MovieRecommender()

def read_asset(relative_path):
    return (Path(__file__).resolve().parent / relative_path).read_text(encoding='utf-8')

model = load_model()
card_template = read_asset('templates/movie_card.html')
st.markdown('<style>' + read_asset('static/style.css') + '</style>', unsafe_allow_html=True)
st.markdown(read_asset('templates/hero.html'), unsafe_allow_html=True)
a,b,c = st.columns(3)
a.metric('Movies in library', len(model.movies))
b.metric('Genres', len(GENRES))
c.metric('Discovery modes', 5)
controls, recommendations = st.columns([1, 2], gap='medium')
with controls:
    mode = st.radio('How do you want to discover movies?', ['Similar movie','By genre','By mood','Hybrid','Surprise me'], horizontal=False)
    industry_choice = st.selectbox("Movie industry", ["All movies", "Bollywood", "Hollywood"])
    industry = None if industry_choice == "All movies" else industry_choice
    movie = None
    genres = []
    match_all = False
    weight = 0.65
    if mode in ('Similar movie','Hybrid'):
        movie = st.selectbox('Search the movie library', sorted(model.movies.title), index=None, placeholder='Search for a movie...')
    if mode in ('By genre','Hybrid'):
        genres = st.multiselect('Choose genres', sorted(GENRES), placeholder='Search genres...')
        match_all = st.checkbox('Require every selected genre')
    if mode == 'By mood':
        mood = st.selectbox('Choose your mood', list(MOODS), index=None, placeholder='How are you feeling?')
        genres = MOODS[mood] if mood else []
    if mode == 'Hybrid':
        weight = st.slider('Importance of movie similarity', 0.0, 1.0, 0.65, 0.05)
    n = st.slider('Number of recommendations', 1, 15, 5)
    ready = (bool(movie) if mode == 'Similar movie' else bool(genres) if mode in ('By genre','By mood') else bool(movie and genres) if mode == 'Hybrid' else True)
    key = (mode,movie,tuple(genres),match_all,weight,n,industry)
    if st.button('Discover movies →', type='primary', use_container_width=True, disabled=not ready):
        result = model.discover(n, industry) if mode == 'Surprise me' else model.recommend(movie, genres, n, match_all, weight, industry)
        st.session_state['discovery'] = (key,result)
with recommendations:
    if 'discovery' in st.session_state and st.session_state['discovery'][0] == key:
        result = st.session_state['discovery'][1]
        st.subheader(f'Your recommendations · {len(result)} movies')
        st.caption('Ranked by available sample ratings · unrated movies appear last')
        if result.empty:
            st.warning('No close matches found. Try another movie or broader genre preferences.')
        cards = st.columns(3)
        for rank, (_, row) in enumerate(result.iterrows(), 1):
            template = card_template
            rating = f'{row.rating:.1f}/10' if row.rating == row.rating else 'Not rated'
            score = float(row.get('similarity',0))
            cards[(rank-1)%3].markdown(template.format(rank=rank,title=html.escape(str(row.title)),genres=html.escape(str(row.industry) + " · " + str(row.genres)),desc=html.escape(str(row.description).strip().capitalize()),score=score,percent=score*100,rating=rating), unsafe_allow_html=True)
    else:
        st.info('Choose your preferences to discover movies.')
st.caption('TF-IDF + cosine similarity + genre coverage. Mood matching uses predefined genre rules. Ratings are approximate sample values, not verified or live IMDb ratings.')
