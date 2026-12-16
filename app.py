import os
import pickle
import requests
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Hybrid Movie Recommender System", layout="wide")


@st.cache_resource
def load_data():
    with open("movies.pkl", "rb") as f:
        movies_df = pickle.load(f)
    vectors = sparse.load_npz("vectors.npz")
    return movies_df, vectors


@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    api_key = os.environ.get("TMDB_API_KEY")
    if not api_key:
        return None

    url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}"
    try:
        response = requests.get(url, params={"api_key": api_key}, timeout=20)
        response.raise_for_status()
        poster_path = response.json().get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException as e:
        st.warning(f"Poster error: {type(e).__name__}")
        return None
    return None


def render_placeholder(title):
    st.markdown(
        f"""
        <div style="
            width: 100%;
            aspect-ratio: 2 / 3;
            background-color: #1e293b;
            color: #cbd5e1;
            border: 1px solid #334155;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 12px;
            font-size: 14px;
        ">
            No Poster Available<br>({title})
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommend(movie_title, movies_df, vectors, top_n=5):
    idx = movies_df[movies_df["title"] == movie_title].index[0]
    similarities = cosine_similarity(vectors[idx], vectors).flatten()
    ranked_indices = similarities.argsort()[::-1]
    top_indices = [i for i in ranked_indices if i != idx][:top_n]
    return [
        (movies_df.iloc[i]["title"], movies_df.iloc[i]["movie_id"])
        for i in top_indices
    ]


movies_df, vectors = load_data()

st.title("Hybrid Movie Recommender System")

selected_movie = st.selectbox(
    "Choose a movie to get recommendations:",
    movies_df["title"].values,
)

if st.button("Recommend"):
    recommendations = recommend(selected_movie, movies_df, vectors, top_n=5)
    cols = st.columns(5)
    for col, (title, movie_id) in zip(cols, recommendations):
        with col:
            poster_url = fetch_poster(movie_id)
            if poster_url:
                st.image(poster_url, use_container_width=True)
            else:
                render_placeholder(title)
            st.caption(title)
