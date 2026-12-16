# TMDB Movie Recommendation & Rating Prediction System

An end-to-end **Content-Based Movie Recommender** and supporting **Binary Rating Classifier** built on the TMDB 5000 dataset (`tmdb/tmdb-movie-metadata`), with a deployable **Streamlit** web app.

## Project Highlights
- **Exploratory Data Analysis (EDA):** Top 10 genres, `vote_average` distribution (`vote_count >= 50`), `budget` vs. `revenue` scatter (`r = 0.7054`), correlation heatmap, and yearly release trends (`1916–2017`).
- **Content-Based Recommender (Main Model):**
  - Preprocesses `overview`, `genres`, `keywords`, `cast` (top 3), and `crew` (director) with `PorterStemmer` and `CountVectorizer(max_features=5000, stop_words="english")`.
  - **Fair Evaluation (Top-5 Genre Overlap without genres in tags):** **70.02%** across 4,772 movies vs. **50.28%** Random Baseline (compared to **89.79%** inflated score when genres are kept in tags).
- **Rating Classifier (Supporting Model):**
  - Predicts whether `vote_average >= 7` (`3,652` movies with `vote_count >= 50`, `80/20` stratified split, training-only median imputation via `Pipeline`).
  - **Random Forest:** **83.72%** accuracy (`0.7054` precision, `0.5291` recall), beating the Majority-Class Baseline (**76.47%**), Logistic Regression (**82.49%**), and Decision Tree (**73.87%**).

## Repository Files
- `Movie_Recomendation_System.ipynb` — Complete notebook with Problem Statement, EDA, Recommender, Recommender Evaluation, Rating Classifier, and Final Conclusion.
- `Movie_Recommendation_Report.pdf` — 7-page internship project report with charts, tables, and limitations.
- `app.py` — Streamlit web app for the movie recommender (computes cosine similarity on the fly from sparse vectors and fetches movie posters via `TMDB_API_KEY`).
- `movies.pkl` & `vectors.npz` — Compact exported movie metadata (127 KB) and sparse `CountVectorizer` matrix (306 KB).
- `requirements.txt` & `Procfile` — Dependencies and Heroku/Streamlit deployment configuration.

## Run Locally
```bash
pip install -r requirements.txt
export TMDB_API_KEY="your_tmdb_api_key"   # Windows PowerShell: $env:TMDB_API_KEY="your_tmdb_api_key"
streamlit run app.py
```

*Note: If `TMDB_API_KEY` is not set or a poster is unavailable, the app displays a clean placeholder card.*
