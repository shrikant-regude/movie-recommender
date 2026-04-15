import streamlit as st
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import ast

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #f0ede6;
}

/* Hide Streamlit branding */
#MainMenu, footer, header {visibility: hidden;}

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 1rem 1.5rem;
}
.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 3.2rem;
    color: #e8c97e;
    letter-spacing: -1px;
    margin-bottom: 0.3rem;
}
.hero p {
    color: #888;
    font-size: 1.05rem;
    margin-top: 0;
}

/* Search box override */
div[data-testid="stSelectbox"] > div {
    background: #1a1a1a !important;
    border: 1px solid #333 !important;
    border-radius: 10px !important;
    color: #f0ede6 !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #e8c97e, #c9a84c);
    color: #0d0d0d;
    font-weight: 700;
    font-size: 1rem;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 2.5rem;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.85;
}

/* Movie card */
.movie-card {
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s, transform 0.2s;
}
.movie-card:hover {
    border-color: #e8c97e;
    transform: translateY(-2px);
}
.movie-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    color: #e8c97e;
    margin-bottom: 0.3rem;
}
.movie-meta {
    font-size: 0.82rem;
    color: #888;
    margin-bottom: 0.5rem;
}
.movie-overview {
    font-size: 0.88rem;
    color: #bbb;
    line-height: 1.55;
}
.star {
    color: #e8c97e;
}
.genre-tag {
    display: inline-block;
    background: #222;
    color: #ccc;
    border-radius: 6px;
    padding: 2px 9px;
    font-size: 0.75rem;
    margin-right: 5px;
    margin-bottom: 4px;
}
.divider {
    border: none;
    border-top: 1px solid #222;
    margin: 2rem 0;
}
.result-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    color: #f0ede6;
    margin-bottom: 1.2rem;
}
.searched-movie {
    background: #1a1500;
    border: 1px solid #e8c97e44;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading movie data...")
def load_data():
    df = pd.read_pickle("df.pkl")
    indices = pickle.load(open("indices.pkl", "rb"))
    tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))
    return df, indices, tfidf_matrix


df, indices, tfidf_matrix = load_data()


# ── Helper functions ──────────────────────────────────────────────────────────
def parse_genres(genre_str):
    """Extract genre names from stringified list of dicts."""
    try:
        genres = ast.literal_eval(str(genre_str))
        return [g["name"] for g in genres if "name" in g]
    except Exception:
        return []


def recommend(title, n=10):
    if title not in indices:
        return []
    idx = indices[title]
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    similar_idx = sim_scores.argsort()[::-1][1:n + 1]
    return df.iloc[similar_idx]


def render_card(row, rank=None):
    genres = parse_genres(row.get("genres", ""))
    genre_tags = "".join([f'<span class="genre-tag">{g}</span>' for g in genres[:4]])
    rating = row.get("vote_average", "N/A")
    overview = str(row.get("overview", "No overview available."))
    if len(overview) > 220:
        overview = overview[:220] + "…"
    rank_label = f"<span style='color:#555;font-size:0.8rem;'>#{rank}&nbsp;&nbsp;</span>" if rank else ""

    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-title">{rank_label}{row['title']}</div>
        <div class="movie-meta">
            <span class="star">★</span> {rating} &nbsp;·&nbsp; {row.get('release_date', '')[:4] if pd.notna(row.get('release_date')) else 'N/A'}
        </div>
        <div style="margin-bottom:0.5rem">{genre_tags}</div>
        <div class="movie-overview">{overview}</div>
    </div>
    """, unsafe_allow_html=True)


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch</h1>
    <p>Discover movies you'll love — powered by content-based similarity</p>
</div>
""", unsafe_allow_html=True)

all_titles = sorted(df["title"].dropna().unique().tolist())

col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    selected_movie = st.selectbox(
        "Search for a movie",
        options=[""] + all_titles,
        label_visibility="collapsed",
        placeholder="Type a movie name..."
    )
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    clicked = st.button("🎯 Get Recommendations")

# ── Results ───────────────────────────────────────────────────────────────────
if clicked:
    if not selected_movie:
        st.warning("Please select a movie first.")
    else:
        results = recommend(selected_movie)

        if len(results) == 0:
            st.error("Movie not found in dataset.")
        else:
            st.markdown('<hr class="divider">', unsafe_allow_html=True)

            # Show searched movie info
            source_row = df[df["title"] == selected_movie].iloc[0]
            source_genres = parse_genres(source_row.get("genres", ""))
            source_tags = "".join([f'<span class="genre-tag">{g}</span>' for g in source_genres[:4]])
            source_overview = str(source_row.get("overview", ""))[:220]

            st.markdown(f"""
            <div class="searched-movie">
                <div style="font-size:0.75rem;color:#e8c97e;letter-spacing:1px;margin-bottom:0.4rem">YOU SEARCHED FOR</div>
                <div class="movie-title" style="font-size:1.4rem">{source_row['title']}</div>
                <div class="movie-meta">
                    <span class="star">★</span> {source_row.get('vote_average','N/A')} &nbsp;·&nbsp;
                    {str(source_row.get('release_date',''))[:4]}
                </div>
                <div style="margin-bottom:0.5rem">{source_tags}</div>
                <div class="movie-overview">{source_overview}…</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f'<div class="result-header">Top 10 Similar Movies</div>', unsafe_allow_html=True)

            col_a, col_b = st.columns(2)
            for i, (_, row) in enumerate(results.iterrows()):
                if i % 2 == 0:
                    with col_a:
                        render_card(row, rank=i + 1)
                else:
                    with col_b:
                        render_card(row, rank=i + 1)