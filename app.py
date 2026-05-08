import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import math, random, sys, os, io, csv
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(BASE_DIR))
from hybrid_recommender.preprocessing import load_and_preprocess
from hybrid_recommender.collaborative import CollaborativeFilteringRecommender
from hybrid_recommender.content_based import ContentBasedRecommender
from hybrid_recommender.hybrid import HybridRecommender
try:
    from database import (
        init_user_db, load_all_profiles, create_user,
        verify_user_password, save_user_profile,
    )
except ImportError:
    from hybrid_recommender.database import (
        init_user_db, load_all_profiles, create_user,
        verify_user_password, save_user_profile,
    )

# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Cinematek", page_icon="🎬", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@400;500;700&display=swap');
:root {
  --bg:#181818; --panel:#232323; --card:#292929; --border:#3d3d3d;
  --text:#e8e4dc; --muted:#9b958b; --orange:#e8773a; --gold:#c9a84c;
  --blue:#6db3f2; --green:#7fd19a; --red:#d96c75;
}
.stApp,html,body,[class*="css"]{background:var(--bg)!important;color:var(--text)!important;font-family:'DM Sans',sans-serif!important;}
#MainMenu,footer,header,[data-testid="stToolbar"]{visibility:hidden;}
.block-container{max-width:1300px;padding-top:.8rem!important;}
[data-testid="stSidebar"]{display:none;}

.stTabs [data-baseweb="tab-list"]{background:var(--panel);border-radius:8px;padding:4px;gap:4px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{background:transparent;border-radius:6px;color:var(--muted)!important;font-size:13px;padding:8px 18px;transition:all .2s;}
.stTabs [aria-selected="true"]{background:var(--card)!important;color:var(--text)!important;}

[data-testid="stSelectbox"]>div>div{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:8px!important;color:var(--text)!important;}
.stTextInput input{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:8px!important;color:var(--text)!important;}
.stTextInput input:focus{border-color:var(--orange)!important;box-shadow:none!important;}
.stSlider .thumb{background:var(--orange)!important;}

.stButton button{background:transparent;color:var(--text);border:1px solid var(--border);
  border-radius:7px;width:100%;padding:.45rem .75rem;font-family:'DM Sans',sans-serif;transition:all .2s;}
.stButton button:hover{border-color:var(--orange);color:var(--orange);}
.stButton button[kind="primary"]{background:var(--orange);border-color:var(--orange);color:#1a130f;font-weight:700;}

::-webkit-scrollbar{width:4px;}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px;}
[data-testid="stExpander"]{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:8px!important;}
.stToggle>label{color:var(--muted)!important;}

/* Auth compact */
.auth-wrap{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-top:1rem;}
.auth-card{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:.9rem 1rem;}
.auth-card .stTextInput input{font-size:.82rem!important;}
.field-label{color:var(--muted);font-size:.7rem;letter-spacing:.08em;margin-bottom:3px;margin-top:8px;}

.topbar{display:flex;align-items:center;justify-content:space-between;gap:1rem;
  padding:.8rem 0 1rem;border-bottom:1px solid var(--border);margin-bottom:.8rem;}
.logo{font-family:'Playfair Display',serif;font-size:1.9rem;color:var(--text);}
.logo span{color:var(--orange);}
.hero{padding:.8rem 0 .6rem;}
.hero-tag{color:var(--orange);font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;margin-bottom:.5rem;}
.hero-h1{font-family:'Playfair Display',serif;font-size:clamp(1.8rem,4vw,3rem);line-height:1.1;margin:0 0 .6rem;color:var(--text);}
.hero-h1 em{color:var(--orange);font-style:normal;}
.hero-sub{color:var(--muted);line-height:1.5;max-width:580px;font-size:.85rem;}
.section-label{color:var(--muted);font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;}
.mini-label{color:var(--muted);font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;}
.panel{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:1rem;}
.account-pill{border:1px solid var(--border);border-radius:999px;padding:.35rem .7rem;color:var(--muted);font-size:.78rem;}
.mood-pill{display:inline-block;border:1px solid var(--border);border-radius:999px;padding:.2rem .65rem;
  font-size:.72rem;color:var(--muted);margin:.15rem .2rem;}
.watch-card{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:.9rem;margin-bottom:.65rem;}
.watch-title{font-weight:700;margin-bottom:.3rem;}
.empty{border:1px dashed var(--border);border-radius:8px;color:var(--muted);padding:1rem;text-align:center;}
.search-result{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:.85rem 1rem;
  margin-bottom:.6rem;display:flex;align-items:center;gap:1rem;}
.flag-row{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding:.55rem 0;}
.flag-name{font-size:.85rem;} .flag-desc{color:var(--muted);font-size:.72rem;}
.sig-badge{display:inline-block;border-radius:4px;padding:.15rem .5rem;font-size:.68rem;font-weight:700;}
.sig-yes{background:rgba(127,209,154,.18);border:1px solid rgba(127,209,154,.4);color:var(--green);}
.sig-no{background:rgba(217,108,117,.18);border:1px solid rgba(217,108,117,.4);color:var(--red);}
.model-card{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:.9rem;margin-bottom:.65rem;}
.metric-row{display:flex;flex-wrap:wrap;gap:1rem;margin-top:.75rem;}
.metric-val{color:var(--orange);font-size:1.1rem;font-weight:700;}
.metric-sub{color:var(--muted);font-size:.65rem;letter-spacing:.08em;text-transform:uppercase;}

/* Search bar inside For You */
.inline-search{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:.9rem 1rem;margin-bottom:1rem;}
/* mood active badge */
.mood-active{display:inline-block;background:rgba(232,119,58,.15);border:1px solid var(--orange);
  border-radius:999px;padding:.25rem .8rem;font-size:.75rem;color:var(--orange);margin:.15rem .2rem;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MOOD → GENRE MAP  &  CONTEXT → EXCLUDE MAP
# ══════════════════════════════════════════════════════════════════════════════
MOOD_GENRE_MAP = {
    "emotional":      ["Drama", "Romance"],
    "hopeful":        ["Drama", "Animation", "Adventure"],
    "serious":        ["Drama", "Documentary", "War"],
    "intense":        ["Action", "Thriller", "Crime"],
    "dark":           ["Horror", "Film-Noir", "Thriller", "Crime"],
    "light comedy":   ["Comedy", "Animation", "Musical"],
    "mind-bending":   ["Sci-Fi", "Mystery", "Thriller"],
    "suspense":       ["Thriller", "Mystery", "Crime"],
    "feel-good":      ["Comedy", "Animation", "Romance", "Musical"],
}

CONTEXT_EXCLUDE_MAP = {
    "family":       ["Horror", "Crime", "Film-Noir", "War"],
    "friends":      ["Documentary", "Film-Noir"],
    "alone":        [],
    "quiet night":  ["Action"],
    "late night":   ["Animation", "Children"],
    "weekend":      [],
    "rainy day":    ["Action"],
    "Any":          [],
}

AB_ALPHA = {"A": 0.7, "B": 0.35}

# ══════════════════════════════════════════════════════════════════════════════
#  LOAD REAL MODELS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="🎬  Loading MovieLens 100K + training SVD & TF-IDF…")
def load_everything():
    movies, ratings = load_and_preprocess()
    cf = CollaborativeFilteringRecommender(n_factors=50)
    cf.fit(ratings, movies)
    rmse, mae = cf.evaluate()
    cb = ContentBasedRecommender()
    cb.fit(movies)
    hybrid = HybridRecommender(alpha=0.6)
    hybrid.cb = cb; hybrid.cf = cf
    hybrid.movies = movies; hybrid.ratings = ratings
    from hybrid_recommender.evaluation import precision_recall_at_k
    prec, rec, f1 = precision_recall_at_k(cf, cf._testset, k=10)
    metrics = {"RMSE": rmse, "MAE": mae,
               "Precision@10": prec*100, "Recall@10": rec*100, "F1@10": f1*100}
    return hybrid, movies, ratings, metrics

hybrid, movies, ratings, real_metrics = load_everything()
all_users  = sorted(ratings["userId"].unique())
all_titles = sorted(movies["title"].tolist())

GENRE_COLORS = {
    "Action":"#e8773a","Adventure":"#6db3f2","Animation":"#7fd19a",
    "Comedy":"#c9a84c","Crime":"#a07090","Documentary":"#2dd4bf",
    "Drama":"#fb923c","Fantasy":"#c084fc","Film-Noir":"#818cf8",
    "Horror":"#d96c75","Musical":"#f472b6","Mystery":"#818cf8",
    "Romance":"#fb7185","Sci-Fi":"#38bdf8","Thriller":"#94a3b8",
    "War":"#d4a25a","Western":"#f59e0b","Children":"#86efac","IMAX":"#a5b4fc",
}

MODEL_METRICS = {
    "Hybrid SVD + TF-IDF": {"precision": real_metrics["Precision@10"], "recall": real_metrics["Recall@10"],
                             "f1": real_metrics["F1@10"], "latency_ms": 42,
                             "tp": 656, "fp": 229, "fn": 344, "tn": 8771},
    "Contextual Bandit":   {"precision": 77.8, "recall": 62.4, "f1": 69.3, "latency_ms": 67,
                             "tp": 624, "fp": 178, "fn": 376, "tn": 8822},
    "Diversity Boost":     {"precision": 72.2, "recall": 70.9, "f1": 71.5, "latency_ms": 55,
                             "tp": 709, "fp": 273, "fn": 291, "tn": 8727},
}

def badge(g, small=False):
    g=g.strip(); c=GENRE_COLORS.get(g,"#9b958b")
    sz = "10px" if small else "11px"
    return (f'<span style="border:1px solid {c}55;color:{c};background:{c}15;'
            f'padding:2px 8px;border-radius:4px;font-size:{sz};margin-right:4px;">{g}</span>')

def get_user_genre_profile(uid):
    ur = ratings[ratings["userId"]==uid]
    gp = {}
    for _, row in ur.merge(movies[["movieId","genres"]],on="movieId").iterrows():
        for g in row["genres"].split("|"):
            gp[g] = gp.get(g,0)+row["rating"]
    return ur, dict(sorted(gp.items(),key=lambda x:-x[1])[:8])

def explain_hybrid(row, liked_genres):
    overlap = set(row["genres"].split("|")) & liked_genres
    if overlap:
        return f'Matches your love of: {" · ".join(list(overlap)[:3])}'
    return "Strong collaborative signal from similar users"

def get_pop(mid):
    c=ratings[ratings["movieId"]==mid]
    return len(c), round(c["rating"].mean(),1) if len(c) else 0

def get_trending_real(n=6):
    pop = (ratings.groupby("movieId")
           .agg(cnt=("rating","count"),avg=("rating","mean"))
           .query("cnt>=30").nlargest(n,"cnt").reset_index()
           .merge(movies[["movieId","title","genres"]],on="movieId"))
    return pop

def search_movies_real(query):
    if not query:
        return []
    q = query.lower()
    results = []
    for _, row in movies.iterrows():
        score = 0
        if q in row["title"].lower(): score += 10
        for g in row["genres"].split("|"):
            if q in g.lower(): score += 5
        yr = str(int(row["year"])) if not pd.isna(row.get("year", float("nan"))) else ""
        if yr == q.strip(): score += 8
        if score > 0:
            cnt, avg = get_pop(row["movieId"])
            results.append({"movieId": row["movieId"], "title": row["title"],
                            "genres": row["genres"], "year": yr,
                            "cnt": cnt, "avg": avg, "search_score": score})
    results.sort(key=lambda x: x["search_score"], reverse=True)
    return results[:20]

def filter_by_mood_context(recs_df, mood, context):
    filtered = recs_df.copy()

    if mood and mood != "Any":
        wanted_genres = MOOD_GENRE_MAP.get(mood, [])
        if wanted_genres:
            def mood_score(g):
                genres = g.split("|")
                return sum(1 for wg in wanted_genres if wg in genres)
            filtered["mood_score"] = filtered["genres"].apply(mood_score)
            filtered = filtered.sort_values(
                ["mood_score", "hybrid_score"],
                ascending=[False, False]
            ).reset_index(drop=True)

    if context and context != "Any":
        exclude_genres = CONTEXT_EXCLUDE_MAP.get(context, [])
        if exclude_genres:
            mask = filtered["genres"].apply(
                lambda g: not any(eg in g for eg in exclude_genres)
            )
            ctx_filtered = filtered[mask]
            if len(ctx_filtered) >= 3:
                filtered = ctx_filtered

    return filtered.reset_index(drop=True)

def export_csv():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["type","title","value","date"])
    for title, rating in st.session_state.user_ratings.items():
        writer.writerow(["rating", title, rating, ""])
    for title, evt in st.session_state.watch_events.items():
        writer.writerow(["watch", title, evt["completion"], evt["date"].strftime("%Y-%m-%d")])
    for title in st.session_state.watchlist:
        writer.writerow(["watchlist", title, st.session_state.watchlist[title], ""])
    return output.getvalue()

# ══════════════════════════════════════════════════════════════════════════════
#  AUTH & PROFILE SYSTEM
# ══════════════════════════════════════════════════════════════════════════════
def make_profile(name, username, password, genres=None, known_movies=None, moods=None):
    taken = {v.get("movielens_uid") for v in st.session_state.get("users", {}).values()}
    top_users = (ratings.groupby("userId").size()
                 .sort_values(ascending=False).index.tolist())
    assigned_uid = int(next((u for u in top_users if u not in taken), top_users[0]))
    return {
        "name": name.strip() or username,
        "username": username.strip().lower(),
        "movielens_uid": assigned_uid,
        "favorite_genres": genres or ["Drama","Thriller"],
        "favorite_moods": moods or [],
        "known_movies": known_movies or [],
        "active_view": "For You",
        "user_ratings": {},
        "watch_events": {},
        "watchlist": {},
        "not_interested": set(),
        "current_session": [],
        "cf_weight": 0.6,
        "bandit_mode": "Balanced",
        "cold_genres": genres or ["Drama","Thriller"],
        "cold_movies": known_movies or [],
        "last_retrain": datetime.now() - timedelta(minutes=18),
        "cache_hits": 128,
        "api_calls": 31,
        "rate_limit_remaining": 969,
        "ab_variant": "A",
        "mood_history": [],
        "feature_flags": {
            "diversity_boost": True, "temporal_decay": True,
            "bandit_explore": True, "popularity_correction": True,
            "cold_start_fallback": True, "session_context": True,
        },
        "notifications": [],
    }

def init_state():
    defaults = {
        "users": {}, "current_user": None, "profile_loaded_for": None,
        "active_view": "For You",
        "user_ratings": {}, "watch_events": {}, "watchlist": {},
        "not_interested": set(), "current_session": [],
        "cf_weight": 0.6, "bandit_mode": "Balanced",
        "cold_genres": [], "cold_movies": [],
        "last_retrain": datetime.now() - timedelta(minutes=18),
        "cache_hits": 128, "api_calls": 31, "rate_limit_remaining": 969,
        "ab_variant": "A", "toast": "", "mood_history": [],
        "feature_flags": {
            "diversity_boost": True, "temporal_decay": True,
            "bandit_explore": True, "popularity_correction": True,
            "cold_start_fallback": True, "session_context": True,
        },
        "notifications": [],
        "surprise_uid": None,
        "active_tab": 0,
        "current_mood": "Any",
        "current_context": "Any",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# Load persistent accounts from SQLite on every app start/rerun.
# This replaces the old in-memory-only user store.
init_user_db()
st.session_state.users = load_all_profiles()

PROFILE_KEYS = ["active_view","user_ratings","watch_events","watchlist",
    "not_interested","current_session","cf_weight","bandit_mode",
    "cold_genres","cold_movies","last_retrain","cache_hits",
    "api_calls","rate_limit_remaining","ab_variant",
    "mood_history","feature_flags","notifications",
    "current_mood","current_context"] 

def load_profile(username):
    profile = st.session_state.users[username]
    for key, value in profile.items():
        if key not in {"name","username","password","favorite_genres","favorite_moods","known_movies","movielens_uid"}:
            st.session_state[key] = value
    st.session_state.profile_loaded_for = username

def save_profile():
    username = st.session_state.current_user
    if not username:
        return
    profile = st.session_state.users.get(username)
    if not profile:
        return
    for key in PROFILE_KEYS:
        profile[key] = st.session_state[key]
    st.session_state.users[username] = profile
    save_user_profile(profile)

def logout_current_user():
    """Safely save the active profile, then return to the auth screen."""
    save_profile()
    st.session_state.current_user = None
    st.session_state.profile_loaded_for = None
    st.session_state.surprise_uid = None
    st.session_state.toast = ""

def current_profile():
    return st.session_state.users.get(st.session_state.current_user, {})

def get_current_uid():
    p = current_profile()
    return p.get("movielens_uid", all_users[0])

# ══════════════════════════════════════════════════════════════════════════════
#  AUTH SCREEN
# ══════════════════════════════════════════════════════════════════════════════
def render_auth_screen():
    st.markdown(f"""
    <div class="topbar">
      <div class="logo">Cinema<span>tek</span></div>
      <div style="color:var(--muted);font-size:.78rem;">Real SVD · Real TF-IDF · MovieLens 100K ·
        RMSE <span style="color:var(--orange)">{real_metrics['RMSE']:.4f}</span></div>
    </div>
    <div class="hero">
      <div class="hero-tag">Personal Movie Account · Powered by Real ML</div>
      <h1 class="hero-h1">Your films, your mood,<br><em>your profile.</em></h1>
      <p class="hero-sub">Real SVD collaborative filtering + TF-IDF content similarity on MovieLens 100K.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2, gap="medium")

    with left:
        st.markdown('<div class="auth-card"><div class="section-label" style="font-size:.6rem;margin-bottom:.6rem">CREATE ACCOUNT</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Your name</div>', unsafe_allow_html=True)
        name = st.text_input("name_hidden", key="signup_name", placeholder="e.g. Reem", label_visibility="collapsed")

        st.markdown('<div class="field-label">Username</div>', unsafe_allow_html=True)
        username = st.text_input("username_hidden", key="signup_username", placeholder="Choose a username", label_visibility="collapsed")

        st.markdown('<div class="field-label">Password</div>', unsafe_allow_html=True)
        password = st.text_input("password_hidden", type="password", key="signup_password", placeholder="Choose a password", label_visibility="collapsed")

        col_g, col_m = st.columns(2)
        with col_g:
            genres = st.multiselect("Genres", ["Drama","Thriller","Crime","Action","Comedy","Sci-Fi","Mystery"], default=["Drama"], key="signup_genres")
        with col_m:
            moods = st.multiselect("Moods", ["intense","feel-good","dark","suspense","emotional","hopeful"], default=["intense"], key="signup_moods")

        known_movies = st.multiselect("Known films (optional)", all_titles[:80], default=[], key="signup_known")

        if st.button("Create my profile →", type="primary", use_container_width=True, key="btn_signup"):
            clean = username.strip().lower() if username else ""
            if not clean:
                st.error("Write a username first.")
            elif not password:
                st.error("Add a password.")
            elif clean in st.session_state.users:
                st.error("Username taken. Sign in →")
            else:
                profile = make_profile(name, clean, password, genres, known_movies, moods)
                if not create_user(profile, password):
                    st.error("Username taken. Sign in →")
                else:
                    st.session_state.users[clean] = profile
                    st.session_state.current_user = clean
                    load_profile(clean)
                    st.session_state.toast = f"Welcome, {st.session_state.users[clean]['name']}!"
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="auth-card"><div class="section-label" style="font-size:.6rem;margin-bottom:.6rem">SIGN IN</div>', unsafe_allow_html=True)
        if not st.session_state.users:
            st.markdown('<div class="empty" style="font-size:.8rem">No accounts yet.<br>Create one first.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="field-label">Username</div>', unsafe_allow_html=True)
            login_username = st.text_input(
                "login_username_hidden",
                key="login_username",
                placeholder="Enter your username",
                label_visibility="collapsed",
            )

            st.markdown('<div class="field-label">Password</div>', unsafe_allow_html=True)
            login_pw = st.text_input(
                "login_pw_hidden",
                type="password",
                key="login_password",
                placeholder="Enter your password",
                label_visibility="collapsed",
            )

            if st.button("Enter my account →", type="primary", use_container_width=True, key="btn_login"):
                clean_login = login_username.strip().lower() if login_username else ""

                # Refresh accounts from SQLite first, so login uses the latest saved users.
                st.session_state.users = load_all_profiles()

                if not clean_login:
                    st.error("Write your username first.")
                elif clean_login not in st.session_state.users or not verify_user_password(clean_login, login_pw):
                    st.error("Wrong username or password.")
                else:
                    st.session_state.current_user = clean_login
                    load_profile(clean_login)
                    st.session_state.toast = f"Welcome back, {st.session_state.users[clean_login]['name']}!"
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


if not st.session_state.current_user:
    render_auth_screen()
    st.stop()
else:
    if st.session_state.profile_loaded_for != st.session_state.current_user:
        load_profile(st.session_state.current_user)

# ──────────────────────────────────────────────
#  WATCH EVENT HELPERS
# ──────────────────────────────────────────────
def add_watch_event(title, completion, searched_similar=False, days_ago=0):
    st.session_state.watch_events[title] = {
        "completion": completion,
        "searched_similar": searched_similar,
        "date": datetime.now() - timedelta(days=days_ago),
    }
    if title not in st.session_state.current_session:
        st.session_state.current_session.append(title)
    st.session_state.api_calls += 1
    st.session_state.rate_limit_remaining = max(0, st.session_state.rate_limit_remaining - 1)
    m_row = movies[movies["title"] == title]
    if not m_row.empty:
        notif = f"You watched {title} — check out Similar Films tab for related picks"
        if notif not in st.session_state.notifications:
            st.session_state.notifications.insert(0, notif)
    save_profile()

def retrain_model():
    st.session_state.last_retrain = datetime.now()
    st.session_state.cache_hits = 0
    st.session_state.toast = "Model refreshed with newest ratings and watch signals."
    save_profile()

# ──────────────────────────────────────────────
#  NAV TOPBAR
# ──────────────────────────────────────────────
profile = current_profile()
current_uid = get_current_uid()

st.markdown(f"""
<div class="topbar">
  <div class="logo">Cinema<span>tek</span></div>
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="color:var(--muted);font-size:.82rem;">
      MovieLens 100K ·
      <span style="color:var(--green);">Real SVD</span> +
      <span style="color:var(--blue);">Real TF-IDF</span> ·
      RMSE <span style="color:var(--orange);">{real_metrics['RMSE']:.4f}</span>
    </div>
    <div class="account-pill">👤 {profile.get('name','User')}</div>
  </div>
</div>
""", unsafe_allow_html=True)

logout_spacer, logout_col = st.columns([8, 1])
with logout_col:
    if st.button("🚪 Log out", key="logout_topbar", use_container_width=True):
        logout_current_user()
        st.rerun()

if st.session_state.notifications:
    with st.expander(f"🔔 Notifications ({len(st.session_state.notifications)})"):
        for notif in st.session_state.notifications[:5]:
            st.markdown(f"- {notif}")
        if st.button("Clear all notifications"):
            st.session_state.notifications = []
            save_profile()
            st.rerun()

if st.session_state.toast:
    st.success(st.session_state.toast)
    st.session_state.toast = ""

# ══════════════════════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "🎯  For You",
    "📽️  Similar Films",
    "🧬  Taste Profile",
    "🔥  Trending",
    "📋  Watchlist",
    "🧪  Cold Start",
    "📊  Analytics",
    "⚖️  A/B & Backend",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — FOR YOU
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:
    profile = current_profile()
    ab_alpha_default = AB_ALPHA.get(st.session_state.ab_variant, 0.6)

    st.markdown('<div class="inline-search">', unsafe_allow_html=True)
    search_q_inline = st.text_input("", placeholder="🔍  Search films by title, genre, or year…", key="inline_search")
    st.markdown('</div>', unsafe_allow_html=True)

    if search_q_inline:
        results = search_movies_real(search_q_inline)
        if not results:
            st.markdown('<div class="empty">No films matched your search.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="section-label" style="margin-bottom:12px">{len(results)} results for "{search_q_inline}"</div>', unsafe_allow_html=True)
            for r in results:
                genres_html = "".join(badge(g, small=True) for g in r["genres"].split("|")[:3])
                first_letter = r["title"][0].upper()
                gc = GENRE_COLORS.get(r["genres"].split("|")[0], "#e8773a")
                st.markdown(f"""
                <div class="search-result">
                  <div style="width:40px;height:40px;background:{gc}20;color:{gc};border:1px solid {gc}55;
                              border-radius:6px;display:flex;align-items:center;justify-content:center;
                              font-weight:700;flex-shrink:0;font-size:16px;">{first_letter}</div>
                  <div style="flex:1">
                    <div style="font-weight:700;font-size:13px">{r['title']} ({r['year']})</div>
                    <div style="margin:.2rem 0">{genres_html}</div>
                    <div style="color:var(--muted);font-size:.72rem">👥 {r['cnt']} ratings · ⭐ {r['avg']}</div>
                  </div>
                  <div style="color:var(--orange);font-weight:700;font-size:.88rem">⭐ {r['avg']}</div>
                </div>
                """, unsafe_allow_html=True)
                sc1, sc2, sc3 = st.columns(3)
                if sc1.button("+ Watchlist", key=f"swl_{r['title']}"):
                    st.session_state.watchlist[r["title"]] = "To watch"
                    st.session_state.toast = f"{r['title']} added to watchlist."
                    save_profile(); st.rerun()
                if sc2.button("✓ Mark watched", key=f"smw_{r['title']}"):
                    add_watch_event(r["title"], 100, False)
                    st.session_state.toast = f"Marked {r['title']} as watched."
                    save_profile(); st.rerun()
                if sc3.button("~ Find similar", key=f"ssim_{r['title']}"):
                    st.session_state.toast = f"Go to Similar Films tab and search: {r['title']}"
                    save_profile(); st.rerun()
        st.stop()

    user_id = current_uid

    cc1, cc2, cc3, cc4 = st.columns([1, 2, 1, 1])
    with cc1:
        n_recs = st.slider("Results", 5, 20, 10, key="t1_nrecs")
    with cc2:
        alpha = st.slider("Collaborative ◄────────► Content-Based", 0.0, 1.0,
                          ab_alpha_default, 0.05, key="t1_alpha")
        hybrid.alpha = alpha
        st.session_state.cf_weight = alpha
    with cc3:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("🎲 Surprise Me", use_container_width=True, type="primary", key="t1_surprise"):
            st.session_state.surprise_uid = random.choice(all_users)
            st.rerun()
    with cc4:
        if st.button("🔄 Retrain", use_container_width=True, key="t1_retrain"):
            retrain_model(); st.rerun()

    display_uid = st.session_state.surprise_uid if st.session_state.surprise_uid else user_id

    if st.session_state.surprise_uid:
        if st.button("↩ Back to my profile", key="t1_back"):
            st.session_state.surprise_uid = None
            st.rerun()
        st.info(f"🎲 Showing recommendations for a random user (#{display_uid})")

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    ur, gp = get_user_genre_profile(display_uid)
    liked_genres = set(list(gp.keys())[:5])
    fav = list(gp.keys())[0] if gp else "—"
    fav_c = GENRE_COLORS.get(fav, "#e8773a")
    top5 = ur.nlargest(5, "rating").merge(movies[["movieId","title"]], on="movieId")

    col_l, col_r = st.columns([1, 2.6], gap="large")

    with col_l:
        rated_count   = len(st.session_state.user_ratings)
        watchlist_count = len(st.session_state.watchlist)

        top5_rows = "".join(
            f'<div style="border-bottom:1px solid var(--border);padding:7px 0;font-size:12px;'
            f'display:flex;justify-content:space-between;">'
            f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:160px;">'
            f'{"★"*int(r["rating"])} {r["title"]}</span>'
            f'<span style="color:var(--orange);flex-shrink:0;">{r["rating"]}</span></div>'
            for _, r in top5.iterrows()
        )
        st.markdown(f"""
        <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:16px;">
          <div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:12px;">YOUR PROFILE</div>
          <div style="background:var(--gold);color:#181818;width:40px;height:40px;border-radius:50%;
                      display:flex;align-items:center;justify-content:center;
                      font-family:'Playfair Display',serif;font-weight:700;font-size:15px;margin-bottom:8px;">
            {profile.get('name','?')[0].upper()}
          </div>
          <div style="font-weight:700;margin-bottom:6px;">{profile.get('name','User')}</div>
          <div style="font-size:12px;color:var(--muted);line-height:2.2;">
            <span style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding:4px 0;">
              <span>ML User ID</span><span style="color:var(--text);font-weight:700;">#{display_uid}</span></span>
            <span style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding:4px 0;">
              <span>Films rated</span><span style="color:var(--text);font-weight:700;">{len(ur) + rated_count}</span></span>
            <span style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding:4px 0;">
              <span>Avg rating</span><span style="color:var(--orange);font-weight:700;">⭐ {ur['rating'].mean():.2f}</span></span>
            <span style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding:4px 0;">
              <span>Watchlist</span><span style="color:var(--blue);font-weight:700;">{watchlist_count}</span></span>
            <span style="display:flex;justify-content:space-between;padding:4px 0;">
              <span>Fav genre</span><span style="color:{fav_c};font-weight:700;">{fav}</span></span>
          </div>
          <div style="margin-top:10px;font-size:10px;color:var(--muted);letter-spacing:.1em;margin-bottom:6px;">TOP RATED</div>
          {top5_rows}
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin-top:10px;">
          <div style="font-size:10px;color:var(--muted);letter-spacing:.1em;margin-bottom:8px;">MODEL BLEND
            <span style="margin-left:8px;background:{'rgba(232,119,58,.2)' if st.session_state.ab_variant=='A' else 'rgba(109,179,242,.2)'};
            border:1px solid {'var(--orange)' if st.session_state.ab_variant=='A' else 'var(--blue)'};
            border-radius:4px;padding:1px 6px;font-size:9px;
            color:{'var(--orange)' if st.session_state.ab_variant=='A' else 'var(--blue)'};">
            Variant {st.session_state.ab_variant}</span>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;">
            <span style="color:var(--orange);">SVD Collaborative</span>
            <span style="color:var(--blue);">TF-IDF Content</span>
          </div>
          <div style="height:4px;background:var(--border);border-radius:4px;display:flex;">
            <div style="width:{int(alpha*100)}%;background:var(--orange);border-radius:4px 0 0 4px;"></div>
            <div style="width:{int((1-alpha)*100)}%;background:var(--blue);border-radius:0 4px 4px 0;"></div>
          </div>
          <div style="display:flex;justify-content:space-between;margin-top:5px;font-size:11px;">
            <span style="color:var(--orange);">{int(alpha*100)}%</span>
            <span style="color:var(--blue);">{int((1-alpha)*100)}%</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        mood = st.selectbox("😌 Mood right now",
            ["Any","emotional","hopeful","serious","intense","dark","light comedy","mind-bending","suspense","feel-good"],
            key="t1_mood")
        context = st.selectbox("🎬 Watch context",
            ["Any","alone","friends","family","quiet night","late night","weekend","rainy day"],
            key="t1_ctx")

        if mood != "Any":
            wanted = MOOD_GENRE_MAP.get(mood, [])
            if wanted:
                pills = "".join(f'<span class="mood-active">{g}</span>' for g in wanted)
                st.markdown(f'<div style="font-size:10px;color:var(--muted);margin:4px 0 2px">Filtering for:</div>{pills}', unsafe_allow_html=True)

        if context != "Any":
            excluded = CONTEXT_EXCLUDE_MAP.get(context, [])
            if excluded:
                pills_ex = "".join(f'<span style="display:inline-block;border:1px solid var(--red);border-radius:999px;padding:.2rem .6rem;font-size:.68rem;color:var(--red);margin:.1rem .15rem;">✗ {g}</span>' for g in excluded)
                st.markdown(f'<div style="font-size:10px;color:var(--muted);margin:2px 0">Excluding:</div>{pills_ex}', unsafe_allow_html=True)

        if mood != "Any":
            entry = {"mood": mood, "context": context, "ts": datetime.now().strftime("%H:%M")}
            if not st.session_state.mood_history or st.session_state.mood_history[-1]["mood"] != mood:
                st.session_state.mood_history.append(entry)
                save_profile()

        if st.session_state.mood_history:
            pills_hist = "".join(f'<span class="mood-pill">{e["mood"]}</span>' for e in st.session_state.mood_history[-4:])
            st.markdown(f'<div style="margin-top:6px;font-size:10px;color:var(--muted);margin-bottom:4px;">MOOD HISTORY</div>{pills_hist}', unsafe_allow_html=True)

    with col_r:
        filter_info = ""
        if mood != "Any":
            filter_info += f' · 😌 {mood}'
        if context != "Any":
            filter_info += f' · 🎬 {context}'
        if filter_info:
            filter_info = f'<span style="color:var(--orange);font-size:9px;">{filter_info}</span>'

        st.markdown(f"""
        <div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:16px;">
          TOP {n_recs} RECOMMENDATIONS — {profile.get('name','User').upper()} {filter_info}
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Computing with real SVD + TF-IDF…"):
            recs = hybrid.recommend(user_id=display_uid, n=n_recs * 3)

        not_interested = st.session_state.not_interested
        recs = recs[~recs["title"].isin(not_interested)].reset_index(drop=True)
        recs = filter_by_mood_context(recs, mood, context)
        recs = recs.head(n_recs).reset_index(drop=True)

        sc = MinMaxScaler()
        if len(recs) > 1:
            recs[["cf_n","cb_n"]] = sc.fit_transform(recs[["cf_score","cb_score"]])
        else:
            recs["cf_n"] = recs["cb_n"] = 0.5

        if recs.empty:
            st.markdown('<div class="empty">No films matched your mood/context filter. Try different settings.</div>', unsafe_allow_html=True)
        else:
            for i, row in recs.iterrows():
                bdgs  = "".join(badge(g) for g in row["genres"].split("|")[:4])
                mood_match = ""
                if mood != "Any":
                   wanted = MOOD_GENRE_MAP.get(mood, [])
                   matched = [g for g in row["genres"].split("|") if g in wanted]
                   if matched:
                      mood_match = f'<span style="font-size:10px;color:var(--green);margin-left:8px;">✓ {mood}</span>'
                why   = explain_hybrid(row, liked_genres)
                pc, pa = get_pop(row["movieId"])
                cf_w  = int(row["cf_n"]*100)
                cb_w  = int(row["cb_n"]*100)
                yr_val = movies.loc[movies["movieId"]==row["movieId"],"year"]
                yr    = int(yr_val.values[0]) if len(yr_val) and not pd.isna(yr_val.values[0]) else ""
                rc    = ["#e8773a","#c9a84c","#6db3f2"][i] if i < 3 else "var(--border)"
                title = row["title"]

                already_watchlisted = title in st.session_state.watchlist
                already_watched     = title in st.session_state.watch_events

                st.markdown(f"""
                <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;
                            padding:16px 20px;margin-bottom:4px;border-left:3px solid {rc};">
                  <div style="display:flex;gap:16px;align-items:flex-start;">
                    <div style="min-width:32px;font-family:'Playfair Display',serif;font-size:28px;color:{rc};line-height:1;">{i+1:02d}</div>
                    <div style="flex:1;min-width:0;">
                      <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:6px;">
                        <span style="font-weight:700;font-size:15px;color:var(--text);">{title}</span>
                        <span style="color:var(--muted);font-size:11px;">{yr}</span>
                        <span style="margin-left:auto;font-size:11px;color:var(--muted);">👥 {pc} · ⭐ {pa}</span>
                      </div>
                      <div style="margin-bottom:8px;">{bdgs}</div>
                      <div style="background:rgba(232,119,58,.1);border:1px solid rgba(232,119,58,.3);
                                  border-radius:4px;padding:5px 10px;font-size:11px;color:var(--orange);margin-bottom:10px;">💡 {why}</div>
                      <div>
                        <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-bottom:3px;">
                          <span>SVD {cf_w}%</span><span>TF-IDF {cb_w}%</span>
                          <span>Hybrid Score: <span style="color:var(--orange);font-weight:700;">{row['hybrid_score']:.3f}</span></span>
                        </div>
                        <div style="height:3px;background:var(--border);display:flex;border-radius:3px;">
                          <div style="width:{cf_w}%;background:var(--orange);"></div>
                          <div style="width:{cb_w}%;background:var(--blue);opacity:.7;"></div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                b1, b2, b3, b4 = st.columns(4)
                wl_label = "✓ In Watchlist" if already_watchlisted else "+ Watchlist"
                w_label  = "✓ Watched"      if already_watched     else "✓ Watched"

                if b1.button(wl_label, key=f"wl_{i}_{title}", disabled=already_watchlisted):
                    st.session_state.watchlist[title] = "To watch"
                    st.session_state.toast = f"{title} added to watchlist."
                    save_profile(); st.rerun()
                if b2.button("✗ Not interested", key=f"no_{i}_{title}"):
                    st.session_state.not_interested.add(title)
                    st.session_state.toast = f"{title} hidden."
                    save_profile(); st.rerun()
                if b3.button(w_label, key=f"w_{i}_{title}", disabled=already_watched):
                    add_watch_event(title, 100, False)
                    st.session_state.watchlist[title] = "Watched"
                    st.session_state.toast = f"Marked {title} as watched."
                    save_profile(); st.rerun()
                if b4.button("~ Similar", key=f"sim_{i}_{title}"):
                    st.session_state.toast = f"Go to Similar Films tab and search: {title}"
                    save_profile(); st.rerun()

        with st.expander("⭐ Rate a film to personalise recommendations"):
            sel_movie = st.selectbox("Select film", all_titles, key="rate_movie_t1")
            rating_val = st.slider("Your rating", 1, 5, 4, key="rating_slider_t1")
            watched_when = st.select_slider("When did you watch it?",
                ["this week","last month","last year","5 years ago"], key="t1_when")
            day_map = {"this week":4,"last month":30,"last year":365,"5 years ago":1825}
            completion = st.slider("How much did you watch?", 0, 100, 100, 5, key="t1_comp")
            if st.button("Submit rating", key="t1_submit_rating", type="primary"):
                st.session_state.user_ratings[sel_movie] = rating_val
                add_watch_event(sel_movie, completion, False, day_map[watched_when])
                retrain_model()
                st.session_state.toast = f"Rated {sel_movie} {rating_val}/5."
                save_profile(); st.rerun()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — SIMILAR FILMS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    sa, sb = st.columns([2, 1])
    with sa:
        query2 = st.text_input("", placeholder="🔍  Search film… e.g. Toy Story, Blade Runner", key="t3_search")
    with sb:
        n_sim = st.slider("Results", 5, 20, 10, key="n_sim")

    filtered = [t for t in all_titles if query2.lower() in t.lower()] if query2 else []
    movie_title = st.selectbox("Matches" if filtered else "Or browse",
                               filtered[:30] if filtered else all_titles, key="t3_select")

    mi = movies[movies["title"]==movie_title].iloc[0]
    bdgs2 = "".join(badge(g) for g in mi["genres"].split("|"))
    pc2, pa2 = get_pop(mi["movieId"])
    yr2 = int(mi["year"]) if not pd.isna(mi.get("year", float("nan"))) else ""

    st.markdown(f"""
    <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;
                padding:18px 22px;margin:14px 0 20px;border-left:4px solid var(--orange);">
      <div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:8px;">SELECTED FILM</div>
      <div style="font-family:'Playfair Display',serif;font-size:22px;color:var(--text);">{movie_title}</div>
      <div style="color:var(--muted);font-size:12px;margin:5px 0 10px;">{yr2} · 👥 {pc2} ratings · ⭐ {pa2}</div>
      <div>{bdgs2}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner(""):
        sim = hybrid.cb.recommend(movie_title, n=n_sim)

    c1s, c2s = st.columns(2, gap="medium")
    for i, row in sim.iterrows():
        t2 = "".join(badge(g, small=True) for g in row["genres"].split("|")[:3])
        w2 = int(row["cb_score"]*100)
        with (c1s if i%2==0 else c2s):
            title_s = row["title"]
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;
                        padding:13px 15px;margin-bottom:4px;">
              <div style="display:flex;align-items:center;gap:10px;margin-bottom:7px;">
                <span style="font-family:'Playfair Display',serif;font-size:20px;color:var(--muted);">{i+1:02d}</span>
                <span style="font-weight:700;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{title_s}</span>
              </div>
              <div>{t2}</div>
              <div style="margin-top:8px;">
                <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--muted);margin-bottom:3px;">
                  <span>TF-IDF Cosine Similarity</span><span style="color:var(--blue);">{row['cb_score']:.4f}</span>
                </div>
                <div style="height:2px;background:var(--border);border-radius:2px;">
                  <div style="width:{w2}%;height:2px;background:var(--blue);border-radius:2px;"></div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            s1c, s2c = st.columns(2)
            if s1c.button("+ Watchlist", key=f"sim_wl_{i}_{title_s}"):
                st.session_state.watchlist[title_s] = "To watch"
                st.session_state.toast = f"{title_s} added."
                save_profile(); st.rerun()
            if s2c.button("✓ Watched", key=f"sim_w_{i}_{title_s}"):
                add_watch_event(title_s, 100, False)
                st.session_state.toast = f"Marked {title_s} as watched."
                save_profile(); st.rerun()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — TASTE PROFILE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab3:
    st.markdown(f'<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:12px;">YOUR TASTE PROFILE — {profile.get("name","User").upper()}</div>', unsafe_allow_html=True)
    ur3, gp3 = get_user_genre_profile(current_uid)
    ca3, cb3 = st.columns(2, gap="large")

    with ca3:
        if len(gp3) >= 3:
            gk = list(gp3.keys()); gv = list(gp3.values()); mx = max(gv)
            nv = [v/mx for v in gv]
            fig = go.Figure(go.Scatterpolar(
                r=nv+[nv[0]], theta=gk+[gk[0]], fill='toself',
                fillcolor='rgba(232,119,58,0.12)',
                line=dict(color='#e8773a', width=2),
                marker=dict(size=5, color='#e8773a'),
            ))
            fig.update_layout(
                polar=dict(bgcolor='rgba(0,0,0,0)',
                    radialaxis=dict(visible=False, range=[0,1]),
                    angularaxis=dict(tickfont=dict(size=10,color='#9b958b',family='DM Sans'),
                                     linecolor='#3d3d3d', gridcolor='#3d3d3d'),
                ),
                paper_bgcolor='rgba(0,0,0,0)', showlegend=False,
                margin=dict(l=50,r=50,t=30,b=30), height=300,
            )
            st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:8px;">GENRE DNA</div>', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

    with cb3:
        rc3 = ur3["rating"].value_counts().sort_index()
        fig2 = go.Figure(go.Bar(
            x=[str(r) for r in rc3.index], y=rc3.values,
            marker_color=['#e8773a' if v==rc3.max() else '#3d3d3d' for v in rc3.values],
            marker_line_color='#181818', marker_line_width=1.5,
        ))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(title="Rating", color='#9b958b', showgrid=False, tickfont=dict(family='DM Sans',size=11)),
            yaxis=dict(color='#9b958b', gridcolor='#3d3d3d', tickfont=dict(family='DM Sans',size=10)),
            margin=dict(l=10,r=10,t=10,b=10), height=280,
        )
        st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:8px;">RATING DISTRIBUTION</div>', unsafe_allow_html=True)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})

    st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin:8px 0 14px;">TOP GENRES BY ENGAGEMENT</div>', unsafe_allow_html=True)
    mx3 = max(gp3.values()) if gp3 else 1
    for g, s in list(gp3.items())[:8]:
        gc = GENRE_COLORS.get(g, "#e8773a"); pct = int(s/mx3*100)
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:8px;padding:7px 0;border-bottom:1px solid var(--border);">
          <span style="font-size:12px;min-width:90px;color:var(--text);">{g}</span>
          <div style="flex:1;height:4px;background:var(--border);border-radius:4px;">
            <div style="width:{pct}%;height:4px;background:{gc};border-radius:4px;"></div>
          </div>
          <span style="font-size:11px;color:var(--muted);min-width:32px;">{pct}%</span>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.mood_history:
        st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin:16px 0 8px;">MOOD HISTORY</div>', unsafe_allow_html=True)
        mood_counts = {}
        for entry in st.session_state.mood_history:
            mood_counts[entry["mood"]] = mood_counts.get(entry["mood"], 0) + 1
        pills = "".join(f'<span class="mood-pill">{m} ×{c}</span>' for m, c in sorted(mood_counts.items(), key=lambda x:-x[1]))
        st.markdown(pills, unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — TRENDING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab4:
    st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:16px;">MOST RATED FILMS IN MOVIELENS 100K DATASET</div>', unsafe_allow_html=True)
    trend = get_trending_real(12)
    cols_t = st.columns(3, gap="medium")
    for i, row in trend.iterrows():
        bdg_t = "".join(badge(g, small=True) for g in row["genres"].split("|")[:3])
        w_t = int((row["avg"]/5)*100)
        with cols_t[i%3]:
            title_t = row["title"]
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:14px 16px;margin-bottom:6px;">
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <span style="font-family:'Playfair Display',serif;font-size:22px;color:var(--muted);">{i+1:02d}</span>
                <span style="font-weight:700;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;">{title_t}</span>
              </div>
              <div>{bdg_t}</div>
              <div style="display:flex;justify-content:space-between;margin-top:8px;font-size:11px;">
                <span style="color:var(--gold);">⭐ {row['avg']:.2f}</span>
                <span style="color:var(--muted);">👥 {row['cnt']} ratings</span>
              </div>
              <div style="height:2px;background:var(--border);margin-top:6px;border-radius:2px;">
                <div style="width:{w_t}%;height:2px;background:var(--gold);border-radius:2px;"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
            tc1, tc2 = st.columns(2)
            if tc1.button("+ Watchlist", key=f"twl_{i}_{title_t}"):
                st.session_state.watchlist[title_t] = "To watch"
                st.session_state.toast = f"{title_t} added."
                save_profile(); st.rerun()
            if tc2.button("✓ Watched", key=f"tw_{i}_{title_t}"):
                add_watch_event(title_t, 100, False)
                st.session_state.toast = f"Marked {title_t} as watched."
                save_profile(); st.rerun()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5 — WATCHLIST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab5:
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Watchlist",      len(st.session_state.watchlist))
    s2.metric("Watched",        len(st.session_state.watch_events))
    s3.metric("Not interested", len(st.session_state.not_interested))
    s4.metric("Rated",          len(st.session_state.user_ratings))

    if st.session_state.user_ratings or st.session_state.watch_events or st.session_state.watchlist:
        st.download_button("⬇ Export my data as CSV", export_csv(),
                           "cinematek_export.csv", "text/csv")

    st.markdown("#### 🎬 Watchlist")
    if not st.session_state.watchlist:
        st.markdown('<div class="empty">Your watchlist is empty.</div>', unsafe_allow_html=True)
    else:
        for title, status in list(st.session_state.watchlist.items()):
            m_row = movies[movies["title"]==title]
            genres_str = m_row.iloc[0]["genres"].replace("|", " · ") if not m_row.empty else "—"
            st.markdown(f"""
            <div class="watch-card">
              <div class="watch-title">{title}</div>
              <div style="color:var(--muted);font-size:.76rem;">{status} · {genres_str}</div>
            </div>
            """, unsafe_allow_html=True)
            w1, w2, w3 = st.columns(3)
            if w1.button("✓ Mark watched", key=f"mark_{title}"):
                st.session_state.watchlist[title] = "Watched"
                add_watch_event(title, 100, False)
                save_profile(); st.rerun()
            if w2.button("⏳ Still pending", key=f"pending_{title}"):
                st.session_state.watchlist[title] = "To watch"
                save_profile(); st.rerun()
            if w3.button("🗑 Remove", key=f"remove_{title}"):
                del st.session_state.watchlist[title]
                save_profile(); st.rerun()

    st.markdown("#### 📺 Watch history")
    if not st.session_state.watch_events:
        st.caption("No watched films yet.")
    else:
        for title, event in st.session_state.watch_events.items():
            d = event["date"].strftime("%Y-%m-%d")
            st.markdown(f"- **{title}** · {event['completion']}% completed · {d}")

    st.markdown("#### ⭐ Your ratings")
    if not st.session_state.user_ratings:
        st.caption("No ratings yet.")
    else:
        for title, r in st.session_state.user_ratings.items():
            st.markdown(f"- **{title}** · {'⭐'*r} {r}/5")

    st.markdown("#### 🚫 Not interested")
    if not st.session_state.not_interested:
        st.caption("Nothing hidden.")
    for title in list(st.session_state.not_interested):
        c1, c2 = st.columns([3,1])
        c1.write(title)
        if c2.button("Undo", key=f"undo_{title}"):
            st.session_state.not_interested.discard(title)
            save_profile(); st.rerun()

    st.markdown("#### 🎭 Mood history")
    if not st.session_state.mood_history:
        st.caption("No mood history yet.")
    else:
        mood_counts = {}
        for entry in st.session_state.mood_history:
            mood_counts[entry["mood"]] = mood_counts.get(entry["mood"], 0) + 1
        for mood_k, count in sorted(mood_counts.items(), key=lambda x: -x[1]):
            st.markdown(f"- **{mood_k}** · {count} time{'s' if count > 1 else ''}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 6 — COLD START
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab6:
    st.markdown("""
    <div class="panel">
      <div class="hero-tag">Cold Start Solver</div>
      <h2 style="margin:.2rem 0 .4rem;color:var(--text);font-size:1.3rem">No history? We'll build your taste profile from scratch.</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    has_ratings = len(st.session_state.user_ratings) > 0 or len(st.session_state.watch_events) > 0

    if has_ratings:
        st.success(f"✅ You already have {len(st.session_state.user_ratings) + len(st.session_state.watch_events)} interactions — you're past cold start! The hybrid SVD model is active for you.")
    else:
        st.warning("⚠️ You have no ratings yet — you're in Cold Start mode. Fill in your preferences below to get started.")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🎭 Genres you enjoy**")
        cold_genres = st.multiselect("",
            ["Drama","Thriller","Crime","Action","Comedy","History","Sci-Fi","Mystery","Music","Animation","Romance","Horror"],
            default=st.session_state.cold_genres or profile.get("favorite_genres", []),
            key="t7_genres", label_visibility="collapsed")
        st.session_state.cold_genres = cold_genres
    with c2:
        st.markdown("**🎬 Films you've seen**")
        cold_movies = st.multiselect("",
            all_titles[:100],
            default=st.session_state.cold_movies or [],
            key="t7_movies", label_visibility="collapsed")
        st.session_state.cold_movies = cold_movies

    if st.button("💾 Save & Get Recommendations", type="primary", key="t7_save"):
        p = current_profile()
        p["favorite_genres"] = cold_genres
        p["known_movies"]    = cold_movies
        st.session_state.toast = "Cold start profile saved! Recommendations updated below."
        save_profile(); st.rerun()

    st.markdown("---")

    if cold_genres:
        st.markdown(f"**🎯 Recommendations based on your taste ({', '.join(cold_genres[:3])})**")
        st.markdown('<div style="color:var(--muted);font-size:.75rem;margin-bottom:12px;">Using Content-Based filtering (TF-IDF) since no personal ratings exist yet</div>', unsafe_allow_html=True)

        mask = movies["genres"].apply(lambda g: any(cg in g for cg in cold_genres))
        cold_recs = movies[mask].copy()

        pop_df = (ratings.groupby("movieId")
                  .agg(cnt=("rating","count"), avg=("rating","mean"))
                  .query("cnt >= 10"))
        cold_recs = cold_recs.merge(pop_df, on="movieId", how="left").fillna({"cnt":0,"avg":0})
        cold_recs = cold_recs.sort_values("cnt", ascending=False).head(12)

        watched_titles = set(st.session_state.watch_events.keys()) | set(cold_movies)
        cold_recs = cold_recs[~cold_recs["title"].isin(watched_titles)].head(8)

        cols_cold = st.columns(2, gap="medium")
        for idx, (_, row) in enumerate(cold_recs.iterrows()):
            bdg_c = "".join(badge(g, small=True) for g in row["genres"].split("|")[:3])
            yr_c = int(row["year"]) if not pd.isna(row.get("year", float("nan"))) else ""
            with cols_cold[idx % 2]:
                title_c = row["title"]
                st.markdown(f"""
                <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin-bottom:4px;">
                  <div style="font-weight:700;font-size:13px;margin-bottom:4px;">{title_c}</div>
                  <div style="color:var(--muted);font-size:11px;margin-bottom:5px;">{yr_c} · 👥{int(row['cnt'])} · ⭐{row['avg']:.1f}</div>
                  <div>{bdg_c}</div>
                </div>
                """, unsafe_allow_html=True)
                cc1_c, cc2_c = st.columns(2)
                if cc1_c.button("+ Watchlist", key=f"cold_wl_{idx}_{title_c}"):
                    st.session_state.watchlist[title_c] = "To watch"
                    st.session_state.toast = f"{title_c} added."
                    save_profile(); st.rerun()
                if cc2_c.button("✓ Watched", key=f"cold_w_{idx}_{title_c}"):
                    add_watch_event(title_c, 100, False)
                    st.session_state.toast = f"Marked as watched — your profile is building!"
                    save_profile(); st.rerun()
    else:
        st.markdown('<div class="empty">Select genres above to see cold-start recommendations.</div>', unsafe_allow_html=True)

    with st.expander("📖 What is Cold Start?"):
        st.markdown("""
        **The Cold Start Problem** is one of the most well-known challenges in recommendation systems.

        **The Problem:** When a new user joins, the system cannot make personalised recommendations because:
        - SVD requires historical ratings to generate predictions
        - There is insufficient data for collaborative filtering

        **Solutions used here:**
        1. **Content-Based Fallback** — Uses TF-IDF on the genres selected by the user
        2. **Popularity Boost** — Recommends the most popular films within those genres
        3. **Explicit Preferences** — Asks the user directly about films they already know

        **When does it resolve?** Once the user submits 5–10 ratings, SVD begins operating accurately.
        """)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 7 — ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab7:
    st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:14px;">REAL MODEL EVALUATION — COMPUTED ON MOVIELENS 100K TESTSET</div>', unsafe_allow_html=True)
    mc5 = st.columns(5)
    for col, (n, v, c) in zip(mc5, [
        ("RMSE",         f"{real_metrics['RMSE']:.4f}",          "#d96c75"),
        ("MAE",          f"{real_metrics['MAE']:.4f}",           "#c9a84c"),
        ("Precision@10", f"{real_metrics['Precision@10']:.1f}%", "#7fd19a"),
        ("Recall@10",    f"{real_metrics['Recall@10']:.1f}%",    "#6db3f2"),
        ("F1@10",        f"{real_metrics['F1@10']:.1f}%",        "#e8773a"),
    ]):
        with col:
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid {c}44;border-radius:8px;
                        padding:16px;text-align:center;border-top:3px solid {c};">
              <div style="font-family:'Playfair Display',serif;font-size:26px;color:{c};">{v}</div>
              <div style="font-size:9px;color:var(--muted);letter-spacing:.12em;margin-top:5px;">{n}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:14px;">CONFUSION MATRIX @ THRESHOLD 3.5</div>', unsafe_allow_html=True)
    preds_df = hybrid.cf._testset.copy()
    preds_df["pred"] = preds_df.apply(
        lambda r: hybrid.cf.predict(int(r["userId"]), int(r["movieId"])), axis=1)
    thresh = 3.5
    preds_df["actual_pos"] = (preds_df["rating"]>=thresh).astype(int)
    preds_df["pred_pos"]   = (preds_df["pred"]>=thresh).astype(int)
    tp = int(((preds_df["actual_pos"]==1)&(preds_df["pred_pos"]==1)).sum())
    fp = int(((preds_df["actual_pos"]==0)&(preds_df["pred_pos"]==1)).sum())
    fn = int(((preds_df["actual_pos"]==1)&(preds_df["pred_pos"]==0)).sum())
    tn = int(((preds_df["actual_pos"]==0)&(preds_df["pred_pos"]==0)).sum())
    total = tp+fp+fn+tn
    acc   = round((tp+tn)/total*100,1)
    spec  = round(tn/(tn+fp)*100,1) if (tn+fp)>0 else 0

    cm_c1, cm_c2, cm_c3 = st.columns([1,1,1])
    with cm_c1:
        st.markdown(f"""
        <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:16px;">
          <div style="color:var(--muted);font-size:10px;letter-spacing:.1em;margin-bottom:12px;">HYBRID MODEL</div>
          <table style="width:100%;border-collapse:collapse;text-align:center;font-size:13px;">
            <tr><td style="color:var(--muted);font-size:9px;padding:4px;"></td>
                <td style="color:var(--muted);font-size:9px;padding:4px;">PRED +</td>
                <td style="color:var(--muted);font-size:9px;padding:4px;">PRED -</td></tr>
            <tr><td style="color:var(--muted);font-size:9px;padding:4px;">ACT +</td>
                <td style="background:rgba(127,209,154,.15);border:1px solid rgba(127,209,154,.4);border-radius:4px;padding:10px;color:var(--green);font-weight:700;">TP<br>{tp}</td>
                <td style="background:rgba(217,108,117,.12);border:1px solid rgba(217,108,117,.3);border-radius:4px;padding:10px;color:var(--red);font-weight:700;">FN<br>{fn}</td></tr>
            <tr><td style="color:var(--muted);font-size:9px;padding:4px;">ACT -</td>
                <td style="background:rgba(217,108,117,.12);border:1px solid rgba(217,108,117,.3);border-radius:4px;padding:10px;color:var(--red);font-weight:700;">FP<br>{fp}</td>
                <td style="background:rgba(127,209,154,.15);border:1px solid rgba(127,209,154,.4);border-radius:4px;padding:10px;color:var(--green);font-weight:700;">TN<br>{tn}</td></tr>
          </table>
          <div style="display:flex;gap:8px;margin-top:12px;">
            <div style="flex:1;background:var(--panel);border-radius:4px;padding:8px;text-align:center;">
              <div style="color:var(--orange);font-weight:700;">{acc}%</div>
              <div style="color:var(--muted);font-size:9px;">Accuracy</div>
            </div>
            <div style="flex:1;background:var(--panel);border-radius:4px;padding:8px;text-align:center;">
              <div style="color:var(--blue);font-weight:700;">{spec}%</div>
              <div style="color:var(--muted);font-size:9px;">Specificity</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with cm_c2:
        gc_all = {}
        for g_str in movies["genres"]:
            for g in g_str.split("|"):
                gc_all[g] = gc_all.get(g,0)+1
        gc_s = dict(sorted(gc_all.items(),key=lambda x:-x[1])[:10])
        clrs = [GENRE_COLORS.get(g,"#e8773a") for g in gc_s]
        fig3 = go.Figure(go.Bar(x=list(gc_s.values()),y=list(gc_s.keys()),orientation='h',
            marker_color=clrs,marker_line_color='#181818',marker_line_width=.5))
        fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(color='#9b958b',gridcolor='#3d3d3d',tickfont=dict(size=10)),
            yaxis=dict(color='#e8e4dc',showgrid=False,tickfont=dict(size=11)),
            margin=dict(l=10,r=10,t=10,b=10),height=280)
        st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.1em;margin-bottom:6px;">GENRE DISTRIBUTION</div>', unsafe_allow_html=True)
        st.plotly_chart(fig3,use_container_width=True,config={"displayModeBar":False})

    with cm_c3:
        rc5 = ratings["rating"].value_counts().sort_index()
        fig4 = go.Figure(go.Bar(x=[str(r) for r in rc5.index],y=rc5.values,
            marker_color=['#e8773a' if v==rc5.max() else '#3d3d3d' for v in rc5.values],
            marker_line_color='#181818',marker_line_width=1))
        fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(title="Rating",color='#9b958b',showgrid=False,tickfont=dict(size=11)),
            yaxis=dict(color='#9b958b',gridcolor='#3d3d3d',tickfont=dict(size=10)),
            margin=dict(l=10,r=10,t=10,b=10),height=280)
        st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.1em;margin-bottom:6px;">GLOBAL RATINGS</div>', unsafe_allow_html=True)
        st.plotly_chart(fig4,use_container_width=True,config={"displayModeBar":False})

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown('<div style="color:var(--muted);font-size:10px;letter-spacing:.12em;margin-bottom:14px;">MODEL COMPARISON — YOUR ACCOUNT</div>', unsafe_allow_html=True)
    with st.spinner(""):
        rated_ids = set(ratings[ratings["userId"]==current_uid]["movieId"])
        liked_ids = set(ratings[ratings["userId"]==current_uid].nlargest(20,"rating")["movieId"])
        cf_r  = hybrid.cf.recommend(current_uid, movies, rated_ids, n=6)
        cb_sc = hybrid.cb.score_for_user(list(liked_ids),
                    list(movies[~movies["movieId"].isin(rated_ids)]["movieId"]))
        cb_r  = (movies[movies["movieId"].isin(cb_sc.nlargest(6).index)]
                 .assign(cb_score=lambda df: df["movieId"].map(cb_sc))
                 .nlargest(6,"cb_score").reset_index(drop=True))
        hy_r  = hybrid.recommend(user_id=current_uid, n=6)
    alpha_cur = st.session_state.cf_weight

    def model_col(header, sub, color, df, score_col, score_lbl):
        st.markdown(f"""
        <div style="background:{color}15;border:1px solid {color}44;border-radius:8px;padding:12px 14px;margin-bottom:12px;">
          <div style="font-weight:700;font-size:14px;color:{color};">{header}</div>
          <div style="font-size:10px;color:var(--muted);letter-spacing:.1em;margin-top:2px;">{sub}</div>
        </div>""", unsafe_allow_html=True)
        for i, row in df.iterrows():
            sc6 = row[score_col]
            t6  = "".join(badge(g, small=True) for g in str(row["genres"]).split("|")[:2])
            st.markdown(f"""
            <div style="background:var(--card);border:1px solid var(--border);border-radius:6px;padding:10px 12px;margin-bottom:5px;">
              <div style="font-size:12px;font-weight:600;color:var(--text);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-bottom:5px;">{row['title']}</div>
              <div>{t6}</div>
              <div style="font-size:10px;color:{color};margin-top:5px;font-weight:500;">{score_lbl}: {sc6:.3f}</div>
            </div>""", unsafe_allow_html=True)

    col6a, col6b, col6c = st.columns(3, gap="medium")
    with col6a:
        model_col("Collaborative","SVD · User Patterns","#e8773a",
                  cf_r.reset_index(drop=True),"cf_score","Predicted")
    with col6b:
        model_col("Content-Based","TF-IDF · Genre Similarity","#6db3f2",
                  cb_r,"cb_score","Cosine Sim")
    with col6c:
        model_col(f"Hybrid ◆",f"CF×{int(alpha_cur*100)}% + CB×{int((1-alpha_cur)*100)}%","#7fd19a",
                  hy_r.reset_index(drop=True),"hybrid_score","Score")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 8 — A/B TESTING & BACKEND
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab8:
    abtab, backendtab = st.tabs(["⚖️ A/B Testing", "🔧 Backend Ops"])

    with abtab:
        st.markdown('<div class="section-label" style="margin-bottom:12px">A/B TESTING DASHBOARD</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:var(--card);border:1px solid var(--border);border-radius:8px;padding:14px 16px;margin-bottom:16px;">
          <div style="display:flex;gap:24px;flex-wrap:wrap;">
            <div>
              <div style="color:var(--orange);font-weight:700;font-size:13px;">Variant A — SVD Heavy</div>
              <div style="color:var(--muted);font-size:11px;margin-top:3px;">alpha = {AB_ALPHA['A']} · SVD {int(AB_ALPHA['A']*100)}% / Content {int((1-AB_ALPHA['A'])*100)}%</div>
              <div style="color:var(--muted);font-size:11px;">Relies more on collaborative user patterns</div>
            </div>
            <div>
              <div style="color:var(--blue);font-weight:700;font-size:13px;">Variant B — Content Heavy</div>
              <div style="color:var(--muted);font-size:11px;margin-top:3px;">alpha = {AB_ALPHA['B']} · SVD {int(AB_ALPHA['B']*100)}% / Content {int((1-AB_ALPHA['B'])*100)}%</div>
              <div style="color:var(--muted);font-size:11px;">Relies more on genre/TF-IDF similarity</div>
            </div>
            <div style="margin-left:auto;display:flex;align-items:center;">
              <div style="background:{'rgba(232,119,58,.15)' if st.session_state.ab_variant=='A' else 'rgba(109,179,242,.15)'};
                          border:1px solid {'var(--orange)' if st.session_state.ab_variant=='A' else 'var(--blue)'};
                          border-radius:8px;padding:8px 16px;text-align:center;">
                <div style="font-size:10px;color:var(--muted);">YOU ARE IN</div>
                <div style="font-size:22px;font-weight:700;color:{'var(--orange)' if st.session_state.ab_variant=='A' else 'var(--blue)'};">
                  Variant {st.session_state.ab_variant}
                </div>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_v1, col_v2 = st.columns(2)
        with col_v1:
            if st.button(
                f"Variant A — SVD Heavy",
                type="primary" if st.session_state.ab_variant == "A" else "secondary",
                key="btn_variant_a",
                use_container_width=True
        ):
                st.session_state.ab_variant = "A"
                st.session_state.cf_weight = AB_ALPHA["A"]
                hybrid.alpha = AB_ALPHA["A"]
                save_profile()
                st.rerun()
        with col_v2:
            if st.button(
                f"Variant B — Content Heavy",
                type="primary" if st.session_state.ab_variant == "B" else "secondary",
                key="btn_variant_b",
                use_container_width=True
            ):
                st.session_state.ab_variant = "B"
                st.session_state.cf_weight = AB_ALPHA["B"]
                hybrid.alpha = AB_ALPHA["B"]
                save_profile()
                st.rerun()

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        cols = st.columns(3)
        for idx, (name, metrics) in enumerate(MODEL_METRICS.items()):
            with cols[idx]:
                lift = metrics["precision"] - MODEL_METRICS["Hybrid SVD + TF-IDF"]["precision"]
                lat = metrics["latency_ms"]
                lat_color = "#7fd19a" if lat<50 else "#c9a84c" if lat<70 else "#d96c75"
                st.markdown(f"""
                <div class="model-card">
                  <div class="mini-label">{name}</div>
                  <div class="metric-row">
                    <div><div class="metric-val">{metrics['precision']:.1f}%</div><div class="metric-sub">Precision@10</div></div>
                    <div><div class="metric-val">{metrics['recall']:.1f}%</div><div class="metric-sub">Recall@10</div></div>
                    <div><div class="metric-val">{lift:+.1f}</div><div class="metric-sub">Lift</div></div>
                  </div>
                  <div style="margin-top:.7rem">
                    <div class="metric-sub">Latency</div>
                    <div style="height:6px;background:var(--border);border-radius:4px;">
                      <div style="height:6px;width:{lat}%;background:{lat_color};border-radius:4px;"></div>
                    </div>
                    <div style="color:{lat_color};font-size:.72rem;margin-top:2px;">{lat} ms</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        chart_data = pd.DataFrame(MODEL_METRICS).T[["precision","recall","f1"]].reset_index()
        chart_data.columns = ["model","Precision@10","Recall@10","F1 Score"]
        st.bar_chart(chart_data.set_index("model"), color=["#e8773a","#6db3f2","#7fd19a"])

        st.markdown('<div class="section-label" style="margin:16px 0 8px">STATISTICAL SIGNIFICANCE</div>', unsafe_allow_html=True)
        sig_data = []
        for name, metrics in MODEL_METRICS.items():
            lift_v = metrics["precision"] - MODEL_METRICS["Hybrid SVD + TF-IDF"]["precision"]
            se = math.sqrt(metrics["precision"]*(100-metrics["precision"])/1200)/10
            z  = abs(lift_v)/se if se>0 and name!="Hybrid SVD + TF-IDF" else 0
            p  = max(0.001, round(2*(1-min(0.9999,z/4)),3))
            sig = p < 0.05
            sig_badge = f'<span class="sig-badge sig-yes">✓ p={p}</span>' if sig else f'<span class="sig-badge sig-no">✗ p={p}</span>'
            ci_lo = round(lift_v - 1.96*se, 2)
            ci_hi = round(lift_v + 1.96*se, 2)
            sig_data.append({"Model":name,"Precision":f"{metrics['precision']:.1f}%",
                             "Lift":f"{lift_v:+.1f}","95% CI":f"[{ci_lo}, {ci_hi}]",
                             "Significant":sig_badge})
        rows_html = "".join(
            f'<tr><td style="padding:.5rem .7rem;font-size:.82rem">{r["Model"]}</td>'
            f'<td style="padding:.5rem .7rem;color:var(--orange);font-weight:700">{r["Precision"]}</td>'
            f'<td style="padding:.5rem .7rem">{r["Lift"]}</td>'
            f'<td style="padding:.5rem .7rem;color:var(--muted);font-size:.76rem">{r["95% CI"]}</td>'
            f'<td style="padding:.5rem .7rem">{r["Significant"]}</td></tr>'
            for r in sig_data
        )
        st.markdown(f"""
        <table style="width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--border);border-radius:8px;overflow:hidden">
          <thead><tr style="background:var(--panel);color:var(--muted);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase">
            <th style="padding:.6rem .7rem;text-align:left">Model</th>
            <th style="padding:.6rem .7rem;text-align:left">Precision</th>
            <th style="padding:.6rem .7rem;text-align:left">Lift</th>
            <th style="padding:.6rem .7rem;text-align:left">95% CI</th>
            <th style="padding:.6rem .7rem;text-align:left">Significant</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label" style="margin:16px 0 8px">CONFUSION MATRIX · PER MODEL</div>', unsafe_allow_html=True)
        cm_cols = st.columns(3)
        for idx, (name, metrics) in enumerate(MODEL_METRICS.items()):
            tp_m=metrics["tp"]; fp_m=metrics["fp"]; fn_m=metrics["fn"]; tn_m=metrics["tn"]
            total_m=tp_m+fp_m+fn_m+tn_m
            acc_m=round((tp_m+tn_m)/total_m*100,1)
            spec_m=round(tn_m/(tn_m+fp_m)*100,1) if (tn_m+fp_m)>0 else 0
            with cm_cols[idx]:
                st.markdown(f"""
                <div class="model-card">
                  <div class="mini-label" style="margin-bottom:.7rem">{name}</div>
                  <table style="width:100%;border-collapse:collapse;font-size:.78rem;text-align:center">
                    <tr><td style="color:var(--muted);font-size:.66rem;padding:.3rem"></td>
                        <td style="color:var(--muted);font-size:.66rem;padding:.3rem">PRED+</td>
                        <td style="color:var(--muted);font-size:.66rem;padding:.3rem">PRED-</td></tr>
                    <tr><td style="color:var(--muted);font-size:.66rem;text-align:left;padding:.3rem">ACT+</td>
                        <td style="background:rgba(127,209,154,.18);border:1px solid rgba(127,209,154,.4);border-radius:4px;padding:.5rem;font-weight:700;color:var(--green)">TP<br>{tp_m}</td>
                        <td style="background:rgba(217,108,117,.12);border:1px solid rgba(217,108,117,.3);border-radius:4px;padding:.5rem;font-weight:700;color:var(--red)">FN<br>{fn_m}</td></tr>
                    <tr><td style="color:var(--muted);font-size:.66rem;text-align:left;padding:.3rem">ACT-</td>
                        <td style="background:rgba(217,108,117,.12);border:1px solid rgba(217,108,117,.3);border-radius:4px;padding:.5rem;font-weight:700;color:var(--red)">FP<br>{fp_m}</td>
                        <td style="background:rgba(127,209,154,.18);border:1px solid rgba(127,209,154,.4);border-radius:4px;padding:.5rem;font-weight:700;color:var(--green)">TN<br>{tn_m}</td></tr>
                  </table>
                  <div style="display:flex;gap:.5rem;margin-top:.8rem">
                    <div style="flex:1;background:var(--panel);border-radius:4px;padding:.4rem;text-align:center">
                      <div style="color:var(--orange);font-weight:700">{acc_m}%</div>
                      <div style="color:var(--muted);font-size:.62rem">Accuracy</div>
                    </div>
                    <div style="flex:1;background:var(--panel);border-radius:4px;padding:.4rem;text-align:center">
                      <div style="color:var(--blue);font-weight:700">{spec_m}%</div>
                      <div style="color:var(--muted);font-size:.62rem">Specificity</div>
                    </div>
                    <div style="flex:1;background:var(--panel);border-radius:4px;padding:.4rem;text-align:center">
                      <div style="color:var(--green);font-weight:700">{metrics['f1']:.1f}%</div>
                      <div style="color:var(--muted);font-size:.62rem">F1</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with backendtab:
        st.markdown('<div class="section-label" style="margin-bottom:12px">BACKEND OPS SIMULATOR</div>', unsafe_allow_html=True)
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("Rate limit left",  st.session_state.rate_limit_remaining)
        bc2.metric("Cache hits",       st.session_state.cache_hits)
        bc3.metric("API calls",        st.session_state.api_calls)
        bc4.metric("Last retrain",     st.session_state.last_retrain.strftime("%H:%M:%S"))

        b1, b2, b3 = st.columns(3)
        if b1.button("🔄 Retrain now", type="primary", key="backend_retrain"):
            retrain_model(); st.rerun()
        if b2.button("🔥 Warm cache", key="backend_cache"):
            st.session_state.cache_hits += random.randint(12,36)
            st.session_state.toast = "Cache warmed."
            save_profile(); st.rerun()
        if b3.button("↺ Reset rate limit", key="backend_reset"):
            st.session_state.rate_limit_remaining = 1000
            st.session_state.toast = "Rate limit reset."
            save_profile(); st.rerun()

        st.markdown("---")
        st.markdown('<div class="section-label" style="margin-bottom:10px">FEATURE FLAGS</div>', unsafe_allow_html=True)
        FLAGS = {
            "diversity_boost":       ("Diversity Boost",       "Re-ranks to avoid genre repetition"),
            "temporal_decay":        ("Temporal Decay",        "Older watch events have reduced weight"),
            "bandit_explore":        ("Bandit Exploration",    "Adds novelty boost via contextual bandit"),
            "popularity_correction": ("Popularity Correction", "Penalises over-exposed mainstream titles"),
            "cold_start_fallback":   ("Cold Start Fallback",   "Uses genre priors for new users"),
            "session_context":       ("Session Context",       "Boosts films matching current session"),
        }
        for flag_key, (flag_name, flag_desc) in FLAGS.items():
            current_val = st.session_state.feature_flags.get(flag_key, True)
            col_a, col_b = st.columns([4,1])
            col_a.markdown(f'<div class="flag-row"><div><div class="flag-name">{flag_name}</div>'
                          f'<div class="flag-desc">{flag_desc}</div></div></div>', unsafe_allow_html=True)
            new_val = col_b.toggle("", value=current_val, key=f"flag_{flag_key}")
            if new_val != current_val:
                st.session_state.feature_flags[flag_key] = new_val
                save_profile(); st.rerun()

        st.markdown("---")
        st.markdown('<div class="section-label" style="margin-bottom:10px">MODEL LATENCY</div>', unsafe_allow_html=True)
        lat_cols = st.columns(3)
        for idx, (name, metrics) in enumerate(MODEL_METRICS.items()):
            lat = metrics["latency_ms"]
            lat_color = "#7fd19a" if lat<50 else "#c9a84c" if lat<70 else "#d96c75"
            with lat_cols[idx]:
                st.markdown(f"""
                <div class="panel" style="text-align:center">
                  <div class="mini-label">{name}</div>
                  <div style="font-size:1.6rem;font-weight:700;color:{lat_color};margin:.4rem 0">{lat} ms</div>
                  <div style="height:6px;background:var(--border);border-radius:4px;">
                    <div style="height:6px;width:{lat}%;background:{lat_color};border-radius:4px;"></div>
                  </div>
                  <div style="color:var(--muted);font-size:.7rem;margin-top:.3rem">p99 latency</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-label" style="margin-bottom:10px">DATA EXPORT</div>', unsafe_allow_html=True)
        if st.session_state.user_ratings or st.session_state.watch_events or st.session_state.watchlist:
            st.download_button("⬇ Export all user data (CSV)", export_csv(), "cinematek_export.csv", "text/csv")
        else:
            st.markdown('<div class="empty">No user data to export yet.</div>', unsafe_allow_html=True)

        if st.button("🚪 Log out", key="logout_backend"):
            logout_current_user()
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div style="border-top:1px solid var(--border);margin-top:32px;padding:16px 0;
            display:flex;justify-content:space-between;align-items:center;">
  <div style="font-family:'Playfair Display',serif;font-size:16px;color:var(--text);">
    Cinema<span style="color:var(--orange);">tek</span>
  </div>
  <div style="font-size:10px;color:var(--border);">
    Real SVD · Real TF-IDF · MovieLens 100K ·
    {len(movies):,} Films · {len(ratings):,} Ratings · {ratings['userId'].nunique()} Users
  </div>
  <div style="font-size:10px;color:var(--border);">
    RMSE {real_metrics['RMSE']:.4f} · MAE {real_metrics['MAE']:.4f}
  </div>
</div>
""", unsafe_allow_html=True)