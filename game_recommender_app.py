import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import streamlit as st
import random

# --- LOGIC CLASS ---
class GameRecommenderSystem:
    def __init__(self):
        self.games_df = self._create_game_database()
        self.user_ratings = self._create_user_ratings()
        self.movie_game_mapping = self._create_movie_game_mapping()
        self.content_similarity = None
        self.collaborative_model = None
        self._build_content_based_model()
        self._build_collaborative_model()
    
    def _create_game_database(self):
        csv_path = 'games_dataset.csv'
        import os
        if not os.path.exists(csv_path):
            st.error(f"Dataset not found at {csv_path}. Please provide the CSV file.")
            st.stop()
        return pd.read_csv(csv_path)
    
    def _create_user_ratings(self):
        np.random.seed(42)
        n_users = 100
        n_games = len(self.games_df)
        ratings_data = []
        for user_id in range(1, n_users + 1):
            n_ratings = np.random.randint(5, 16)
            rated_games = np.random.choice(range(1, n_games + 1), n_ratings, replace=False)
            for game_id in rated_games:
                rating = np.random.randint(1, 6)
                ratings_data.append({'user_id': user_id, 'game_id': game_id, 'rating': rating})
        return pd.DataFrame(ratings_data)
    
    def _create_movie_game_mapping(self):
        return {
            'Lord of the Rings': [1, 2, 3],
            'John Wick': [5, 6, 14],
            'Inception': [25, 30],
            'Mad Max': [14, 15],
            'The Matrix': [30, 7],
            'Avengers': [27, 17],
            'Zombieland': [26, 16],
            'Interstellar': [30, 10],
            'Quiet Place': [26, 16],
            'Fast and Furious': [29, 14],
            'Sherlock Holmes': [25, 30],
            'Pirates of Caribbean': [15, 14],
            'Toy Story': [24, 12],
            'Harry Potter': [1, 2],
            'Star Wars': [30, 5, 19],
            'Jurassic Park': [10, 14]
        }
    
    def _build_content_based_model(self):
        self.games_df['combined_features'] = (
            self.games_df['genres'] + ' ' + self.games_df['themes']
        )
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(self.games_df['combined_features'])
        self.content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    def _build_collaborative_model(self):
        user_item_matrix = self.user_ratings.pivot_table(
            index='user_id', columns='game_id', values='rating'
        ).fillna(0)
        sparse_matrix = csr_matrix(user_item_matrix.values)
        self.collaborative_model = NearestNeighbors(metric='cosine', algorithm='brute')
        self.collaborative_model.fit(sparse_matrix)
        self.user_item_matrix = user_item_matrix
    
    def recommend_similar_to_last_played(self, game_title, n_recommendations=5):
        try:
            game_idx = self.games_df[self.games_df['title'] == game_title].index[0]
            similarity_scores = list(enumerate(self.content_similarity[game_idx]))
            similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
            similar_games = similarity_scores[1:n_recommendations+1]
            recommendations = []
            for idx, score in similar_games:
                recommendations.append({
                    'title': self.games_df.iloc[idx]['title'],
                    'similarity_score': round(score, 3),
                    'genres': self.games_df.iloc[idx]['genres'],
                    'rating': self.games_df.iloc[idx]['avg_rating']
                })
            return recommendations
        except IndexError:
            return []
    
    def recommend_by_genre(self, genre, n_recommendations=5):
        genre_lower = genre.lower()
        matching_games = self.games_df[
            self.games_df['genres'].str.lower().str.contains(genre_lower)
        ].sort_values('avg_rating', ascending=False)
        recommendations = []
        for _, game in matching_games.head(n_recommendations).iterrows():
            recommendations.append({
                'title': game['title'],
                'genres': game['genres'],
                'rating': game['avg_rating'],
                'difficulty': game['difficulty']
            })
        return recommendations
    
    def recommend_by_interests(self, interests, n_recommendations=5):
        interests_lower = interests.lower()
        def calculate_relevance(themes):
            return sum(1 for interest in interests_lower.split() if interest in themes.lower())
        self.games_df['relevance'] = self.games_df['themes'].apply(calculate_relevance)
        matching_games = self.games_df[self.games_df['relevance'] > 0].sort_values(
            ['relevance', 'avg_rating'], ascending=[False, False]
        )
        recommendations = []
        for _, game in matching_games.head(n_recommendations).iterrows():
            recommendations.append({
                'title': game['title'],
                'themes': game['themes'],
                'rating': game['avg_rating'],
                'relevance_score': game['relevance']
            })
        return recommendations
    
    def recommend_friends_playing(self, friends_games):
        if isinstance(friends_games, str):
            friends_games = [g.strip() for g in friends_games.split(',')]
        recommendations = []
        for game_title in friends_games:
            game_data = self.games_df[self.games_df['title'] == game_title]
            if not game_data.empty:
                game = game_data.iloc[0]
                recommendations.append({
                    'title': game['title'],
                    'genres': game['genres'],
                    'multiplayer': bool(game['multiplayer']),
                    'rating': game['avg_rating']
                })
        return recommendations
    
    def recommend_by_movie(self, movie_title, n_recommendations=5):
        matching_movie = None
        for movie in self.movie_game_mapping.keys():
            if movie.lower() in movie_title.lower() or movie_title.lower() in movie.lower():
                matching_movie = movie
                break
        if not matching_movie:
            return []
        game_ids = self.movie_game_mapping[matching_movie]
        recommendations = []
        for game_id in game_ids[:n_recommendations]:
            game = self.games_df[self.games_df['game_id'] == game_id].iloc[0]
            recommendations.append({
                'title': game['title'],
                'genres': game['genres'],
                'themes': game['themes'],
                'rating': game['avg_rating'],
                'movie_connection': matching_movie
            })
        return recommendations
    
    def collaborative_recommendations(self, user_id, n_recommendations=5):
        if user_id not in self.user_item_matrix.index:
            return []
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        distances, indices = self.collaborative_model.kneighbors(
            self.user_item_matrix.iloc[user_idx].values.reshape(1, -1), n_neighbors=6
        )
        similar_users = indices.flatten()[1:]
        user_games = set(self.user_ratings[self.user_ratings['user_id'] == user_id]['game_id'])
        recommended_games = {}
        for similar_user_idx in similar_users:
            similar_user_id = self.user_item_matrix.index[similar_user_idx]
            similar_user_ratings = self.user_ratings[
                (self.user_ratings['user_id'] == similar_user_id) & 
                (self.user_ratings['rating'] >= 4)
            ]
            for _, row in similar_user_ratings.iterrows():
                game_id = row['game_id']
                if game_id not in user_games:
                    if game_id not in recommended_games:
                        recommended_games[game_id] = 0
                    recommended_games[game_id] += row['rating']
        sorted_games = sorted(recommended_games.items(), key=lambda x: x[1], reverse=True)
        recommendations = []
        for game_id, score in sorted_games[:n_recommendations]:
            game = self.games_df[self.games_df['game_id'] == game_id].iloc[0]
            recommendations.append({
                'title': game['title'],
                'genres': game['genres'],
                'predicted_rating': round(score / len(similar_users), 2),
                'avg_rating': game['avg_rating']
            })
        return recommendations
    
    def get_hybrid_recommendations(self, user_profile, n_recommendations=5):
        all_recommendations = {}
        if user_profile.get('last_played'):
            similar_games = self.recommend_similar_to_last_played(
                user_profile['last_played'], n_recommendations
            )
            for rec in similar_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += rec['similarity_score'] * 0.25
                all_recommendations[title]['sources'].append('Similar to Last Played')
        
        if user_profile.get('genre'):
            genre_games = self.recommend_by_genre(user_profile['genre'], n_recommendations)
            for rec in genre_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += (rec['rating'] / 5.0) * 0.2
                all_recommendations[title]['sources'].append('Genre Match')
        
        if user_profile.get('interests'):
            interest_games = self.recommend_by_interests(user_profile['interests'], n_recommendations)
            for rec in interest_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += rec['relevance_score'] * 0.15
                all_recommendations[title]['sources'].append('Interest Match')
        
        if user_profile.get('friends_playing'):
            friend_games = self.recommend_friends_playing(user_profile['friends_playing'])
            for rec in friend_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += 0.25
                all_recommendations[title]['sources'].append('Friends Playing')
        
        if user_profile.get('last_movie'):
            movie_games = self.recommend_by_movie(user_profile['last_movie'], n_recommendations)
            for rec in movie_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += 0.15
                all_recommendations[title]['sources'].append('Movie Similarity')
        
        if user_profile.get('user_id'):
            collab_games = self.collaborative_recommendations(user_profile['user_id'], n_recommendations)
            for rec in collab_games:
                title = rec['title']
                if title not in all_recommendations:
                    all_recommendations[title] = {'score': 0, 'sources': []}
                all_recommendations[title]['score'] += rec['predicted_rating'] * 0.2
                all_recommendations[title]['sources'].append('Similar Users')
        
        sorted_recommendations = sorted(
            all_recommendations.items(), key=lambda x: x[1]['score'], reverse=True
        )
        final_recommendations = []
        for title, data in sorted_recommendations[:n_recommendations]:
            game = self.games_df[self.games_df['title'] == title].iloc[0]
            final_recommendations.append({
                'title': title,
                'hybrid_score': round(data['score'], 3),
                'recommendation_sources': data['sources'],
                'genres': game['genres'],
                'themes': game['themes'],
                'avg_rating': game['avg_rating']
            })
        return final_recommendations
    
    def get_featured_game(self):
        # Return a high-rated random game for the Hero section
        # Ensure we have games_df accessible
        high_rated = self.games_df[self.games_df['avg_rating'] > 4.7]
        if high_rated.empty:
            return self.games_df.sample(1).iloc[0]
        return high_rated.sample(1).iloc[0]


# --- UI HELPERS ---

def set_custom_css():
    st.markdown("""
        <style>
            /* Global Dark Theme Import */
            @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Roboto:wght@300;400;700&display=swap');

            .stApp {
                background-color: #141414;
                color: #ffffff;
                font-family: 'Roboto', sans-serif;
            }
            
            /* Navbar Style */
            .navbar-container {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 10px 0;
                margin-bottom: 20px;
                background: transparent;
            }
            .navbar-brand {
                font-family: 'Bebas Neue', cursive;
                color: #E50914;
                font-size: 2.5rem;
                text-transform: uppercase;
                letter-spacing: 2px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
            }
            
            /* Profile Card Style */
            .profile-card-container {
                background-color: #1f1f1f;
                border: 1px solid #333;
                border-radius: 8px;
                padding: 20px;
                margin-bottom: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.5);
                animation: fadeIn 0.3s ease-in-out;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(-10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            /* Force Hide Sidebar */
            [data-testid="stSidebar"] {
                display: none;
            }
            
            /* Hero Section */
            .hero-container {
                position: relative;
                width: 100%;
                height: 400px;
                background: linear-gradient(to right, #000000 0%, #1f1f1f 40%, #141414 100%);
                border-radius: 12px;
                overflow: hidden;
                margin-bottom: 40px;
                display: flex;
                align-items: center;
                box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            }
            .hero-content {
                z-index: 2;
                padding: 40px;
                max-width: 600px;
            }
            .hero-title {
                font-size: 4rem;
                font-weight: 900;
                margin-bottom: 10px;
                font-family: 'Bebas Neue', cursive;
                line-height: 1;
            }
            .hero-meta {
                color: #46d369;
                font-weight: bold;
                font-size: 1.2rem;
                margin-bottom: 15px;
            }
            .hero-desc {
                font-size: 1.1rem;
                color: #ccc;
                margin-bottom: 25px;
                line-height: 1.4;
            }
            .hero-buttons button {
                margin-right: 15px;
            }
            
            /* Section Headers */
            .section-header {
                font-size: 1.5rem;
                font-weight: bold;
                margin-top: 40px;
                margin-bottom: 15px;
                color: #e5e5e5;
                transition: color 0.3s;
            }
            .section-header:hover {
                color: #fff;
            }
            
            /* Streamlit specific cleanups */
            header {visibility: hidden;}
            footer {visibility: hidden;}
            .block-container {
                padding-top: 1rem;
                padding-bottom: 5rem;
            }
            
            /* Custom Scrollbar */
            ::-webkit-scrollbar {
                width: 8px;
                height: 8px;
                background: #141414;
            }
            ::-webkit-scrollbar-thumb {
                background: #333;
                border-radius: 4px;
            }
            ::-webkit-scrollbar-thumb:hover {
                background: #555;
            }
            
            /* Button overrides to look like Netflix buttons */
            .stButton > button {
                border-radius: 4px;
                font-weight: bold;
                border: none;
                transition: all 0.2s;
            }
            
            /* Profile Toggle Button Style */
            button[kind="secondary"] {
                background-color: transparent !important;
                border: 1px solid white !important;
                color: white !important;
            }
            button[kind="secondary"]:hover {
                background-color: rgba(255,255,255,0.1) !important;
            }
            
        </style>
    """, unsafe_allow_html=True)

import base64
import os

def render_movie_style_card(game):
    """
    Renders a card for a game with its cover image if available.
    """
    hash_val = hash(game['title'])
    hue = abs(hash_val) % 360
    
    # Try to load the image from the static folder
    title_safe = game['title'].replace(' ', '_')
    image_path = os.path.join("static", f"{title_safe}.jpg")
    
    # Fallback to random image from static folder
    if not os.path.exists(image_path) and os.path.exists("static"):
        available_images = [f for f in os.listdir("static") if f.endswith('.jpg')]
        if available_images:
            image_path = os.path.join("static", random.choice(available_images))
    
    bg_style = f"background: linear-gradient(45deg, hsl({hue}, 60%, 20%), hsl({hue + 40}, 60%, 10%));"
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            b64_str = base64.b64encode(img_file.read()).decode()
            # Add a dark gradient at the bottom so text stays readable
            bg_style = f"background: linear-gradient(to top, rgba(0,0,0,0.9) 0%, rgba(0,0,0,0.1) 60%), url('data:image/jpeg;base64,{b64_str}'); background-size: 100% 100%; background-position: center; background-repeat: no-repeat;"

    with st.container():
        # Inject custom card CSS for this block
        st.markdown(f"""
            <div style="
                {bg_style}
                border-radius: 6px;
                padding: 10px;
                height: 280px;
                display: flex;
                flex-direction: column;
                justify-content: flex-end;
                transition: transform 0.3s;
                cursor: pointer;
                position: relative;
                box-shadow: 0 4px 6px rgba(0,0,0,0.3);
                border: 1px solid rgba(255,255,255,0.05);
            " class="game-card">
                <div style="
                    font-size: 1.2rem;
                    font-weight: bold;
                    color: white;
                    margin-bottom: 5px;
                    text-shadow: 1px 1px 3px black;
                ">{game['title']}</div>
                <div style="
                    font-size: 0.8rem;
                    color: #ccc;
                    margin-bottom: 2px;
                ">{game.get('genres', '').split(' ')[0]}</div>
                <div style="
                    font-size: 0.9rem;
                    color: #46d369;
                    font-weight: bold;
                ">{game.get('rating', '') or game.get('avg_rating', '')} Match</div>
            </div>
        """, unsafe_allow_html=True)
        # Invisible button to make it clickable
        if st.button(f"View {game['title']}", key=f"btn_{game['title']}_{random.randint(0, 10000)}", help=f"View details for {game['title']}"):
            st.toast(f"Playing {game['title']}...")

def render_game_row(title, games_list):
    if not games_list:
        return
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    
    # Display up to 5 games in a row (Grid style since scrolling is hard in pure Streamlit)
    cols = st.columns(min(len(games_list), 5))
    for i, game in enumerate(games_list[:5]):
        with cols[i]:
            render_movie_style_card(game)


# --- MAIN APP ---

def main():
    st.set_page_config(
        page_title="GameFlow",
        page_icon="🎮",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    set_custom_css()
    
    # Initialize session state logic
    if 'recommender' not in st.session_state:
        st.session_state.recommender = GameRecommenderSystem()
    if 'show_profile' not in st.session_state:
        st.session_state.show_profile = False  # Toggle for profile card
    
    # --- NAVBAR & PROFILE TOGGLE ---
    nav_col1, nav_col2, nav_col3 = st.columns([6, 4, 1])
    with nav_col1:
        st.markdown('<div class="navbar-brand">GAMEFLOW</div>', unsafe_allow_html=True)
    with nav_col3:
        # Use a button to toggle profile visibility
        if st.button("👤 Profile", key="profile_toggle", help="Edit your gaming profile"):
            st.session_state.show_profile = not st.session_state.show_profile

    # --- PROFILE CARD (Top Bar) ---
    # Initialize defaults if not set (for first run)
    if 'user_id' not in st.session_state: st.session_state.user_id = 15
    if 'last_played' not in st.session_state: st.session_state.last_played = "None"
    if 'genre' not in st.session_state: st.session_state.genre = "None"
    if 'interests' not in st.session_state: st.session_state.interests = ""
    if 'last_movie' not in st.session_state: st.session_state.last_movie = "None"

    if st.session_state.show_profile:
        with st.container():
            st.markdown('<div class="profile-card-container">', unsafe_allow_html=True)
            st.markdown("### ⚙️ Your Gaming Preferences")
            st.markdown("Update your profile to see personalized recommendations below.")
            
            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                st.session_state.user_id = st.number_input("User ID", 1, 100, st.session_state.user_id)
                games_list = st.session_state.recommender.games_df['title'].tolist()
                st.session_state.last_played = st.selectbox("Recently Played", ["None"] + games_list, index=(["None"] + games_list).index(st.session_state.last_played))
            
            with p_col2:
                st.session_state.genre = st.selectbox("Favorite Genre", ["None", "RPG", "FPS", "Strategy", "Action", "Simulation", "Horror", "Sports", "Puzzle"], index=(["None", "RPG", "FPS", "Strategy", "Action", "Simulation", "Horror", "Sports", "Puzzle"]).index(st.session_state.genre))
                st.session_state.interests = st.text_input("Interests (e.g. 'magic')", value=st.session_state.interests)
                
            with p_col3:
                st.session_state.last_movie = st.selectbox("Last Movie Watched", ["None", "Lord of the Rings", "John Wick", "Inception", "Mad Max", "The Matrix", "Avengers", "Harry Potter", "Star Wars"], index=(["None", "Lord of the Rings", "John Wick", "Inception", "Mad Max", "The Matrix", "Avengers", "Harry Potter", "Star Wars"]).index(st.session_state.last_movie))
                if st.button("Close Profile"):
                    st.session_state.show_profile = False
                    st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)
    
    # --- BUILD USER PROFILE FROM SESSION STATE ---
    user_profile = {
        'user_id': st.session_state.user_id,
        'last_played': st.session_state.last_played if st.session_state.last_played != "None" else None,
        'genre': st.session_state.genre if st.session_state.genre != "None" else None,
        'interests': st.session_state.interests if st.session_state.interests else None,
        'friends_playing': None,
        'last_movie': st.session_state.last_movie if st.session_state.last_movie != "None" else None
    }

    # --- HERO SECTION ---
    # Pick a featured game (either top rated or relevant)
    featured = st.session_state.recommender.get_featured_game()
    if user_profile['last_played']:
        # Try to feature a recommendation if we have data
        recs = st.session_state.recommender.recommend_similar_to_last_played(user_profile['last_played'], 1)
        if recs:
            feat_title = recs[0]['title']
            featured_rows = st.session_state.recommender.games_df[st.session_state.recommender.games_df['title'] == feat_title]
            if not featured_rows.empty:
                featured = featured_rows.iloc[0]

    # Hero background image
    feat_title_safe = featured['title'].replace(' ', '_')
    hero_image_path = os.path.join("static", f"{feat_title_safe}.jpg")
    
    # Fallback to random image from static folder
    if not os.path.exists(hero_image_path) and os.path.exists("static"):
        available_images = [f for f in os.listdir("static") if f.endswith('.jpg')]
        if available_images:
            hero_image_path = os.path.join("static", random.choice(available_images))

    if os.path.exists(hero_image_path):
        with open(hero_image_path, "rb") as img_file:
            b64_str_hero = base64.b64encode(img_file.read()).decode()
            hero_bg_url = f"url('data:image/jpeg;base64,{b64_str_hero}')"
    else:
        hero_bg_url = f"url('https://source.unsplash.com/800x600/?video-game,{featured['title'].replace(' ', '')}')"

    st.markdown(f"""
        <div class="hero-container">
            <div class="hero-content">
                <div style="color: #e50914; font-weight: bold; letter-spacing: 2px; margin-bottom: 10px;">
                    FEATURED GAME
                </div>
                <div class="hero-title">{featured['title']}</div>
                <div class="hero-meta">
                    {featured['avg_rating']} Rating &nbsp;|&nbsp; {featured['genres'].split(' ')[0]}
                </div>
                <div class="hero-desc">
                    Dive into the world of {featured['title']}. Experience {featured['themes'].replace(' ', ', ')}.
                    A top-tier choice for your next gaming session.
                </div>
                <div class="hero-buttons">
                    <!-- These are placeholders for visual structure -->
                </div>
            </div>
            <div style="
                position: absolute; right: 0; top: 0; bottom: 0; width: 60%;
                background: linear-gradient(to right, #141414, transparent), 
                            {hero_bg_url};
                background-size: 100% 100%;
                background-position: center;
                background-repeat: no-repeat;
                opacity: 0.6;
            "></div>
        </div>
    """, unsafe_allow_html=True)
    
    # Buttons for Hero
    col_h1, col_h2, col_space = st.columns([1, 1, 5])
    with col_h1:
        st.button("Play Now", type="primary", key="hero_play")
    with col_h2:
        st.button("More Info", type="secondary", key="hero_info")

    # --- ROWS SECTION ---
    
    # row 1: Hybrid / Top Picks
    hybrid_recs = st.session_state.recommender.get_hybrid_recommendations(user_profile, 5)
    if hybrid_recs:
        render_game_row("Top Picks for You", hybrid_recs)
    
    # row 2: Because you played X
    if user_profile['last_played']:
        sim_recs = st.session_state.recommender.recommend_similar_to_last_played(user_profile['last_played'], 5)
        render_game_row(f"Because you played {user_profile['last_played']}", sim_recs)
    
    # row 3: Genre based
    if user_profile['genre']:
        genre_recs = st.session_state.recommender.recommend_by_genre(user_profile['genre'], 5)
        render_game_row(f"{user_profile['genre']} Games", genre_recs)
    
    # row 4: Movie based
    if user_profile['last_movie']:
        movie_recs = st.session_state.recommender.recommend_by_movie(user_profile['last_movie'], 5)
        if movie_recs:
            render_game_row(f"Because you watched {user_profile['last_movie']}", movie_recs)

    # row 5: Trending / High Rated (General)
    trending = st.session_state.recommender.games_df.sort_values('avg_rating', ascending=False).head(5)
    trending_list = []
    for _, row in trending.iterrows():
        trending_list.append({
            'title': row['title'],
            'genres': row['genres'],
            'rating': row['avg_rating']
        })
    render_game_row("Trending Now", trending_list)
    
    # Footer spacing
    st.markdown("<br><br><br>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()