# GameFlow - Game Recommender System 🎮

GameFlow is a web-based video game recommendation engine built with Python and Streamlit. It uses a combination of Machine Learning algorithms to suggest games based on your gaming history, favorite genres, friend activity, and even your taste in movies, all presented in a sleek, Netflix-inspired dark-mode user interface.

## Features

- **Personalized Recommendations:** Uses a **Hybrid Recommender System** combining Content-Based Filtering, Collaborative Filtering, and Rule-Based filtering.
- **Netflix-Style UI:** Custom CSS creates a beautiful, horizontal-scrolling interface with large hero banners and movie-poster style game cards.
- **Dynamic Images:** Seamlessly loads game covers from a local `static/` folder to create an immersive experience.
- **Customizable Profiles:** Update your "Gaming Preferences" (Recently Played, Genre, Interests, Last Movie Watched) to instantly receive tailored game suggestions.

## Recommender Algorithms Used

1. **Content-Based Filtering:** Uses TF-IDF and Cosine Similarity to find games with similar themes and genres.
2. **Collaborative Filtering:** Uses K-Nearest Neighbors (KNN) to group you with users who have similar tastes, mapping successful ratings to new recommendations.
3. **Knowledge/Rule-Based Filtering:** Matches you directly with games based on your query interests or similar movie themes (e.g. *John Wick* -> *Call of Duty*).

*(For an in-depth breakdown of the project and algorithms, please check the [REPORT.md](REPORT.md) file.)*

## Installation & Setup

### PREREQUISITES
Ensure you have Python installed on your system.

1. **Clone the repository or download the files:**
Ensure both `game_recommender_app.py` and `games_dataset.csv` are in the same folder. Also, ensure there is a `static` folder containing `.jpg` game cover images matching the dataset titles.

2. **Install the required dependencies:**
Run the following command in your terminal to install the necessary libraries:
```bash
pip install streamlit pandas numpy scikit-learn scipy
```

3. **Run the Application:**
Launch the Streamlit app by running this command in your terminal:
```bash
streamlit run game_recommender_app.py
```

4. **View the App:**
The terminal should output a Local URL (usually `http://localhost:8501`). Open it in your web browser.

## Project Structure

```
├── game_recommender_app.py   # The main Streamlit Python application script
├── games_dataset.csv         # The 50-game dataset used for recommendations
├── REPORT.md                 # Detailed explanation of project and ML models
├── static/                   # Folder containing .jpg cover art for the game cards
└── README.md                 # Project instructions and overview
```
