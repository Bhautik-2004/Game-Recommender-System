# GameFlow: Game Recommender System - Project Report

## 1. Project Overview
**GameFlow** is a comprehensive, Netflix-style web application designed to recommend video games to users. It analyzes a user’s gaming history, preferences, friends' activities, and even their taste in movies to provide highly personalized game recommendations. 

The project demonstrates advanced Machine Learning concepts by utilizing multiple types of recommendation algorithms independently and combining them into a powerful **Hybrid Recommender System**.

## 2. Tech Stack
*   **Frontend / UI:** Streamlit (with custom injected CSS for a Netflix-like dark theme)
*   **Data Manipulation:** Pandas, NumPy
*   **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`, `NearestNeighbors`)
*   **Matrix Operations:** SciPy (`csr_matrix`)

## 3. Dataset
*   **Games Dataset:** A dataset (loaded from `games_dataset.csv`) containing game features such as `title`, `genres`, `themes`, `multiplayer` capability, `difficulty`, and `avg_rating`.
*   **User Ratings:** A synthetically generated dataset of 100 users, where each user has rated between 5 and 15 random games on a scale of 1 to 5. 

## 4. Recommender Systems & Algorithms Used

The application implements four distinct recommendation paradigms. Here is how you can explain each:

### A. Content-Based Filtering
*   **Goal:** Recommend games similar to what the user has played in the past based on the *characteristics* of the games themselves.
*   **Features Used:** `genres` and `themes`.
*   **How it Works:** 
    1.  **Text Vectorization:** The system combines the text from "genres" and "themes". It uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert these words into mathematical vectors. TF-IDF ensures that rare, unique words (like "cyberpunk") carry more weight than common words (like "action").
    2.  **Similarity Measurement:** It uses **Cosine Similarity** to calculate the distance/angle between these mathematical vectors. If two games have a high cosine similarity score (closer to 1), they share many attributes and themes.
*   **Where it's used:** *“Because you played [Game Name]”* row.

### B. Collaborative Filtering (User-Based)
*   **Goal:** Recommend games based on the behavior of *similar users*. If User A and User B rate games similarly, games that User A likes will be recommended to User B.
*   **Features Used:** User-Item Ratings Matrix.
*   **How it Works:**
    1.  **Sparse Matrix:** Creates a pivot table of users vs. game ratings. Missing ratings are filled with 0s, and it's compressed into a `csr_matrix` for memory efficiency.
    2.  **Algorithm:** Uses **k-Nearest Neighbors (KNN)** with a **Brute-force algorithm** and **Cosine Metric**. It finds the "nearest neighbors" (users with the most similar rating patterns) to the current user.
    3.  **Scoring:** It looks at games the neighbors rated 4 or 5 stars that the current user hasn't played yet, and suggests them.

### C. Knowledge / Rule-Based Filtering
*   **Goal:** Provide recommendations based on explicit, strict rules or direct user inputs.
*   **Techniques Used:**
    *   **Genre Filtering:** Simple string matching (e.g., pulling all "RPG" games and sorting by highest average rating).
    *   **Interest Matching:** Counts the frequency of user-typed interest keywords (e.g., "magic") against a game's themes to calculate a `relevance_score`.
    *   **Movie-to-Game Mapping:** Uses a predefined dictionary mapping popular movies (e.g., *John Wick*) to specific game IDs (*Call of Duty*, *Battlefield*) based on thematic crossover.

### D. Hybrid Recommender System
*   **Goal:** Combine all the above models to counteract their individual weaknesses (such as the "Cold Start" problem in collaborative filtering) and output a definitive "Top Picks" list.
*   **How it Works:** 
    It creates an aggregate scoring system. It gathers recommendations from all active profiles (Last Played, Genre, Interests, Friends, Movies, Collaborative User ID) and assigns them **weighted points**:
    *   *Similar to Last Played:* Multiplier of 0.25
    *   *Collaborative (Similar Users):* Multiplier of 0.20
    *   *Genre Match:* Multiplier of 0.20
    *   *Interest Relevance:* Multiplier of 0.15
    *   *Movie Similarity:* Multiplier of 0.15
    *   *Friends Playing:* Flat bonus of 0.25
    It then sums up the points for every game and returns the top 5 games with the highest aggregated `hybrid_score`.
*   **Where it's used:** *“Top Picks for You”* row.

## 5. UI and Implementation Details
*   **Netflix-Inspired Design:** The frontend completely hides the standard Streamlit sidebar and header, replacing them with a custom hero banner, horizontal scrolling pseudo-rows, and rich gradients.
*   **Dynamic Image Loading:** The app maps game titles to `.jpg` files in the `static/` folder. It reads these images in binary, encodes them using `Base64`, and injects them directly into the CSS `background` properties. If a specific game image is missing, it dynamically falls back to a random image from the folder to maintain the visual layout.