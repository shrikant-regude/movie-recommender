# 🎬 CineMatch — Movie Recommendation System

A content-based movie recommendation web app built with Python and Streamlit.

## 🔗 Live Demo
👉 [Try it here](your-streamlit-app-url-here)

---

## 📌 About

CineMatch recommends movies similar to one you like, using **TF-IDF vectorization** and **Cosine Similarity** on movie metadata (overview, genres, cast, keywords).

Enter any movie title → get 10 similar movies with ratings, genres, and overviews.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| ML | Scikit-learn (TF-IDF, Cosine Similarity) |
| NLP | NLTK (stopword removal, lemmatization) |
| Frontend | Streamlit |
| Dataset | [TMDB Movies Metadata](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) |

---

## ⚙️ How It Works

1. Movie metadata (overview + genres + keywords) is combined into a single `tags` column
2. Text is cleaned using NLTK — lowercased, punctuation removed, stopwords filtered, lemmatized
3. TF-IDF vectorization converts text into numerical feature vectors
4. Cosine similarity measures how close any two movies are
5. Top 10 most similar movies are returned for the input title

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/movie-recommender.git
cd movie-recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add pkl files (see note below)
# Place df.pkl, indices.pkl, tfidf_matrix.pkl, tfidf.pkl in root folder

# 4. Run the app
streamlit run app.py
```

> ⚠️ **Note:** The `.pkl` files are not included in this repo due to size.  
> Run `Movies.ipynb` first to generate them, or download the dataset from Kaggle.

---

## 📁 Project Structure

```
movie-recommender/
├── app.py               # Streamlit app
├── Movies.ipynb         # Data processing & model building notebook
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

---

## 👨‍💻 Author

**Shrikant Regude**  
B.Tech ECE | Aspiring Data Scientist  
[GitHub](https://github.com/sriee45) · [LinkedIn](https://linkedin.com/in/shrikant-regude)
