# Recommendation Systems

Two notebook-based recommender-system projects that contrast the two classic approaches to personalization: **content-based filtering** for songs and **item-based collaborative filtering** for movies. Together they demonstrate text vectorization, similarity search, sparse matrices, nearest-neighbor retrieval, exploratory data analysis, and fuzzy title matching.

## What this repository demonstrates

- Building recommenders from raw tabular data without a production framework.
- Representing items as TF-IDF vectors and ranking them by similarity.
- Constructing a sparse movie–user rating matrix and retrieving nearest items with cosine-distance k-nearest neighbors.
- Filtering sparse interaction data by movie popularity and user activity before model fitting.
- Improving usability with fuzzy matching when a user-entered title does not exactly match the catalog.
- Comparing a content signal (song genres) with a behavioral signal (movie ratings).

## Project 1 — Song recommendation with content-based filtering

**Folder:** `Project 1 - Song Recommendation System using content based filtering/`

The notebook loads `music.csv`, explores missing values and genre coverage, converts song genres into TF-IDF features, and computes pairwise similarity with a linear kernel. A fuzzy-matching helper finds the closest catalog title before the recommender returns similar songs.

Main techniques:

- pandas and NumPy for data handling
- Matplotlib for exploration
- scikit-learn `TfidfVectorizer`
- linear-kernel similarity over TF-IDF vectors
- FuzzyWuzzy title matching

Files:

- `Project Content Based Filtering.ipynb` — exploratory/working notebook
- `Project_Content_Based_Filtering_sol.ipynb` — solution notebook
- `music.csv` — song catalog used by the notebooks

## Project 2 — Movie recommendation with item-based collaborative filtering

**Folder:** `Project 2 - Movie Recommendation System using collaborative filtering/`

The notebook loads movie metadata and user ratings, analyzes rating distributions, removes less popular movies and less active users using count thresholds, pivots the remaining interactions into a movie–user matrix, converts it to a sparse CSR matrix, and fits a brute-force cosine-distance `NearestNeighbors` model to retrieve similar movies.

Main techniques:

- pandas and NumPy for data preparation
- Matplotlib for rating and popularity analysis
- SciPy sparse CSR matrices
- scikit-learn `NearestNeighbors` with cosine distance
- FuzzyWuzzy title matching

Files:

- `Item Based Movie Recommender System.ipynb` — exploratory/working notebook
- `Item Based Movie Recommender System Sol.ipynb` — solution notebook
- `movie.csv` — movie catalog
- `rating.csv` — user–movie ratings

## Repository structure

```text
.
├── Project 1 - Song Recommendation System using content based filtering/
│   ├── Project Content Based Filtering.ipynb
│   ├── Project_Content_Based_Filtering_sol.ipynb
│   └── music.csv
├── Project 2 - Movie Recommendation System using collaborative filtering/
│   ├── Item Based Movie Recommender System.ipynb
│   ├── Item Based Movie Recommender System Sol.ipynb
│   ├── movie.csv
│   └── rating.csv
└── README.md
```

## How to run

Install the notebook dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn scipy fuzzywuzzy jupyter
```

Then start Jupyter from the repository root:

```bash
jupyter notebook
```

Open either project folder and run its notebook from top to bottom. The notebooks read their CSV files with relative paths, so keep each notebook in the same folder as its data files or adjust the paths before running.

## Status and limitations

- This is an educational, notebook-based repository, not a deployed recommendation service.
- No offline evaluation protocol or quality metrics such as precision@k, recall@k, NDCG, or coverage are reported.
- The song recommender depends only on genre text, so it cannot capture audio features, lyrics, listening history, or user taste beyond the selected seed songs.
- The movie recommender is exposed to cold-start and popularity-bias limitations; thresholding improves matrix density but excludes long-tail movies and less active users.
- Dependencies are not pinned in a `requirements.txt`, and older notebook APIs may need small updates with current pandas/scikit-learn versions.
- Dataset provenance and licensing are not documented in the repository and should be confirmed before redistribution or commercial use.

## Author

**Ricardo Luiz Moreira Paschoeto** — Machine Learning Engineer focused on Data Analytics for Systems Operations (DASO), predictive analytics, statistical modeling, optimization, digital twins, and model predictive control.

LinkedIn: https://www.linkedin.com/in/ricardo-paschoeto-719a9824/
