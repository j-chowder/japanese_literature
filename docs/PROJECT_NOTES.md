# Japanese Literature (Aozora Bunko) – Topic Modeling & Classification

Analysis of works from [Aozora Bunko](https://www.aozora.gr.jp/) (a digital library of out-of-copyright
Japanese literature): scraping/collecting book and author metadata, exploring it alongside historical
context data, discovering topics with BERTopic, then predicting a work's topic from author/era/context features.

This repo holds **code only**. Data and model artifacts are git-ignored (see [What is not included](#what-is-not-included)).

## Pipeline overview

1. **Collect** – scrape Aozora metadata, pull author info from Wikipedia/Wikidata, build a Postgres DB.
2. **EDA** – explore books, authors, and contextual data (economy, education, urbanization, vital stats, death causes).
3. **Topic modeling** – chunk texts, embed, UMAP + HDBSCAN via BERTopic, tune hyperparameters, evaluate coherence/diversity.
4. **Feature engineering** – author age, birth year, era, contextual features, per-work topic probabilities.
5. **Model building** – predict a work's topic from features (KNN, logistic regression, trees, RF, SVM, XGBoost).

## Files

### Top level notebooks

| File | Purpose |
|---|---|
| `topic_modeling.ipynb` | Main topic modeling work. Preprocessing and tokenization, chunking texts by tokens, embedding, PCA vs UMAP, stratified sampling to fit UMAP in limited memory, HDBSCAN clustering, c-TF-IDF representations, assembling BERTopic models, hyperparameter tuning (UMAP `n_neighbors` 100 vs 200, HDBSCAN `min_cluster_size` / `min_samples`), evaluation, visualizations, and assigning original works to topics. |
| `eda.ipynb` | Exploratory analysis: work length bins, works by era, gender and era breakdown of authors, author age, contextual data (suicide/death causes, economy, education, urbanization, vital stats), then K-Means, hierarchical clustering and UMAP on the combined metadata. |
| `model_building.ipynb` | Supervised classification of topic from features: null baseline, KNN, logistic regression, pre/post-pruned trees, random forest, SVM, XGBoost, misclassification deep dive, feature selection and re-running models on the reduced feature set. |
| `requirements.txt` | Pinned Python dependencies (note: saved as UTF-16, as written by `pip freeze` in PowerShell). |

### `src/`

| File | Purpose |
|---|---|
| `aozora_scrape.py` | Scrapes per-book info (e.g. first-publication year from the 初出 field) from Aozora Bunko pages using requests and BeautifulSoup. |
| `fetch_author_info.py` | Fetches author info from Wikipedia/Wikidata (`wptools`) for authors listed in `data/aozora.xlsx`. |
| `fetch_book_info.py` | Early experiment querying DeepSeek (via `DeeperSeek`) for book info. **Contains a hardcoded token; see Security note.** |
| `get_info.ipynb` | Prototyping Wikipedia/Wikidata lookups for author infoboxes and birth/death data. |
| `author.ipynb` | Cleaning and merging author data (`collect/authors2.csv` plus the Aozora person list). |
| `edu.ipynb` | Cleaning the education statistics (by age group and level) before they were merged into the contextual data. |
| `make_sql.ipynb` | Loads the Aozora person/work tables into a local Postgres DB (`jp_lit`) with SQLAlchemy. |
| `feature_engineering.ipynb` | Builds modeling features: birth year, author age at publication, null imputation checks, era categories. Produces `saved_steps/features.csv` and `classes.csv`. |
| `PrecomputedVectorizer.py` | A `CountVectorizer` subclass that returns a precomputed document-term matrix so BERTopic can reuse it instead of re-tokenizing. |
| `evaluation.py` | `Evaluation` class that computes topic quality metrics (c_v coherence, topic diversity) on tokenized documents. Written because `gensim` could not be installed. |

## What is not included

Everything below exists locally in the original working directory but is excluded by `.gitignore`
(`*.pickle`, `*.joblib`, `*.npy`, `*.npz`, `*.dat`, `*.csv`, `*.xlsx`, `topic_models/`, `data/`).
Together they were roughly 39 GB, which GitHub could not accept.

| Directory | Contents | How to regenerate |
|---|---|---|
| `data/` | `aozora.xlsx`, `list_person_all_extended_utf8.csv` (Aozora source lists), `books_final.csv`, `author_final.csv` (cleaned final tables), `econ.csv`, `education.csv`, `urbanization.xlsx`, `vital.xlsx`, `death_causes.xlsx`, `SuicideRate.xlsx`, `persons.csv`, `docs.csv` | Aozora lists come from the Aozora Bunko site; the contextual stats are public Japanese government/statistics sources; the `*_final` tables come from the collection and feature notebooks. |
| `collect/` | Intermediate scrape outputs (`authors*.csv`, `books.csv`, `get_books.csv`, `new_author.csv`, `author_with_first_pub_age.csv`, `doc.csv`) | `aozora_scrape.py`, `fetch_author_info.py`, `src/author.ipynb` |
| `saved_steps/` | Chunked texts, embeddings, UMAP outputs, document-term matrix and vectorizer, tokenized docs, `classes.csv`, `features.csv`, `prob.csv` | `topic_modeling.ipynb` and `src/feature_engineering.ipynb` |
| `topic_models/` | About 50 pickled BERTopic models (about 1.4 GB each), named by their settings: `topic_model_umap_200_hdbscan_sample<min_samples>_cluster<min_cluster_size>.pickle` and similar, plus `df.csv` and `failed_example.pickle` | Re-run the tuning section of `topic_modeling.ipynb`. |

The notebooks read from relative paths such as `./data/...` and `./saved_steps/...`, so recreate those folders
(or point the paths elsewhere) before running them.

## Git history note

The 29 local commits made during topic modeling (one per batch of models tried) were squashed into a single
commit before pushing, because the commits contained the large model/data files. The original history is
preserved only in the local branch `backup_topic_modeling_full`.

## Security note

`src/fetch_book_info.py` contains a hardcoded DeepSeek session token that has been in the repository history
since the first commit. Treat it as leaked: revoke or rotate it, and load secrets from environment variables
instead. `src/make_sql.ipynb` contains a local Postgres connection string with a placeholder password.
