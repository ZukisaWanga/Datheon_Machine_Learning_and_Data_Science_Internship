# Datheon Machine Learning & Data Science Internship

Completed project submissions for the Datheon ML & Data Science Internship syllabus.
All four tasks are delivered as **fully executed Jupyter notebooks** — every cell has been run end-to-end,
with all metrics, plots and conclusions saved in the files.

## 📋 Tasks completed (4 of 4)

| # | Task | Notebook | Headline results |
|---|------|----------|------------------|
| 1 | **Iris Flower Classification** — Logistic Regression vs Decision Tree | [`task1_iris_classification/`](task1_iris_classification/iris_classification_project.ipynb) | Both models: **93.33% accuracy**, macro P/R/F1 = 0.9333; setosa classified perfectly |
| 2 | **California Housing Price Prediction** — OLS vs Ridge vs Lasso | [`task2_california_housing_regression/`](task2_california_housing_regression/california_housing_regression_project.ipynb) | RMSE ≈ **$71,190**, R² ≈ **0.613**; VIF-based multicollinearity reduction; GridSearchCV-tuned alphas |
| 3 | **Telco Customer Churn Classifier** — Random Forest + SMOTE vs XGBoost + class weighting | [`task3_telco_churn_classification/`](task3_telco_churn_classification/telco_churn_classification_project.ipynb) | Test ROC-AUC: **RF 0.841, XGB 0.838** — both exceed the required **>0.80**; churn recall up to 0.78 |
| 4 | **NLP Sentiment Classification (TF-IDF)** — MultinomialNB vs Logistic Regression | [`task4_nlp_sentiment_classification/`](task4_nlp_sentiment_classification/nlp_sentiment_classification_project.ipynb) | Accuracy: **NB 86.95%, LR 88.70%** (AUC 0.955); live `predict_sentiment()` helper included |

## 🗂 Repository structure

```
├── task1_iris_classification/
│   └── iris_classification_project.ipynb
├── task2_california_housing_regression/
│   └── california_housing_regression_project.ipynb
├── task3_telco_churn_classification/
│   └── telco_churn_classification_project.ipynb
├── task4_nlp_sentiment_classification/
│   └── nlp_sentiment_classification_project.ipynb
├── requirements.txt
└── README.md
```

## 🔬 What each notebook covers

**Task 1 — Iris Classification**
EDA with Seaborn pairplots, stratified 80/20 split, `StandardScaler` pipelines, Logistic Regression &
Decision Tree, classification reports, confusion-matrix heatmaps, decision-boundary visualizations, and a
written conclusion answering the discussion questions.

**Task 2 — Housing Regression**
Missing-value imputation (`SimpleImputer`), correlation heatmap, engineered interaction/ratio features,
multicollinearity handling via VIF analysis, `ColumnTransformer` (scaling + one-hot encoding),
`GridSearchCV` alpha tuning for Ridge/Lasso, RMSE/MAE/R² benchmark, predicted-vs-actual plots and residual
distribution curves.

**Task 3 — Churn Classification**
`TotalCharges` cleaning with justified null handling, OneHotEncoder preprocessing, **two imbalance
strategies** (SMOTE inside an `imblearn` pipeline for Random Forest; `scale_pos_weight` for XGBoost),
stratified 5-fold cross-validation, ROC curves, confusion matrices and top-10 feature-importance charts.

**Task 4 — NLP Sentiment**
Full text-cleaning pipeline (lowercasing, HTML-tag removal, punctuation stripping, stopword removal with
negation words preserved, WordNet lemmatization), `TfidfVectorizer(max_features=5000)` with unigrams+bigrams,
MultinomialNB & Logistic Regression benchmarks, most-influential-terms charts, and an interactive
`predict_sentiment()` helper tested on live custom phrases **and** on the task's required
`sentiment_reviews.csv` starter file. *Note:* the starter file contains only 10 demo rows, so the models are
trained on the standard IMDB 50K movie-review corpus (stratified 20,000-review sample) — this design decision
is documented inside the notebook.

## ⚙️ Setup & how to run

```bash
pip install -r requirements.txt
jupyter notebook   # or open the notebooks in VS Code / JupyterLab
```

Each notebook is self-contained and downloads its dataset directly from the public URL specified in the task
(internet connection required). Run cells top-to-bottom.

## 🔁 Reproducibility

All train/test splits, cross-validation folds, resampling and models use `random_state=42`, so results are
reproducible with the same datasets and compatible library versions (see `requirements.txt`).
