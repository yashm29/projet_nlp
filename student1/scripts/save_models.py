import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS = ROOT / "results"


def main():
    # 1. Load your preprocessed chunks (1,469 chunks, 51 books)
    df = pd.read_csv(ROOT / "corpus_chunks.csv")
    X_text = df["text"].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(df["theme"].values)

    # 2. Save corpus.csv for interface browsing (cleaned books)
    if (ROOT / "corpus_clean.csv").exists():
        books = pd.read_csv(ROOT / "corpus_clean.csv")
        books.to_csv(ROOT / "corpus.csv", index=False)
        print("Saved corpus.csv")

    # 3. Fit CountVectorizer (Word Count / Representation 1)
    vec = CountVectorizer(max_features=8000, min_df=2)
    X = vec.fit_transform(X_text)

    with open(MODELS_DIR / "vocabulaire_count.pkl", "wb") as f:
        pickle.dump(vec, f)
    print("Saved models/vocabulaire_count.pkl")

    # 4. Train 5 classifiers on the full chunk set
    # Use typical/best hyperparameters from count_best_params.json (or safe defaults)
    classifiers = {
        "SVM": LinearSVC(random_state=42, max_iter=5000, C=1),
        "DecisionTree": DecisionTreeClassifier(random_state=42, max_depth=10),
        "RandomForest": RandomForestClassifier(random_state=42, n_estimators=200, max_depth=None),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42, C=10),
    }

    trained = {}
    for name, clf in classifiers.items():
        clf.fit(X, y)
        trained[name] = clf
        print(f"Trained {name}")

    with open(MODELS_DIR / "modeles_count.pkl", "wb") as f:
        pickle.dump(trained, f)
    print("Saved models/modeles_count.pkl")

    # 5. Save method metadata (so the interface knows how to preprocess + class names)
    method_info = {
        "representation": "Word Count (Bag-of-Words)",
        "vectorizer": "CountVectorizer(max_features=8000, min_df=2)",
        "preprocessing": "arabic_affixes: pre_normalize -> tokenize -> stopwords -> vocab-aware remove_al_and_prefix -> normalize_arabic",
        "classes": list(le.classes_),
        "n_chunks": len(df),
        "n_books": int(df["book_id"].nunique()),
    }
    with open(MODELS_DIR / "methode_count.pkl", "wb") as f:
        pickle.dump(method_info, f)
    print("Saved models/methode_count.pkl")

    # 6. Save results table in expected name for interface
    res_path = RESULTS / "count_results.csv"
    if res_path.exists():
        res = pd.read_csv(res_path)
        res.to_csv(RESULTS / "resultats_count.csv", index=False)
        print("Saved results/resultats_count.csv")


if __name__ == "__main__":
    main()