import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42

MODELS = {
    "SVM": (LinearSVC(random_state=SEED, max_iter=5000),
            {"clf__C": [0.1, 1, 10]}),
    "DecisionTree": (DecisionTreeClassifier(random_state=SEED),
                     {"clf__max_depth": [None, 10, 20]}),
    "RandomForest": (RandomForestClassifier(random_state=SEED),
                     {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 20]}),
    "KNN": (KNeighborsClassifier(metric="cosine"),
            {"clf__n_neighbors": [3, 5, 9]}),
    "LogisticRegression": (LogisticRegression(max_iter=2000, random_state=SEED),
                           {"clf__C": [0.1, 1, 10]}),
}


def new_vectorizer():
    return CountVectorizer(max_features=8000, min_df=2)


def oov_rate(train_texts, test_texts):
    """Share of test tokens that are NOT in the vocabulary learned on train."""
    vec = new_vectorizer().fit(train_texts)
    vocab, analyzer = vec.vocabulary_, vec.build_analyzer()
    tokens = [w for t in test_texts for w in analyzer(t)]
    return float(np.mean([w not in vocab for w in tokens]))


def main():
    df = pd.read_csv(ROOT / "corpus_chunks.csv")
    X = df["text"].values
    groups = df["book_id"].values
    le = LabelEncoder()
    y = le.fit_transform(df["theme"].values)
    labels = list(range(len(le.classes_)))
    print(f"{len(df)} chunks, {df['book_id'].nunique()} books, classes: {list(le.classes_)}")

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(outer.split(X, y, groups))

    oov = [oov_rate(X[tr], X[te]) for tr, te in folds]
    pd.DataFrame({"fold": range(1, 6), "oov_rate": oov}).to_csv(
        RESULTS / "count_oov.csv", index=False)
    print(f"Mean OOV rate (test tokens unseen in train): {np.mean(oov):.4f}")

    rows, best_params = [], {}
    for name, (clf, grid) in MODELS.items():
        accs, precs, recs, f1s, times = [], [], [], [], []
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        best_params[name] = []
        for fold, (tr, te) in enumerate(folds, 1):
            pipe = Pipeline([("vec", new_vectorizer()), ("clf", clf)])
            search = GridSearchCV(
                pipe, grid, scoring="f1_macro", n_jobs=-1,
                cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED))
            t0 = time.time()
            search.fit(X[tr], y[tr], groups=groups[tr])
            times.append(time.time() - t0)

            pred = search.predict(X[te])
            p, r, f, _ = precision_recall_fscore_support(
                y[te], pred, average="macro", zero_division=0)
            accs.append(accuracy_score(y[te], pred))
            precs.append(p); recs.append(r); f1s.append(f)
            cm += confusion_matrix(y[te], pred, labels=labels)
            best_params[name].append({k: (None if v is None else v)
                                      for k, v in search.best_params_.items()})
            print(f"{name} fold {fold}: acc={accs[-1]:.3f} f1={f:.3f}")

        rows.append({
            "model": name,
            "accuracy": round(np.mean(accs), 4),
            "precision": round(np.mean(precs), 4),
            "recall": round(np.mean(recs), 4),
            "f1": round(np.mean(f1s), 4),
            "train_time": round(np.mean(times), 2),
            "accuracy_std": round(np.std(accs), 4),
            "f1_std": round(np.std(f1s), 4),
        })
        pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(
            RESULTS / f"count_confusion_{name}.csv")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "count_results.csv", index=False)
    with open(RESULTS / "count_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, default=str)
    print("\n", out.to_string(index=False))
    print("Saved results/count_results.csv, count_oov.csv, confusion matrices, best params")


if __name__ == "__main__":
    main()