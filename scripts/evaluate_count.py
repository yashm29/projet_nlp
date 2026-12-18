import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("corpus_clean.csv")
X_text = df["text"].values

le = LabelEncoder()
y = le.fit_transform(df["theme"].values)  # theme1->0, theme2->1

vectorizer = CountVectorizer(max_features=8000, min_df=2)
X = vectorizer.fit_transform(X_text)
print(f"Feature matrix shape: {X.shape}")

classifiers = {
    "SVM": LinearSVC(),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scorer = make_scorer(f1_score, average="macro")

results = []
for name, clf in classifiers.items():
    scores = cross_val_score(clf, X, y, cv=cv, scoring=scorer)
    results.append({
        "Classifier": name,
        "F1_macro_mean": round(scores.mean(), 4),
        "F1_macro_std": round(scores.std(), 4),
    })
    print(f"{name}: F1 = {scores.mean():.4f} (+/- {scores.std():.4f})")

pd.DataFrame(results).to_csv("count_results.csv", index=False)
print("Saved: count_results.csv")