import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from arabinlp import (
    ArabicLemmatizer,
    ArabicLightStemmer,
    normalize_arabic,
    remove_stopwords,
    tokenize,
)
from student1.scripts.arabic_affixes import arabic_tokens, make_vocab, remove_al_and_prefix as remove_affix_vocab

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

THEME_NAMES = {"theme1": "ادارة الأعمال", "theme2": "اقتصاد"}
CHUNK_SIZE = 500
MIN_CHUNK = 100
MAX_CHUNKS_PER_BOOK = 30
SEED = 42

light_stemmer = ArabicLightStemmer()
lemmatizer = ArabicLemmatizer()


def remove_al_prefix_simple(word):
    for prefix in ["وال", "بال", "فال", "كال", "لل"]:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            return word[len(prefix):]
    if word.startswith("ال") and len(word) > 2:
        return word[2:]
    if len(word) >= 4 and word[0] in "بوكفل":
        return word[1:]
    return word


def strip_single_prefix(word):
    if len(word) >= 4 and word[0] in "بوكفل":
        return word[1:]
    return word


def load_raw():
    books = []
    for folder, theme in THEME_NAMES.items():
        d = CORPUS_DIR / folder
        for i, fname in enumerate(sorted(os.listdir(d))):
            if fname.endswith(".txt"):
                raw = (d / fname).read_text(encoding="utf-8")
                books.append((f"{folder}_{i:02d}", theme, raw))
    return books


def make_chunks(tokens):
    chunks = [tokens[i:i + CHUNK_SIZE] for i in range(0, len(tokens), CHUNK_SIZE)]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK:
        chunks = chunks[:-1]
    if len(chunks) > MAX_CHUNKS_PER_BOOK:
        step = len(chunks) / MAX_CHUNKS_PER_BOOK
        chunks = [chunks[int(i * step)] for i in range(MAX_CHUNKS_PER_BOOK)]
    return chunks


def preprocess_text(text, mode, vocab=None):
    if mode == "al_vocab":
        tokens = arabic_tokens(text)
        tokens = [remove_affix_vocab(t, vocab) for t in tokens]
        return tokens

    text = normalize_arabic(text, level="light")
    tokens = tokenize(" ".join(remove_stopwords(text)))

    if mode == "none":
        return tokens
    if mode == "light":
        return [light_stemmer.stem(t) for t in tokens]
    if mode == "lemma":
        return [lemmatizer.lemmatize(strip_single_prefix(t)) for t in tokens]
    if mode == "al_prefix":
        return [remove_al_prefix_simple(t) for t in tokens]
    raise ValueError(mode)


def build_df(raw_books, mode):
    vocab = None
    if mode == "al_vocab":
        # Build corpus-level vocabulary once from all pre-normalized tokens
        from collections import Counter
        all_counts = Counter()
        for _, _, raw in raw_books:
            all_counts.update(arabic_tokens(raw))
        vocab = make_vocab(all_counts)

    rows = []
    for book_id, theme, raw in raw_books:
        toks = preprocess_text(raw, mode, vocab=vocab)
        for j, ch in enumerate(make_chunks(toks)):
            rows.append({
                "chunk_id": f"{book_id}_c{j:03d}",
                "book_id": book_id,
                "theme": theme,
                "text": " ".join(ch),
            })
    return pd.DataFrame(rows)


def evaluate(df, mode_name):
    X = df["text"].values
    groups = df["book_id"].values
    le = LabelEncoder()
    y = le.fit_transform(df["theme"].values)

    vec = CountVectorizer(max_features=8000, min_df=2)
    X_vec = vec.fit_transform(X)
    vocab = X_vec.shape[1]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scorer = make_scorer(f1_score, average="macro")

    models = {
        "SVM": LinearSVC(random_state=SEED, max_iter=5000),
        "LR": LogisticRegression(max_iter=2000, random_state=SEED),
    }

    row = {"method": mode_name, "n_chunks": len(df), "vocab": vocab}
    for name, clf in models.items():
        scores = cross_val_score(clf, X_vec, y, cv=cv, scoring=scorer, groups=groups)
        row[f"{name}_F1"] = round(np.mean(scores), 4)
        row[f"{name}_std"] = round(np.std(scores), 4)
        print(f"  {mode_name:10} | {name}: F1 = {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
    return row


def main():
    raw_books = load_raw()
    print(f"Loaded {len(raw_books)} books")

    all_rows = []
    for mode in ["none", "light", "lemma", "al_prefix", "al_vocab"]:
        print(f"\n=== Mode: {mode} ===")
        df = build_df(raw_books, mode)
        print(f"Built {len(df)} chunks")
        all_rows.append(evaluate(df, mode))

    out = pd.DataFrame(all_rows)
    out.to_csv(RESULTS / "preprocessing_comparison.csv", index=False)
    print("\n=== Summary Table ===")
    print(out.to_string(index=False))
    print(f"\nSaved: {RESULTS / 'preprocessing_comparison.csv'}")


if __name__ == "__main__":
    main()