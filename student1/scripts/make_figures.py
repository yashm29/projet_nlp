from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
MODELS = ["SVM", "DecisionTree", "RandomForest", "KNN", "LogisticRegression"]
DARK, LIGHT = "0.25", "0.7"


def ar(text):
    # arabic in matplotlib: recent versions shape it alone, older ones need reshaper + bidi
    version = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    if version >= (3, 11):
        return text
    try:
        from arabic_reshaper import reshape
        from bidi.algorithm import get_display
        return get_display(reshape(text))
    except ImportError:
        return text


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def corpus_overview(books, chunks, themes):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.boxplot([books[books.theme == t].n_words for t in themes])
    a1.set_xticklabels([ar(t) for t in themes])
    a1.set_ylabel("words per book (after preprocessing)")
    a1.set_title("Length of the books")
    counts = chunks.theme.value_counts().reindex(themes)
    a2.bar([ar(t) for t in themes], counts.values, color=[DARK, LIGHT])
    for i, v in enumerate(counts.values):
        a2.text(i, v + 5, str(v), ha="center")
    a2.set_ylabel("number of chunks")
    a2.set_title("Chunks per theme")
    save(fig, "corpus_overview.png")


def top_words(chunks, themes):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, theme in zip(axes, themes):
        counter = Counter(w for text in chunks[chunks.theme == theme].text for w in text.split())
        words, values = zip(*counter.most_common(15))
        ax.barh([ar(w) for w in words][::-1], values[::-1], color=DARK)
        ax.set_title(ar(theme))
        ax.set_xlabel("frequency")
    save(fig, "top_words.png")


def discriminative_words(chunks, themes):
    # logistic regression fitted on all the chunks, only to look at the words (not an evaluation)
    vec = CountVectorizer(max_features=8000, min_df=2)
    X = vec.fit_transform(chunks.text)
    y = (chunks.theme == themes[1]).astype(int)
    coef = LogisticRegression(max_iter=2000).fit(X, y).coef_[0]
    words = np.array(vec.get_feature_names_out())
    order = np.argsort(coef)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, idx, theme in ((axes[0], order[:15], themes[0]), (axes[1], order[-15:][::-1], themes[1])):
        ax.barh([ar(w) for w in words[idx]][::-1], np.abs(coef[idx])[::-1], color=DARK)
        ax.set_title(ar(theme))
        ax.set_xlabel("weight in the logistic regression")
    save(fig, "discriminative_words.png")


def confusion_matrices():
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, name in zip(axes, MODELS):
        cm = pd.read_csv(RESULTS / f"count_confusion_{name}.csv", index_col=0)
        pct = cm.values / cm.values.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Greys", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = "white" if pct[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm.values[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center", color=color)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([ar(c) for c in cm.columns], fontsize=8)
        ax.set_yticklabels([ar(c) for c in cm.index], fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_title(name)
    axes[0].set_ylabel("true")
    save(fig, "confusion_matrices.png")


def preprocessing_comparison():
    df = pd.read_csv(RESULTS / "preprocessing_comparison.csv")
    x = np.arange(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, df.SVM_F1, w, yerr=df.SVM_std, capsize=3, color=DARK, label="SVM")
    ax.bar(x + w / 2, df.LR_F1, w, yerr=df.LR_std, capsize=3, color=LIGHT, label="Logistic regression")
    ax.set_xticks(x)
    ax.set_xticklabels(df.method)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("macro F1 (mean and std over the 5 folds)")
    ax.set_title("Preprocessing methods, word count")
    ax.legend(loc="lower right")
    save(fig, "preprocessing_comparison.png")


def oov_and_time():
    oov = pd.read_csv(RESULTS / "count_oov.csv")
    res = pd.read_csv(RESULTS / "count_results.csv").set_index("model").loc[MODELS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.bar(oov.fold, oov.oov_rate * 100, color=DARK)
    a1.axhline(oov.oov_rate.mean() * 100, color="black", linestyle="--", linewidth=1)
    a1.set_xlabel("fold")
    a1.set_ylabel("OOV rate (%)")
    a1.set_title(f"Test tokens not in the training vocabulary (mean {oov.oov_rate.mean():.1%})")
    a2.bar(MODELS, res.train_time, color=DARK)
    a2.set_ylabel("training time (s)")
    a2.set_title("Training time with grid search")
    a2.tick_params(axis="x", rotation=20)
    save(fig, "oov_and_time.png")


def main():
    chunks = pd.read_csv(ROOT / "corpus_chunks.csv")
    themes = list(chunks.theme.unique())
    if (ROOT / "corpus_clean.csv").exists():
        corpus_overview(pd.read_csv(ROOT / "corpus_clean.csv"), chunks, themes)
    top_words(chunks, themes)
    discriminative_words(chunks, themes)
    confusion_matrices()
    if (RESULTS / "preprocessing_comparison.csv").exists():
        preprocessing_comparison()
    oov_and_time()


if __name__ == "__main__":
    main()