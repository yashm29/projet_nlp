from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

df = pd.read_csv(RESULTS / "count_results.csv")
order = ["SVM", "KNN", "DecisionTree", "RandomForest", "LogisticRegression"]
df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)
df = df.sort_values("model")

x = np.arange(len(df))
width = 0.2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# --- Left: grouped bar chart ---
ax1.bar(x - 1.5*width, df["accuracy"], width, label="Accuracy")
ax1.bar(x - 0.5*width, df["precision"], width, label="Precision")
ax1.bar(x + 0.5*width, df["recall"], width, label="Recall")
ax1.bar(x + 1.5*width, df["f1"], width, label="F1-score")
ax1.set_xticks(x)
ax1.set_xticklabels(df["model"], rotation=15)
ax1.set_ylim(0.65, 0.90)
ax1.set_title("Bar chart: Word Count classifiers")
ax1.set_xlabel("Classifieurs")
ax1.set_ylabel("Score")
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.legend()

# --- Right: F1 only line chart with zoom ---
ax2.plot(df["model"].astype(str), df["f1"], marker="o", linewidth=2.5, color="darkred", label="F1-score")
for i, v in enumerate(df["f1"]):
    ax2.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=10)
ax2.set_ylim(0.65, 0.90)
ax2.set_title("Line chart: F1-score only (Word Count)")
ax2.set_xlabel("Classifieurs")
ax2.set_ylabel("Macro F1")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.tick_params(axis="x", rotation=15)
ax2.legend()

plt.tight_layout()
out_path = RESULTS / "count_classifiers_comparison_bar_line.png"
plt.savefig(out_path, dpi=300)
print(f"Saved: {out_path}")
plt.show()