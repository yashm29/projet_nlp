from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

df = pd.read_csv(RESULTS / "count_results.csv")
order = ["SVM", "KNN", "DecisionTree", "RandomForest", "LogisticRegression"]
df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)
df = df.sort_values("model")

x = np.arange(len(df))
w = 0.2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.bar(x - 1.5 * w, df["accuracy"], w, label="Accuracy")
ax1.bar(x - 0.5 * w, df["precision"], w, label="Precision")
ax1.bar(x + 0.5 * w, df["recall"], w, label="Recall")
ax1.bar(x + 1.5 * w, df["f1"], w, label="F1")
ax1.set_xticks(x)
ax1.set_xticklabels(df["model"], rotation=15)
ax1.set_ylim(0.65, 0.90)  # the axis does not start at 0
ax1.set_title("Word count: all metrics")
ax1.set_xlabel("Classifier")
ax1.set_ylabel("Score")
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.legend()

ax2.plot(df["model"].astype(str), df["f1"], marker="o", linewidth=2, color="black")
for i, v in enumerate(df["f1"]):
    ax2.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=10)
ax2.set_ylim(0.65, 0.90)
ax2.set_title("Word count: macro F1")
ax2.set_xlabel("Classifier")
ax2.set_ylabel("Macro F1")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.tick_params(axis="x", rotation=15)

plt.tight_layout()
out = RESULTS / "count_classifiers_comparison_bar_line.png"
plt.savefig(out, dpi=300)
print("saved", out)