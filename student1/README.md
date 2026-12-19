# Arabic book classification (Hindawi)

NLP mini-project, USTHB M2 HPC 2026/2027. We classify Arabic books by theme and compare
text representations, following Sabri et al. (2022).

This part (student 1): 50 books from safahat.org, 25 in business management and 25 in economics,
and the word count representation tested with SVM, decision tree, random forest, KNN and logistic regression.

## Folders

- `corpus/`: the books, one `.txt` per book
- `scripts/`: preprocessing, evaluation and plots
- `results/`: result tables, confusion matrices and charts

## Run

```
pip install -r requirements.txt
python scripts/preprocess.py
python scripts/evaluate_count.py
```

Run the commands from the root of the project.
Protocol

Chunks of 500 words, 5-fold StratifiedGroupKFold grouped by book, vectorizer fitted on train folds only, GridSearchCV for tuning, seed 42.
>>>>>>> 83cc3712cde7dd1db92c741e87e6a2a017ac1046
