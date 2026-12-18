# Student 1 Deliverables

## Corpus
- 2 themes x 25 books each
- `corpus/theme1/` — 25 Arabic book texts
- `corpus/theme2/` — 25 Arabic book texts
- `corpus/labels.csv` — filename and theme label for each book

## Preprocessing
`scripts/preprocess.py`:
1. Arabic normalization (light)
2. Stopword removal
3. Tokenization
4. Arabic Light Stemmer

Output: `corpus_clean.csv`

## Word Count Representation + Evaluation
`scripts/evaluate_count.py`:
- Vectorizer: `CountVectorizer(max_features=8000, min_df=2)`
- Classifiers: SVM, DecisionTree, RandomForest, KNN, LogisticRegression
- Evaluation: 5-fold stratified cross-validation, macro F1

Output: `results/count_results.csv`

## Results
| Classifier | F1_macro_mean | F1_macro_std |
|---|---|---|
| SVM | 0.8227 | 0.1633 |
| DecisionTree | 0.6371 | 0.1332 |
| RandomForest | 0.8937 | 0.1205 |
| KNN | 0.7905 | 0.0725 |
| LogisticRegression | 0.8573 | 0.1038 |