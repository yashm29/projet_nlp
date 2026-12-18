# Classification thématique des livres arabes (Hindawi / safahat.org)

USTHB - Master 2 HPC - NLP mini-project 2026/2027

## Structure
- `corpus/`            raw books (one .txt per book, one folder per theme) + `labels.csv`
- `scripts/scrape.py`  automatic collection of the books (rebuilds `corpus/`)
- `scripts/preprocess.py`  cleaning + chunking -> `corpus_clean.csv`, `corpus_chunks.csv`
- `scripts/evaluate_count.py`  Representation 1 (Word Count) + 5 classifiers
- `results/`           result tables, confusion matrices, OOV rates
- `app/`               user interface (corpus browser + results)

## Run
```
pip install -r requirements.txt
python scripts/scrape.py
python scripts/preprocess.py
python scripts/evaluate_count.py
```

## Protocol
Chunks of 500 words, 5-fold StratifiedGroupKFold grouped by book, vectorizer fitted
on train folds only, GridSearchCV for tuning, seed 42.

## Team
| Student | Contribution |
|---|---|
| 1 | ... |
| 2 | ... |
| 3 | ... |
| 4 | ... |

## Sources
- Sabri, El Beggar, Kissi (2022), Comparative study of Arabic text classification using feature vectorization methods, Procedia Computer Science 198.
- Hindawi Foundation, https://www.safahat.org