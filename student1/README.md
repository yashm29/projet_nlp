<<<<<<< HEAD
Classification thématique des livres arabes (Hindawi / safahat.org)

USTHB - Master 2 HPC - NLP mini-project 2026/2027

Structure
corpus/ raw books (one .txt per book, one folder per theme) + labels.csv
scripts/scrape.py automatic collection of the books (rebuilds corpus/)
scripts/preprocess.py cleaning + chunking -> corpus_clean.csv, corpus_chunks.csv
scripts/evaluate_count.py Representation 1 (Word Count) + 5 classifiers
results/ result tables, confusion matrices, OOV rates
app/ user interface (corpus browser + results)
Run
pip install -r requirements.txt
python scripts/scrape.py
python scripts/preprocess.py
python scripts/evaluate_count.py
Protocol

Chunks of 500 words, 5-fold StratifiedGroupKFold grouped by book, vectorizer fitted on train folds only, GridSearchCV for tuning, seed 42.
=======
Classification thématique des livres arabes (Hindawi / safahat.org)

USTHB - Master 2 HPC - NLP mini-project 2026/2027

Structure
corpus/ raw books (one .txt per book, one folder per theme) + labels.csv
scripts/scrape.py automatic collection of the books (rebuilds corpus/)
scripts/preprocess.py cleaning + chunking -> corpus_clean.csv, corpus_chunks.csv
scripts/evaluate_count.py Representation 1 (Word Count) + 5 classifiers
results/ result tables, confusion matrices, OOV rates
app/ user interface (corpus browser + results)
Run
pip install -r requirements.txt
python scripts/scrape.py
python scripts/preprocess.py
python scripts/evaluate_count.py
Protocol

Chunks of 500 words, 5-fold StratifiedGroupKFold grouped by book, vectorizer fitted on train folds only, GridSearchCV for tuning, seed 42.
>>>>>>> 83cc3712cde7dd1db92c741e87e6a2a017ac1046
