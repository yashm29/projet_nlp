"""
Step 1 - Preprocessing.   Run from the project root:  python scripts/preprocess.py

Pipeline (the ORDER matters):
  1. pre-normalization : remove diacritics / tatweel, unify alef (keeps ى and ة)
  2. tokenization      : Arabic words only
  3. affix removal     : prefixes + pronoun / plural / nisba suffixes (needs the corpus vocabulary,
                         so the whole corpus is read first)
  4. final normalization (ى -> ي ...) with normalize_arabic
  5. stop-word removal
Then each book is split into chunks.
Outputs: corpus_clean.csv (1 row / book) and corpus_chunks.csv (1 row / chunk)
"""
import os
from collections import Counter
from pathlib import Path

import pandas as pd
from arabinlp import normalize_arabic, remove_stopwords

from student1.scripts.arabic_affixes import arabic_tokens, make_vocab, remove_al_and_prefix

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"

THEME_NAMES = {
    "theme1": "ادارة الأعمال",
    "theme2": "اقتصاد",
}

CHUNK_SIZE = 500          # words per chunk
MIN_CHUNK = 100           # drop a last chunk shorter than this
MAX_CHUNKS_PER_BOOK = 30  # same weight for every book (long books must not dominate)


def make_chunks(tokens):
    chunks = [tokens[i:i + CHUNK_SIZE] for i in range(0, len(tokens), CHUNK_SIZE)]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK:
        chunks = chunks[:-1]
    if len(chunks) > MAX_CHUNKS_PER_BOOK:  # evenly spaced, deterministic
        step = len(chunks) / MAX_CHUNKS_PER_BOOK
        chunks = [chunks[int(i * step)] for i in range(MAX_CHUNKS_PER_BOOK)]
    return chunks


def main():
    # ---- pass 1: read every book, steps 1-2, count the words of the whole corpus
    raw_books = []
    all_counts = Counter()
    for folder, theme in THEME_NAMES.items():
        theme_dir = CORPUS_DIR / folder
        for i, fname in enumerate(sorted(os.listdir(theme_dir))):
            if not fname.endswith(".txt"):
                continue
            tokens = arabic_tokens((theme_dir / fname).read_text(encoding="utf-8"))
            all_counts.update(tokens)
            raw_books.append((folder, theme, i, fname, tokens))
    vocab = make_vocab(all_counts)
    print(f"Vocabulary: {len(all_counts)} distinct words in {len(raw_books)} books")

    # ---- step 3 + 4 once per distinct word (fast)
    final = {w: normalize_arabic(remove_al_and_prefix(w, vocab), level="light")
             for w in all_counts}

    # ---- pass 2: affixes, normalization, stop words, chunks
    books, chunk_rows = [], []
    for folder, theme, i, fname, tokens in raw_books:
        book_id = f"{folder}_{i:02d}"
        tokens = remove_stopwords(" ".join(final[t] for t in tokens))
        books.append({
            "book_id": book_id,
            "filename": f"{folder}/{fname}",
            "title": fname[:-4].replace("_", " "),
            "theme": theme,
            "n_words": len(tokens),
            "text": " ".join(tokens),
        })
        for j, ch in enumerate(make_chunks(tokens)):
            chunk_rows.append({
                "chunk_id": f"{book_id}_c{j:03d}",
                "book_id": book_id,
                "theme": theme,
                "text": " ".join(ch),
            })
        print(f"{book_id}: {len(tokens)} words")

    pd.DataFrame(books).to_csv(ROOT / "corpus_clean.csv", index=False)
    pd.DataFrame(chunk_rows).to_csv(ROOT / "corpus_chunks.csv", index=False)
    print(f"Done: {len(books)} books, {len(chunk_rows)} chunks")


if __name__ == "__main__":
    main()