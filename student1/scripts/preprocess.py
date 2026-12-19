# Cleans the books and cuts them into chunks. Run from the project root:
#   python scripts/preprocess.py
#
# order of the steps matters:
#   1. remove diacritics, unify alef (keep ى and ة)
#   2. tokenize
#   3. remove the stop words (original words, before the affixes are cut)
#   4. remove prefixes/suffixes (needs the vocabulary of the whole corpus)
#   5. normalize_arabic (ى -> ي ...), then stop words again on the final form
# outputs: corpus_clean.csv (one row per book), corpus_chunks.csv (one row per chunk)
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from arabic_affixes import arabic_tokens, clean_mapping

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"

THEME_NAMES = {
    "theme1": "ادارة الأعمال",
    "theme2": "اقتصاد",
}

CHUNK_SIZE = 500          # words per chunk
MIN_CHUNK = 100           # a last chunk shorter than this is dropped
MAX_CHUNKS_PER_BOOK = 30  # so long books do not dominate


def make_chunks(tokens):
    chunks = [tokens[i:i + CHUNK_SIZE] for i in range(0, len(tokens), CHUNK_SIZE)]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK:
        chunks = chunks[:-1]
    if len(chunks) > MAX_CHUNKS_PER_BOOK:
        # keep evenly spaced chunks
        step = len(chunks) / MAX_CHUNKS_PER_BOOK
        chunks = [chunks[int(i * step)] for i in range(MAX_CHUNKS_PER_BOOK)]
    return chunks


def main():
    # first pass: read all the books and count the words of the corpus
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
    print(f"{len(all_counts)} different words in {len(raw_books)} books")

    # steps 3 to 5 once per different word (much faster than once per token)
    mapping = clean_mapping(all_counts)

    # second pass: apply to each book and make the chunks
    books, chunk_rows = [], []
    for folder, theme, i, fname, tokens in raw_books:
        book_id = f"{folder}_{i:02d}"
        tokens = [mapping[t] for t in tokens if mapping[t]]
        books.append({
            "book_id": book_id,
            "filename": f"{folder}/{fname}",
            "title": fname[:-4].replace("_", " "),
            "theme": theme,
            "n_words": len(tokens),
            "text": " ".join(tokens),
        })
        for j, chunk in enumerate(make_chunks(tokens)):
            chunk_rows.append({
                "chunk_id": f"{book_id}_c{j:03d}",
                "book_id": book_id,
                "theme": theme,
                "text": " ".join(chunk),
            })
        print(f"{book_id}: {len(tokens)} words")

    pd.DataFrame(books).to_csv(ROOT / "corpus_clean.csv", index=False)
    pd.DataFrame(chunk_rows).to_csv(ROOT / "corpus_chunks.csv", index=False)
    print(f"done: {len(books)} books, {len(chunk_rows)} chunks")


if __name__ == "__main__":
    main()