import os
import pandas as pd
from arabinlp import normalize_arabic, remove_stopwords, tokenize, ArabicLightStemmer

def preprocess_text(text):
    text = normalize_arabic(text, level="light")
    # remove_stopwords expects a string, returns a list of tokens
    filtered_tokens = remove_stopwords(text)
    # Join the tokens back into a string, then tokenize
    tokens = tokenize(" ".join(filtered_tokens))
    stemmer = ArabicLightStemmer()
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)

corpus_dir = "corpus"
data = []

for theme in ["theme1", "theme2"]:
    theme_dir = os.path.join(corpus_dir, theme)
    for fname in os.listdir(theme_dir):
        if fname.endswith(".txt"):
            path = os.path.join(theme_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            cleaned = preprocess_text(raw)
            data.append({"filename": f"{theme}/{fname}", "text": cleaned, "theme": theme})

df = pd.DataFrame(data)
df.to_csv("corpus_clean.csv", index=False)
print(f"Done: {len(df)} books")