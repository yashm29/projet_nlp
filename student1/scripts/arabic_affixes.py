"""
Shared Arabic affix stripping (prefixes + pronoun / plural / nisba suffixes).
Used by preprocess.py and words_comparison.py.

IMPORTANT: this runs BEFORE the final normalization (ى -> ي, ...), so that a word
ending with alef maqsura (ملتقى) is not mistaken for a word ending with yaa.
"""
import re
from collections import Counter

from arabinlp import tokenize

MIN_LEN = 2
STRIP_NISBA = True      # also remove the final ي / ية (اقتصادي -> اقتصاد, عالمية -> عالم)

PREFIXES = ["وال", "بال", "فال", "كال", "لل", "ال"]
PRONOUN_SUFFIXES = ["هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ن", "ه", "ك"]
PLURAL_SUFFIXES = ["ات", "ون", "ين", "ان", "وا"]
NISBA_SUFFIXES = ["ية", "ي"]

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_WORD = re.compile(r"[\u0621-\u064A\u0671]+")


def pre_normalize(text):
    """Light cleaning that KEEPS ى and ة: removes diacritics + tatweel, unifies alef."""
    text = _DIACRITICS.sub("", text)
    return re.sub("[أإآٱ]", "ا", text)


def arabic_tokens(raw_text):
    """Pre-normalized Arabic words of a text (digits / latin / punctuation dropped)."""
    return [t for t in tokenize(pre_normalize(raw_text))
            if len(t) >= MIN_LEN and _ARABIC_WORD.fullmatch(t)]


def make_vocab(all_counts):
    """Counter of ALL corpus words (stop words included); every word is also counted
    without its definite article: 'المستخدم' also counts for 'مستخدم'."""
    vocab = Counter(all_counts)
    for word, c in all_counts.items():
        for p in PREFIXES:
            if word.startswith(p) and len(word) - len(p) >= 3:
                vocab[word[len(p):]] += c
                break
    return vocab


def remove_al_and_prefix(word, vocab=None):
    """Removes prefixes and suffixes. vocab = make_vocab(...) (strongly recommended):
    a cut is only made if the remaining stem really exists in the corpus."""
    vocab = vocab or {}
    w = word

    # 1) prefixes (ال and the conjunction/preposition + ال)
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break

    # 2) suffixes: pronouns, then plural/dual, then nisba
    groups = [PRONOUN_SUFFIXES, PLURAL_SUFFIXES] + ([NISBA_SUFFIXES] if STRIP_NISBA else [])
    for group in groups:
        for suf in group:
            if not w.endswith(suf) or len(w) - len(suf) < 3:
                continue
            stem = w[:-len(suf)]
            if vocab:
                # candidate forms: the stem, and for ات also the singular with ة
                # (شركات -> شركة, خدمات -> خدمة, معلومات -> معلومة)
                cands = [stem] + ([stem + "ة"] if suf == "ات" else [])
                cands = [c for c in cands if vocab.get(c, 0) > 0]
                if not cands:
                    continue
                best = max(cands, key=lambda c: vocab[c])
                if suf in ("ه", "ك") and vocab[best] <= vocab.get(w, 0):
                    continue  # one-letter pronoun: only if the stem is more frequent
                if suf == "ي" and len(stem) < 4:
                    continue  # short words ending in ي are left alone
            else:  # without vocab: only the safe pronoun suffixes
                if group is not PRONOUN_SUFFIXES or len(suf) == 1:
                    continue
                best = stem
            w = best
            break

    # 3) single-letter prefix (و ف ب ك ل): only if the rest is a MORE frequent word
    if vocab and len(w) >= 4 and w[0] in "وفبكل" and vocab.get(w[1:], 0) > vocab.get(w, 0):
        w = w[1:]
    return w