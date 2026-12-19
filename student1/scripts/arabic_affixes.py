# Removes prefixes and suffixes from arabic words.
# It has to run BEFORE normalize_arabic: after that step a final alef maqsura (ى)
# becomes ي, and a word like ملتقى would look like it ends with a nisba ي.
import re
from collections import Counter

from arabinlp import normalize_arabic, remove_stopwords, tokenize

MIN_LEN = 2
MIN_FREQ_STOP = 20  # only words at least this frequent are tested as stop words
STRIP_NISBA = True  # also cut the final ي / ية (اقتصادي -> اقتصاد)

PREFIXES = ["وال", "بال", "فال", "كال", "لل", "ال"]
PRONOUN_SUFFIXES = ["هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ني", "ه", "ك"]
PLURAL_SUFFIXES = ["ات", "ون", "ين", "ان", "وا"]
NISBA_SUFFIXES = ["ية", "ي"]

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
ARABIC_WORD = re.compile(r"[\u0621-\u064A\u0671]+")


def pre_normalize(text):
    # only diacritics, tatweel and alef variants. ى and ة are kept on purpose
    text = DIACRITICS.sub("", text)
    return re.sub("[أإآٱ]", "ا", text)


def arabic_tokens(text):
    tokens = tokenize(pre_normalize(text))
    return [t for t in tokens if len(t) >= MIN_LEN and ARABIC_WORD.fullmatch(t)]


def make_vocab(all_counts):
    # counts of every word in the corpus (stop words included).
    # each word is also counted without its "ال", so المستخدم counts for مستخدم too
    vocab = Counter(all_counts)
    for word, c in all_counts.items():
        for p in PREFIXES:
            if word.startswith(p) and len(word) - len(p) >= 3:
                vocab[word[len(p):]] += c
                break
    return vocab


def remove_al_and_prefix(word, vocab=None):
    # a suffix or a one letter prefix is only cut if what is left
    # is a word that really appears in the corpus (vocab)
    vocab = vocab or {}
    w = word

    # prefixes
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break

    # suffixes: pronouns, then plural, then nisba
    groups = [PRONOUN_SUFFIXES, PLURAL_SUFFIXES]
    if STRIP_NISBA:
        groups.append(NISBA_SUFFIXES)
    for group in groups:
        for suf in group:
            if not w.endswith(suf) or len(w) - len(suf) < 3:
                continue
            stem = w[:-len(suf)]
            if vocab:
                # for ات also try the singular with ة (شركات -> شركة)
                options = [stem]
                if suf == "ات":
                    options.append(stem + "ة")
                options = [o for o in options if vocab.get(o, 0) > 0]
                if not options:
                    continue
                best = max(options, key=lambda o: vocab[o])
                # ولكني: cutting only the ي gives ولكن, which is much more frequent than ولك
                if suf == "ني" and vocab.get(w[:-1], 0) >= vocab[best]:
                    continue
                # one letter pronouns: only if the stem is more frequent than the word
                if suf in ("ه", "ك") and vocab[best] <= vocab.get(w, 0):
                    continue
                # short words ending with ي are left alone
                if suf == "ي" and len(stem) < 4:
                    continue
            else:
                # no vocab: only the long pronoun suffixes
                if group is not PRONOUN_SUFFIXES or len(suf) == 1:
                    continue
                best = stem
            w = best
            break

    # one letter prefix (و ف ب ك ل): only if the rest is more frequent than the word
    if vocab and len(w) >= 4 and w[0] in "وفبكل" and vocab.get(w[1:], 0) > vocab.get(w, 0):
        w = w[1:]
    return w


def is_stopword(word):
    # remove_stopwords knows the original spelling (على, إلى, أن), but our words are already
    # changed (ى -> ي, أ -> ا), so the other spellings are tried too.
    # a leading و is also tested apart, because وما, ولم, ولكن are not in the lists
    forms = {word}
    if word.startswith("و") and len(word) >= 3:
        forms.add(word[1:])
    variants = set(forms)
    for f in forms:
        if f.endswith("ي"):
            variants.add(f[:-1] + "ى")
    for v in list(variants):
        if v.startswith("ا"):
            variants |= {hamza + v[1:] for hamza in ("أ", "إ", "آ")}
    return any(not remove_stopwords(v) for v in variants)


def stopword_set(all_counts):
    # only frequent words can be stop words, so only those are tested (much faster)
    return {w for w, c in all_counts.items() if c >= MIN_FREQ_STOP and is_stopword(w)}


def clean_mapping(all_counts):
    # gives for every different word its final form, or None if the word has to be dropped.
    # stop words are removed twice: on the original word (before the affixes are cut,
    # otherwise التي becomes تي and is not recognized) and on the final form
    vocab = make_vocab(all_counts)
    stop_before = stopword_set(all_counts)

    final = {}
    for w in all_counts:
        final[w] = normalize_arabic(remove_al_and_prefix(w, vocab), level="light")
    final_counts = Counter()
    for w, c in all_counts.items():
        final_counts[final[w]] += c
    stop_after = {f for f, c in final_counts.items() if c >= MIN_FREQ_STOP and is_stopword(f)}

    mapping = {}
    for w, f in final.items():
        drop = w in stop_before or f in stop_after or len(f) < MIN_LEN
        mapping[w] = None if drop else f
    return mapping