# Interface globale du mini-projet NLP : quatre représentations, quatre corpus.
# Lancer depuis le dossier du projet : python -m streamlit run interface.py

from pathlib import Path
from collections import Counter
from io import BytesIO
import json
import re
import sys
import pickle
import unicodedata
import zipfile

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
METHODES = {
    "Bag of Words": ["Gestion des entreprises", "Économie"],
    "TF-IDF": ["Arts", "Histoire"],
    "Word2Vec": ["Science-fiction", "Littérature"],
    "Character N-grams": ["Psychologie", "Science"],
}
THEMES = {
    "ادارة الأعمال": "Gestion des entreprises", "إدارة الأعمال": "Gestion des entreprises",
    "اقتصاد": "Économie", "theme1": "Gestion des entreprises", "theme2": "Économie",
    "histoire": "Histoire", "arts": "Arts",
    "science_fiction": "Science-fiction", "khayal_ilmi": "Science-fiction",
    "litterature": "Littérature", "adab": "Littérature",
    "psychology": "Psychologie", "science": "Science",
}
METRIQUES = ["Accuracy", "Precision", "Recall", "F1-score"]
CLASSIFIEURS = ["SVM", "KNN", "Decision Tree", "Random Forest", "Logistic Regression"]
COULEURS = ["#6d9b95", "#94b4d0", "#b6a4cf", "#e2b792", "#8dbca4"]

st.set_page_config(page_title="ClassiLivre — NLP", page_icon="📚", layout="wide")


# 1. FONCTIONS COMMUNES ------------------------------------------------------
def nom_theme(theme):
    return THEMES.get(str(theme).strip(), str(theme).strip())


def cle(text):
    text = unicodedata.normalize("NFKD", str(text).lower())
    return re.sub(r"[^a-z0-9]", "", text)


def nom_classifieur(nom):
    noms = {
        "svm": "SVM", "linearsvc": "SVM", "svc": "SVM", "knn": "KNN",
        "decisiontree": "Decision Tree", "arbrededecision": "Decision Tree", "randomforest": "Random Forest",
        "foretaleatoire": "Random Forest", "logisticregression": "Logistic Regression",
        "regressionlogistique": "Logistic Regression",
    }
    return noms.get(cle(nom), str(nom))


def premier_fichier(*chemins):
    return next((ROOT / p for p in chemins if (ROOT / p).is_file()), None)


def lire_csv(chemin):
    return pd.read_csv(chemin, encoding="utf-8-sig")


def lire_txt(chemin):
    return chemin.read_text(encoding="utf-8-sig", errors="replace")


def extraire_texte(fichier):
    donnees = fichier.getvalue()
    extension = Path(fichier.name).suffix.lower()
    if extension == ".txt":
        return donnees.decode("utf-8-sig", errors="replace")
    if extension == ".pdf":
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            from pypdf import PdfReader
        pdf = PdfReader(BytesIO(donnees))
        if pdf.is_encrypted:
            raise ValueError("Le PDF est protégé. Utilisez une copie non chiffrée.")
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if extension == ".epub":
        from bs4 import BeautifulSoup
        morceaux = []
        with zipfile.ZipFile(BytesIO(donnees)) as z:
            for nom in sorted(z.namelist()):
                if nom.lower().endswith((".xhtml", ".html", ".htm")):
                    soup = BeautifulSoup(z.read(nom), "html.parser")
                    for balise in soup(["script", "style"]):
                        balise.decompose()
                    morceaux.append(soup.get_text(" ", strip=True))
        return "\n".join(morceaux)
    raise ValueError("Format non pris en charge.")


def ajouter_livre(livres, methode, theme, titre, texte="", source=""):
    livres.append({"Méthode": methode, "Thème": nom_theme(theme),
                   "Livre": str(titre), "Texte": texte[:20000] if isinstance(texte, str) else "",
                   "Source": source})


def source_livre(titre):
    m = re.search(r"(?<!\d)(\d{8})(?!\d)", str(titre))
    return "https://www.safahat.org/books/" + m.group(1) + "/" if m else ""


# 2. CONSULTATION DES QUATRE CORPUS -------------------------------------------
# Lire les identifiants du journal de collecte du notebook Word2Vec.
# On affiche cet inventaire si le corpus texte n'est pas dans le dépôt.
def inventaire_w2v():
    ids = {"science_fiction": [], "litterature": []}
    notebook = ROOT / "etudiant3_word2vec.ipynb"
    if notebook.exists():
        try:
            for cellule in json.loads(lire_txt(notebook))["cells"]:
                for sortie in cellule.get("outputs", []):
                    texte = sortie.get("text", "")
                    texte = "".join(texte) if isinstance(texte, list) else texte
                    for theme, identifiant in re.findall(
                        r"data[/\\]raw[/\\](science_fiction|litterature)[/\\](\d+)\.epub", texte
                    ):
                        if identifiant not in ids[theme]:
                            ids[theme].append(identifiant)
        except (ValueError, OSError, KeyError):
            pass
    return ids


@st.cache_data(show_spinner="Chargement des corpus…")
def charger_corpus():
    livres, alertes = [], []
    # Étudiant 1 : corpus nettoyé, un livre par ligne.
    try:
        df = lire_csv(ROOT / "student1/corpus_clean.csv")
        for _, r in df.iterrows():
            ajouter_livre(livres, "Bag of Words", r["theme"], r["title"], r["text"])
    except Exception:
        for dossier in ["theme1", "theme2"]:
            for p in sorted((ROOT / "student1/corpus" / dossier).glob("*.txt")):
                ajouter_livre(livres, "Bag of Words", dossier, p.stem, lire_txt(p))

    # Étudiant 2 : corpus.csv à la racine.
    try:
        df = lire_csv(ROOT / "corpus.csv")
        for _, r in df.iterrows():
            ajouter_livre(livres, "TF-IDF", r["theme"], r["livre"], r["texte"],
                          source_livre(r["livre"]))
    except Exception:
        for theme in ["arts", "histoire"]:
            for p in sorted((ROOT / "corpus/txt" / theme).glob("*.txt")):
                ajouter_livre(livres, "TF-IDF", theme, p.stem, lire_txt(p), source_livre(p.stem))

    # Étudiant 3 : textes exportés par le notebook (les chemins peuvent être
    # à la racine ou dans le dossier etudiant3). À défaut, inventaire documenté.
    for theme, ids in inventaire_w2v().items():
        alias = "adab" if theme == "litterature" else "khayal_ilmi"
        dossiers = [ROOT / "data/clean" / theme, ROOT / "etudiant3/data/clean" / theme,
                    ROOT / "student3/data/clean" / theme, ROOT / "etudiant3/corpus" / alias,
                    ROOT / "student3/corpus" / alias, ROOT / "corpus" / alias]
        fichiers = {}
        for dossier in dossiers:
            for p in sorted(dossier.glob("*.txt")):
                fichiers.setdefault(p.stem, p)
        if fichiers:
            for identifiant, p in fichiers.items():
                ajouter_livre(livres, "Word2Vec", theme, identifiant, lire_txt(p),
                              source_livre(identifiant))
        else:
            for identifiant in ids:
                ajouter_livre(livres, "Word2Vec", theme, identifiant, "", source_livre(identifiant))
            alertes.append("Word2Vec : inventaire issu du notebook ; textes locaux manquants pour " + nom_theme(theme) + ".")

    # Étudiant 4 : lecture des deux corpus TXT, comme dans app.py.
    for theme in ["psychology", "science"]:
        for p in sorted((ROOT / "student4/corpus" / theme / "txt").glob("*.txt")):
            texte = lire_txt(p)
            resultat = re.search(r"^TITRE DU LIVRE\s*:\s*(.*)$", texte, flags=re.MULTILINE)
            titre = resultat.group(1).strip() if resultat else p.stem
            contenu = texte.split("CONTENU DU LIVRE", 1)[-1].strip()
            ajouter_livre(livres, "Character N-grams", theme, titre, contenu, source_livre(p.stem))

    df = pd.DataFrame(livres, columns=["Méthode", "Thème", "Livre", "Texte", "Source"])
    for methode in METHODES:
        if not (df["Méthode"] == methode).any():
            alertes.append(methode + " : corpus introuvable.")
    return df, alertes


# 3. RÉSULTATS EXISTANTS ----------------------------------------------------
# Moyennes observées dans le tableau de etudiant3_word2vec.ipynb (5 plis).
# Utilisées seulement si les CSV W2V exportés ne sont pas disponibles.
W2V_NOTEBOOK = [
    ("CBOW", "Decision Tree", .8225, .7703, .7928, .7749),
    ("CBOW", "KNN", .8329, .7831, .8087, .7891),
    ("CBOW", "Logistic Regression", .7956, .7605, .6667, .6677),
    ("CBOW", "Random Forest", .8511, .8134, .8252, .8110),
    ("CBOW", "SVM", .8074, .7708, .7122, .7122),
    ("Skip-gram", "Decision Tree", .8339, .7887, .7826, .7809),
    ("Skip-gram", "KNN", .8677, .8402, .8236, .8240),
    ("Skip-gram", "Logistic Regression", .8500, .8327, .7462, .7659),
    ("Skip-gram", "Random Forest", .8825, .8546, .8473, .8438),
    ("Skip-gram", "SVM", .8745, .8551, .8111, .8189),
]


def harmoniser_resultats(df, methode, protocole, source):
    # Chaque étudiant a nommé ses colonnes différemment.
    aliases = {
        "modele": "Classifieur", "model": "Classifieur", "classifieur": "Classifieur",
        "accuracy": "Accuracy", "precision": "Precision", "precisionmacro": "Precision",
        "recall": "Recall", "rappel": "Recall", "rappelmacro": "Recall",
        "f1": "F1-score", "f1score": "F1-score", "f1scoremacro": "F1-score",
        "representation": "Variante",
    }
    df = df.rename(columns={c: aliases.get(cle(c), c) for c in df.columns}).copy()
    if "Variante" not in df:
        df["Variante"] = methode
    for col in METRIQUES:
        # Le résumé W2V peut contenir une moyenne suivie de "± écart-type".
        df[col] = pd.to_numeric(df[col].astype(str).str.split("±").str[0].str.strip(),
                                errors="coerce")
    df["Classifieur"] = df["Classifieur"].map(nom_classifieur)
    df = df.groupby(["Variante", "Classifieur"], as_index=False)[METRIQUES].mean()
    df["Méthode"] = methode
    df["Protocole"] = protocole
    df["Source"] = source
    return df


@st.cache_data(show_spinner=False)
def charger_resultats():
    tables, erreurs = [], []
    fichiers = [
        ("Bag of Words", "student1/results/count_results.csv", "CV groupée 5 plis, passages"),
        ("TF-IDF", "results/resultats.csv", "Test 80/20, livres"),
        ("Character N-grams", "student4/resultats_character_ngrams.csv", "Test 80/20, livres"),
    ]
    for methode, chemin, protocole in fichiers:
        try:
            tables.append(harmoniser_resultats(lire_csv(ROOT / chemin), methode, protocole, chemin))
        except Exception as e:
            erreurs.append(methode + " : " + str(e))
    chemins_w2v = []
    for dossier in ("results", "etudiant3/results", "student3/results"):
        chemins_w2v.extend([dossier + "/w2v_results_per_fold.csv", dossier + "/w2v_results_summary.csv"])
    p = premier_fichier(*chemins_w2v)
    try:
        if p is None:
            raise FileNotFoundError("CSV W2V absent")
        tables.append(harmoniser_resultats(lire_csv(p), "Word2Vec", "CV groupée 5 plis, passages",
                                           str(p.relative_to(ROOT))))
    except Exception:
        df = pd.DataFrame(W2V_NOTEBOOK, columns=["Variante", "Classifieur"] + METRIQUES)
        tables.append(harmoniser_resultats(df, "Word2Vec", "CV groupée 5 plis, passages",
                                           "Tableau enregistré dans etudiant3_word2vec.ipynb"))
    return pd.concat(tables, ignore_index=True), erreurs


# 4. PRÉTRAITEMENTS ET PRÉDICTIONS PAR REPRÉSENTATION -------------------------
def normaliser_light(texte):
    texte = unicodedata.normalize("NFKC", texte)
    texte = re.sub(r"[\u064B-\u065F\u0670]", "", texte)
    return texte.replace("ـ", "")


def tokens_tfidf(texte):
    from nltk.corpus import stopwords
    from tashaphyne.stemming import ArabicLightStemmer
    mots_vides = {normaliser_light(m) for m in stopwords.words("arabic")}
    tokens = re.findall(r"[\u0621-\u063A\u0641-\u064A]+", normaliser_light(texte))
    light = ArabicLightStemmer()
    resultat = []
    for mot in tokens:
        if len(mot) > 1 and mot not in mots_vides:
            light.light_stem(mot)
            stem = light.get_stem()
            if len(stem) > 1 and stem not in mots_vides:
                resultat.append(stem)
    return resultat


@st.cache_resource(show_spinner=False)
def charger_tfidf():
    dossier = ROOT / "models"
    if joblib.load(dossier / "methode.pkl") != "light":
        raise ValueError("La méthode TF-IDF sauvegardée n'est pas light.")
    return (joblib.load(dossier / "modeles.pkl"), joblib.load(dossier / "vocabulaire.pkl"),
            joblib.load(dossier / "idf.pkl"))


def vectoriser_tfidf(tokens, vocabulaire, idf):
    vecteur = np.zeros(len(vocabulaire))
    for mot, n in Counter(tokens).items():
        if mot in vocabulaire:
            vecteur[vocabulaire[mot]] = (n / len(tokens)) * idf[mot]
    return vecteur.reshape(1, -1)


def normaliser_w2v(texte):
    texte = unicodedata.normalize("NFKC", texte)
    texte = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", texte)
    texte = texte.replace("ـ", "")
    texte = re.sub(r"[إأآٱ]", "ا", texte)
    return texte.replace("ى", "ي").replace("ة", "ه")


def tokens_w2v(texte, methode):
    from nltk.corpus import stopwords
    from nltk.stem import SnowballStemmer, ISRIStemmer, ARLSTem
    mots_vides = {normaliser_w2v(m) for m in stopwords.words("arabic")}
    tokens = [t for t in re.findall(r"[\u0621-\u064A]+", normaliser_w2v(texte))
              if len(t) > 1 and t not in mots_vides]
    if methode != "aucune":
        raciniseurs = {"snowball": SnowballStemmer("arabic").stem,
                       "isri": ISRIStemmer().stem, "arlstem": ARLSTem().stem}
        tokens = [raciniseurs[methode](t) for t in tokens]
    return [t for t in tokens if len(t) > 1 and t not in mots_vides]


@st.cache_resource(show_spinner=False)
def charger_w2v():
    for dossier in [ROOT / "etudiant3/models", ROOT / "student3/models", ROOT / "models"]:
        if all((dossier / f).is_file() for f in
               ["word2vec.model", "classifieurs_w2v.pkl", "meta_w2v.pkl"]):
            from gensim.models import Word2Vec
            return (joblib.load(dossier / "classifieurs_w2v.pkl"),
                    Word2Vec.load(str(dossier / "word2vec.model")),
                    joblib.load(dossier / "meta_w2v.pkl"))
    raise FileNotFoundError("Word2Vec : il manque word2vec.model, classifieurs_w2v.pkl et meta_w2v.pkl. "
                            "Copiez les exports de l'étudiant 3 dans student3/models/ (ou models/).")


def tokens_ngrams(texte):
    # Normalisation exacte utilisée dans app.py et le notebook de l'étudiant 4.
    texte = re.sub(r"[\u064B-\u065F\u0670]", "", texte).replace("ـ", "")
    texte = re.sub(r"[أإآٱ]", "ا", texte).replace("ى", "ي")
    texte = re.sub(r"[^\u0621-\u064A\s]", " ", texte)
    return re.findall(r"[\u0621-\u064A]+", texte)


def extraire_ngrams(tokens):
    frequences = Counter()
    for mot in tokens:
        for n in (2, 3, 4):
            for i in range(len(mot) - n + 1):
                frequences[str(n) + ":" + mot[i:i+n]] += 1
    return frequences


@st.cache_resource(show_spinner=False)
def charger_ngrams():
    with open(ROOT / "student4/modeles_character_ngrams.pkl", "rb") as fichier:
        elements = pickle.load(fichier)
    return elements["modeles"], elements["vectoriseur"], elements["vocabulaire"]


def modules_bow():
    # Réutiliser les scripts du groupe sans les réécrire.
    scripts = str(ROOT / "student1/scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import arabic_affixes
    import preprocess
    import evaluate_count
    return arabic_affixes, preprocess, evaluate_count


@st.cache_resource(show_spinner=False)
def reference_bow():
    affixes, _, _ = modules_bow()
    comptes = Counter()
    for dossier in ("theme1", "theme2"):
        for p in (ROOT / "student1/corpus" / dossier).glob("*.txt"):
            comptes.update(affixes.arabic_tokens(lire_txt(p)))
    if not comptes:
        raise FileNotFoundError("Les TXT bruts de student1/corpus/theme1 et theme2 sont nécessaires.")
    return affixes.clean_mapping(comptes), affixes.make_vocab(comptes)


@st.cache_resource(show_spinner=False)
def charger_bow(nom):
    # Le dépôt ne contient pas de classifieur BoW exporté :
    # on entraîne une seule fois le classifieur demandé sur les passages existants.
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    _, _, evaluation = modules_bow()
    alias = next(k for k in evaluation.MODELS if nom_classifieur(k) == nom)
    modele, _ = evaluation.MODELS[alias]
    pipeline = Pipeline([("vec", evaluation.new_vectorizer()), ("clf", clone(modele))])
    p = ROOT / "student1/results/count_best_params.json"
    if p.exists():
        params = json.loads(p.read_text(encoding="utf-8")).get(alias, [])
        if params:
            choix = Counter(json.dumps(x, sort_keys=True) for x in params).most_common(1)[0][0]
            pipeline.set_params(**json.loads(choix))
    df = lire_csv(ROOT / "student1/corpus_chunks.csv")
    pipeline.fit(df["text"].fillna(""), df["theme"].astype(str))
    return pipeline


def trouver_modele(modeles, nom):
    for k, modele in modeles.items():
        if nom_classifieur(k) == nom:
            return modele
    raise ValueError("Classifieur non sauvegardé : " + nom)


def predire(texte, methode, classifieur):
    if methode == "TF-IDF":
        modeles, vocabulaire, idf = charger_tfidf()
        tokens = tokens_tfidf(texte)
        connus = sum(m in vocabulaire for m in tokens)
        X = vectoriser_tfidf(tokens, vocabulaire, idf)
        if not tokens or not np.any(X):
            raise ValueError("Aucun signal TF-IDF exploitable.")
        prediction = trouver_modele(modeles, classifieur).predict(X)[0]
        return prediction, tokens, 1 - connus / len(tokens), "tokens", ""

    if methode == "Word2Vec":
        modeles, w2v, meta = charger_w2v()
        tokens = tokens_w2v(texte, meta["pretraitement"])
        connus = [w2v.wv[t] for t in tokens if t in w2v.wv]
        if not connus:
            raise ValueError("Aucun mot dans le vocabulaire Word2Vec.")
        X = np.mean(connus, axis=0).reshape(1, -1)
        if not np.any(X):
            raise ValueError("Le vecteur Word2Vec est nul.")
        prediction = trouver_modele(modeles, classifieur).predict(X)[0]
        return prediction, tokens, 1 - len(connus) / len(tokens), "tokens", ""

    if methode == "Character N-grams":
        modeles, vectoriseur, vocabulaire = charger_ngrams()
        tokens = tokens_ngrams(texte)
        frequences = extraire_ngrams(tokens)
        filtres = {g: n for g, n in frequences.items() if g in vocabulaire}
        X = vectoriseur.transform([filtres]).tocsr()
        X.indices = X.indices.astype("int32")
        X.indptr = X.indptr.astype("int32")
        if not X.nnz:
            raise ValueError("Aucun n-gramme connu.")
        prediction = trouver_modele(modeles, classifieur).predict(X)[0]
        oov = 1 - sum(filtres.values()) / sum(frequences.values())
        return prediction, tokens, oov, "n-grammes", ""

    # Bag of Words : segmentation basée sur le vocabulaire du corpus de référence.
    affixes, pretraitement, _ = modules_bow()
    mapping, vocab = reference_bow()
    tokens = []
    for mot in affixes.arabic_tokens(texte):
        if mot in mapping:
            forme = mapping[mot]
        else:
            forme = affixes.normalize_arabic(
                affixes.remove_al_and_prefix(mot, vocab), level="light")
            if affixes.is_stopword(mot) or affixes.is_stopword(forme):
                forme = None
        if forme and len(forme) >= 2:
            tokens.append(forme)
    if not tokens:
        raise ValueError("Aucun token après le prétraitement.")
    pipeline = charger_bow(classifieur)
    passages = [" ".join(t) for t in pretraitement.make_chunks(tokens)]
    vec = pipeline.named_steps["vec"]
    X = vec.transform(passages)
    utiles = np.asarray(X.getnnz(axis=1)).ravel() > 0
    if not utiles.any():
        raise ValueError("Aucun passage avec un vocabulaire connu.")
    analyser = vec.build_analyzer()
    termes = [t for passage in passages for t in analyser(passage)]
    oov = 1 - sum(t in vec.vocabulary_ for t in termes) / len(termes) if termes else 1
    predictions = pipeline.named_steps["clf"].predict(X[utiles])
    votes = Counter(predictions).most_common()
    if len(votes) > 1 and votes[0][1] == votes[1][1]:
        raise ValueError("Votes des passages à égalité : prédiction indéterminée.")
    theme, nombre = votes[0]
    return theme, tokens, oov, "tokens", f"{nombre}/{len(predictions)} passages exploitables votent pour ce thème."


# 5. INTERFACE STREAMLIT -----------------------------------------------------
def interface():
    st.markdown("""
    <style>
    .stApp {background: #f6f8f7; color: #263c39;}
    [data-testid="stHeader"] {background: #f6f8f7;}
    .block-container {max-width: 1220px; padding-top: 2.3rem; padding-bottom: 3rem;}
    h1, h2, h3 {color: #264d47 !important;}
    [data-testid="stMetric"] {background: #ffffff; border: 1px solid #d8e5e0;
      padding: 17px; border-radius: 12px;}
    [data-testid="stMetric"] * {color: #264d47 !important;}
    .stButton > button {background: #34766f; color: #fff; border: none;
      border-radius: 8px; font-weight: 600;}
    .stButton > button:hover {background:#245b55; color:#fff;}
    .stTextArea textarea {text-align:right; direction:rtl;}
    </style>
    """, unsafe_allow_html=True)

    st.title("📚 ClassiLivre")
    st.subheader("Classification thématique des livres arabes")
    st.caption("تصنيف الكتب العربية ")
    df, alertes = charger_corpus()
    resultats, erreurs = charger_resultats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Livres recensés", len(df))
    c2.metric("Textes accessibles", int(df["Texte"].str.strip().ne("").sum()))
    c3.metric("Thèmes étudiés", 8)
    c4.metric("Représentations", len(METHODES))

    corpus, evaluation, prediction = st.tabs(["Consulter les corpus", "Visualiser les résultats",
                                             "Prédire un livre"])

    with corpus:
        st.header("Corpus collectif")
        if alertes:
            with st.expander("Disponibilité des corpus"):
                for message in alertes:
                    st.warning(message)
        if not df.empty:
            gauche, droite = st.columns(2)
            methode = gauche.selectbox("Représentation", ["Toutes"] + list(METHODES), key="corpus_methode")
            sous = df if methode == "Toutes" else df[df["Méthode"] == methode]
            themes = ["Tous"] + sorted(sous["Thème"].unique())
            theme = droite.selectbox("Thème", themes, key="corpus_theme")
            livres = sous if theme == "Tous" else sous[sous["Thème"] == theme]
            st.caption(f"{len(livres)} livres correspondent aux filtres.")
            distribution = livres.groupby("Thème").size().rename("Livres")
            if not distribution.empty:
                fig, ax = plt.subplots(figsize=(10, 3))
                distribution.plot.barh(ax=ax, color="#79afa3")
                ax.set_xlabel("Nombre de livres")
                ax.set_ylabel("")
                ax.grid(axis="x", alpha=.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            st.dataframe(livres[["Livre", "Thème", "Méthode", "Source"]], hide_index=True,
                         use_container_width=True)
            if not livres.empty:
                idx = st.selectbox("Consulter un livre", livres.index,
                                   format_func=lambda i: f"{livres.loc[i, 'Livre']} — {livres.loc[i, 'Thème']}")
                livre = livres.loc[idx]
                if livre["Texte"].strip():
                    st.text_area("Aperçu du contenu", livre["Texte"][:20000], height=300)
                else:
                    st.info("Ce livre est recensé, mais son texte n'est pas disponible localement.")
                if livre["Source"]:
                    st.markdown(f"[Consulter la source Safahat]({livre['Source']})")
        else:
            st.warning("Aucun corpus accessible.")

    with evaluation:
        st.header("Évaluation des cinq classifieurs")
        st.warning("Les corpus, les unités de test (livres ou passages) et les protocoles diffèrent. "
                   "Cette comparaison est descriptive, pas un classement scientifique des méthodes.")
        if erreurs:
            with st.expander("Résultats manquants"):
                for message in erreurs:
                    st.warning(message)
        if not resultats.empty:
            choix = st.multiselect("Représentations", list(METHODES), default=list(METHODES))
            selection = resultats[resultats["Méthode"].isin(choix)].copy()
            if selection.empty:
                st.info("Choisissez au moins une représentation disponible.")
            else:
                metrique = st.selectbox("Métrique à comparer", METRIQUES, index=3)
                selection["Représentation"] = selection.apply(
                    lambda r: "Word2Vec — " + r["Variante"] if r["Méthode"] == "Word2Vec"
                    else r["Méthode"], axis=1)
                tableau = selection.pivot_table(index="Représentation", columns="Classifieur",
                                                values=metrique)
                tableau = tableau.reindex(columns=CLASSIFIEURS)
                fig, ax = plt.subplots(figsize=(11, 4.3))
                sns.heatmap(tableau, annot=True, fmt=".1%", cmap="BuGn", vmin=0, vmax=1,
                            linewidths=2, cbar=False, ax=ax)
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.tick_params(axis="x", rotation=15)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(selection[["Représentation", "Classifieur"] + METRIQUES +
                                        ["Protocole", "Source"]].style.format(
                    {m: "{:.2%}" for m in METRIQUES}), hide_index=True, use_container_width=True)
                methode_detail = st.selectbox("Détail d'une représentation", tableau.index.tolist())
                detail = selection[selection["Représentation"] == methode_detail]
                detail = detail.sort_values(metrique)
                fig, ax = plt.subplots(figsize=(9, 3.7))
                ax.hlines(detail["Classifieur"], 0, detail[metrique], color="#a8cfc4", linewidth=3)
                ax.scatter(detail[metrique], detail["Classifieur"], color="#34766f", s=95)
                for i, score in enumerate(detail[metrique]):
                    ax.text(score + .02, i, f"{score:.1%}", va="center")
                ax.set_xlim(0, 1.15)
                ax.set_xlabel(metrique)
                ax.grid(axis="x", alpha=.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                if methode_detail == "TF-IDF":
                    with st.expander("Matrices de confusion TF-IDF"):
                        st.caption("Recalcul sur le découpage 80/20 du corpus actuel, sans réentraîner.")
                        if st.button("Afficher les matrices TF-IDF"):
                            try:
                                from sklearn.model_selection import train_test_split
                                from sklearn.metrics import confusion_matrix
                                brut = lire_csv(ROOT / "corpus.csv")
                                _, test = train_test_split(brut, test_size=.2,
                                                           random_state=42, stratify=brut["theme"])
                                modeles, vocabulaire, idf = charger_tfidf()
                                with st.spinner("Vectorisation des livres de test…"):
                                    X = np.vstack([vectoriser_tfidf(tokens_tfidf(t), vocabulaire, idf)
                                                   for t in test["texte"]])
                                fig, axes = plt.subplots(2, 3, figsize=(12, 7))
                                for ax, (nom, modele) in zip(axes.flat, modeles.items()):
                                    cm = confusion_matrix(test["theme"], modele.predict(X),
                                                          labels=["histoire", "arts"])
                                    sns.heatmap(cm, annot=True, fmt="d", cmap="BuGn", cbar=False,
                                                xticklabels=["Histoire", "Arts"],
                                                yticklabels=["Histoire", "Arts"], ax=ax)
                                    ax.set_title(nom_classifieur(nom))
                                    ax.set_xlabel("Prédite")
                                    ax.set_ylabel("Réelle")
                                for ax in list(axes.flat)[len(modeles):]:
                                    ax.axis("off")
                                fig.tight_layout()
                                st.pyplot(fig)
                                plt.close(fig)
                            except Exception as e:
                                st.error("Matrices non disponibles : " + str(e))

                if methode_detail == "Bag of Words":
                    chemins = sorted((ROOT / "student1/results").glob("count_confusion_*.csv"))
                    if chemins:
                        with st.expander("Matrices de confusion Bag of Words"):
                            fig, axes = plt.subplots(2, 3, figsize=(12, 7))
                            for ax, p in zip(axes.flat, chemins):
                                cm = pd.read_csv(p, index_col=0)
                                cm.index = [nom_theme(t) for t in cm.index]
                                cm.columns = [nom_theme(t) for t in cm.columns]
                                sns.heatmap(cm, annot=True, fmt="g", cmap="BuGn", cbar=False, ax=ax)
                                ax.set_title(nom_classifieur(p.stem.replace("count_confusion_", "")))
                                ax.set_xlabel("Prédite")
                                ax.set_ylabel("Réelle")
                            for ax in list(axes.flat)[len(chemins):]:
                                ax.axis("off")
                            fig.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)

    with prediction:
        st.header("Prédire le thème d'un nouveau livre")
        st.info("Sélectionnez la représentation et sa paire de thèmes : les modèles existants "
                "sont binaires, et non des classifieurs communs à huit classes.")
        methode = st.selectbox("Méthode et thèmes", list(METHODES), index=1,
                               format_func=lambda m: m + " — " + " / ".join(METHODES[m]))
        sous = resultats[resultats["Méthode"] == methode]
        if methode == "Word2Vec":
            sous = sous[sous["Variante"] == "Skip-gram"]
        disponibles = [n for n in CLASSIFIEURS if n in sous["Classifieur"].values]
        disponibles = disponibles or CLASSIFIEURS
        meilleur = (sous.sort_values("F1-score", ascending=False).iloc[0]["Classifieur"]
                    if not sous.empty else disponibles[0])
        index = disponibles.index(meilleur) if meilleur in disponibles else 0
        classifieur = st.selectbox("Classifieur", disponibles, index=index, key="clf_" + methode)
        st.caption("Le classifieur par défaut est celui ayant le meilleur F1-score dans cette représentation.")
        if methode == "Bag of Words":
            st.caption("Le classifieur choisi est entraîné une fois sur les passages existants, "
                       "avec les paramètres sauvegardés les plus fréquents. Prédiction par vote des passages.")
        if methode == "Word2Vec":
            st.caption("Utilise les éléments exportés par le notebook Word2Vec ; les résultats sont visibles même si les modèles manquent.")
        entree = st.radio("Type d'entrée", ["Fichier PDF / TXT / EPUB", "Texte arabe"], horizontal=True)
        fichier = None
        texte = ""
        if entree == "Fichier PDF / TXT / EPUB":
            fichier = st.file_uploader("Importer un livre", type=["pdf", "txt", "epub"])
        else:
            texte = st.text_area("Texte arabe à classifier", height=200)
        if st.button("Prédire le thème", type="primary"):
            if fichier is None and not texte.strip():
                st.warning("Importez un livre ou saisissez un texte.")
            else:
                try:
                    with st.spinner("Prétraitement et classification en cours…"):
                        if fichier is not None:
                            texte = extraire_texte(fichier)
                        if not re.search(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]", texte):
                            raise ValueError("Aucun texte arabe extractible. Pour un PDF scanné, utilisez un TXT ou EPUB.")
                        theme, tokens, oov, unite, detail = predire(texte, methode, classifieur)
                    st.success("Thème prédit : " + nom_theme(theme))
                    if detail:
                        st.write(detail)
                    a, b = st.columns(2)
                    a.metric("Tokens retenus", len(tokens))
                    b.metric("Taux OOV (" + unite + ")", f"{oov:.2%}")
                    st.caption("Le taux OOV mesure les unités absentes du vocabulaire, pas la confiance du modèle.")
                    with st.expander("Aperçu du texte prétraité"):
                        st.text_area("Tokens", " ".join(tokens[:500]), height=180)
                except Exception as e:
                    st.error("Prédiction impossible : " + str(e))
                    if isinstance(e, LookupError):
                        st.info("Installez la ressource NLTK : python -m nltk.downloader stopwords")


if __name__ == "__main__":
    interface()
