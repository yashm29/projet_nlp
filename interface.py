
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import PyPDF2
import nltk
import re
import unicodedata
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from tashaphyne.stemming import ArabicLightStemmer

st.set_page_config(
    page_title="Classification des livres arabes",
    page_icon="📚",
    layout="wide"
)

# 1. Chargement des données

modeles = joblib.load('models/modeles.pkl')
vocabulaire = joblib.load('models/vocabulaire.pkl')
idf = joblib.load('models/idf.pkl')
methode = joblib.load('models/methode.pkl')

df = pd.read_csv('corpus.csv')
resultats = pd.read_csv('results/resultats.csv')

if methode != 'light':
    st.error("Méthode incompatible avec les modèles.")
    st.stop()

# 2. Prétraitement arabe

def normaliser(texte):
    texte = unicodedata.normalize('NFKC', texte)
    texte = re.sub(r'[\u064B-\u065F\u0670]', '', texte)
    texte = texte.replace('ـ', '')
    return texte


ExpReg = nltk.RegexpTokenizer(r'[\u0621-\u063A\u0641-\u064A]+')

stopwords = set(
    normaliser(mot)
    for mot in nltk.corpus.stopwords.words('arabic')
)

Light = ArabicLightStemmer()


def light_stemming(mot):
    Light.light_stem(mot)
    return Light.get_stem()


def preprocess(doc):
    tokens = ExpReg.tokenize(normaliser(doc))

    tokens = [
        token for token in tokens
        if token not in stopwords and len(token) > 1
    ]

    tokens = [light_stemming(token) for token in tokens]

    return [
        token for token in tokens
        if token not in stopwords and len(token) > 1
    ]


# 3. Extraction PDF

def extraire_texte(fichier):
    document = PyPDF2.PdfReader(fichier)
    texte = ""

    for page in document.pages:
        contenu = page.extract_text()
        if contenu:
            texte += contenu + '\n'

    return texte


# 4. Vectorisation TF-IDF

def tfidf_vectoriser(doc):
    vecteur = np.zeros(len(vocabulaire))
    compteur = Counter(doc)

    for mot in compteur:
        if mot in vocabulaire:
            tf = compteur[mot] / len(doc)
            indice = vocabulaire[mot]
            vecteur[indice] = tf * idf[mot]

    return vecteur


# 5. Présentation du projet

st.title("📚 Classification des livres arabes")
st.subheader("تصنيف الكتب العربية")
st.caption("ArabicLightStemmer • TF-IDF • 5 classifieurs")

col1, col2, col3 = st.columns(3)

col1.metric("Corpus", len(df))
col2.metric("Histoire — تاريخ", (df['theme'] == 'histoire').sum())
col3.metric("Arts — فنون", (df['theme'] == 'arts').sum())

st.divider()

# 6. Consultation du corpus

st.header("1. Consultation du corpus")
st.caption("Source : https://www.safahat.org")

theme = st.selectbox("Choisir un thème", ['Tous', 'histoire', 'arts'])

livres = df if theme == 'Tous' else df[df['theme'] == theme]

st.dataframe(livres[['livre', 'theme']], hide_index=True)

livre = st.selectbox("Choisir un livre", livres['livre'])

texte = livres.loc[livres['livre'] == livre, 'texte'].iloc[0]

with st.expander("Consulter le contenu du livre"):
    st.text_area("Texte original", texte[:20000], height=300)

st.divider()

# 7. Visualisation des résultats

st.header("2. Résultats des classifieurs")
st.caption("ArabicLightStemmer — 40 livres train / 10 livres test")

metriques = ['Accuracy', 'Precision', 'Recall', 'F1-score']
tableau = resultats.set_index('Modele')[metriques]

st.dataframe(tableau.style.format("{:.2%}"))

fig, ax = plt.subplots(figsize=(8, 3))

sns.heatmap(
    tableau,
    annot=True,
    fmt='.1%',
    cmap=sns.light_palette("#649687", as_cmap=True),
    vmin=0,
    vmax=1,
    linewidths=2,
    cbar=False,
    ax=ax
)

ax.set_xlabel("Métriques")
ax.set_ylabel("Classifieurs")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.divider()

# 8. Prédiction d'un nouveau livre

st.header("3. Prédiction d'un nouveau livre")

fichier = st.file_uploader("Importer un livre arabe", type=['pdf'])

nom_modele = st.selectbox(
    "Choisir un classifieur",
    list(modeles.keys()),
    index=list(modeles.keys()).index('Logistic Regression')
)

if fichier is not None and st.button("Prédire le thème"):

    try:
        with st.spinner("Analyse du livre en cours..."):
            texte = extraire_texte(fichier)
            tokens = preprocess(texte)
            vecteur = tfidf_vectoriser(tokens)

        if not tokens:
            st.error("Aucun texte arabe exploitable.")

        elif not np.any(vecteur):
            st.warning("Aucun signal TF-IDF exploitable.")

        else:
            prediction = modeles[nom_modele].predict(
                vecteur.reshape(1, -1)
            )[0]

            if prediction == 'histoire':
                st.success("Thème prédit : Histoire — تاريخ")
            else:
                st.success("Thème prédit : Arts — فنون")

            connus = [mot for mot in tokens if mot in vocabulaire]

            col1, col2 = st.columns(2)
            col1.metric("Nombre de tokens", len(tokens))
            col2.metric("Taux OOV", f"{1-len(connus)/len(tokens):.2%}")

            with st.expander("Consulter le texte prétraité"):
                st.text_area(
                    "Texte prétraité",
                    ' '.join(tokens[:500]),
                    height=200
                )

    except Exception as e:
        st.error(str(e))
