
import os
import re
import pickle
from collections import Counter

import streamlit as st
from nltk import ngrams

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ClassiLivre",
    page_icon="📚",
    layout="centered"
)

# ==========================================
# 2. DESIGN : BACKGROUND NOIR
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #080808;
    color: white;
}

.block-container {
    max-width: 750px;
    padding-top: 3rem;
}

h1, h2, h3, p, label {
    color: white !important;
}

.stButton > button {
    background-color: #6c3bd1;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    height: 45px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #8958ed;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. CHARGER LES MODELES
# ==========================================

@st.cache_resource
def charger_modeles():

    with open("student4/modeles_character_ngrams.pkl", "rb") as fichier:
        elements = pickle.load(fichier)

    return (
        elements["modeles"],
        elements["vectoriseur"],
        elements["vocabulaire"]
    )


# ==========================================
# 4. CHARGER LES LIVRES
# ==========================================

DOSSIERS = {
    "psychology": os.path.join("student4/corpus", "psychology", "txt"),
    "science": os.path.join("student4/corpus", "science", "txt")
}


def lire_livres():

    livres = []

    for theme, dossier in DOSSIERS.items():

        if not os.path.isdir(dossier):
            raise FileNotFoundError(
                "Dossier introuvable : " + dossier
            )

        for nom_fichier in os.listdir(dossier):

            if nom_fichier.endswith(".txt"):

                chemin = os.path.join(dossier, nom_fichier)

                with open(chemin, "r", encoding="utf-8") as fichier:
                    texte = fichier.read()

                resultat = re.search(
                    r"^TITRE DU LIVRE\s*:\s*(.*)$",
                    texte,
                    flags=re.MULTILINE
                )

                titre = (
                    resultat.group(1).strip()
                    if resultat
                    else nom_fichier
                )

                if "CONTENU DU LIVRE" in texte:
                    contenu = texte.split(
                        "CONTENU DU LIVRE", 1
                    )[1].strip()
                else:
                    contenu = texte.strip()

                livres.append({
                    "titre": titre,
                    "contenu": contenu,
                    "theme": theme,
                    "fichier": nom_fichier
                })

    return livres


# ==========================================
# 5. NORMALISATION ARABE
# ==========================================

def normaliser_arabe(texte):


    # Supprimer les diacritiques
    texte = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        texte
    )

    # Supprimer le tatweel
    texte = texte.replace("ـ", "")

    # Normaliser les lettres
    texte = re.sub(r"[أإآٱ]", "ا", texte)
    texte = texte.replace("ى", "ي")

    # Garder uniquement les lettres arabes
    texte = re.sub(
        r"[^\u0621-\u064A\s]",
        " ",
        texte
    )

    texte = re.sub(r"\s+", " ", texte)

    return texte.strip()


# ==========================================
# 6. TOKENISATION
# ==========================================

from nltk.tokenize import RegexpTokenizer

def tokeniser_arabe(texte):
    texte = normaliser_arabe(texte)

    ExpReg = RegexpTokenizer(r'[\u0621-\u064A]+')
    tokens = ExpReg.tokenize(texte)

    return tokens

# ==========================================
# 7. EXTRACTION DES CHARACTER N-GRAMS
# ==========================================

def extraire_ngrams_caracteres(tokens):

    frequences = Counter()

    for mot in tokens:

        for n in (2, 3, 4):

            if len(mot) >= n:

                for groupe in ngrams(mot, n):

                    gramme = "".join(groupe)

                    frequences[str(n) + ":" + gramme] += 1

    return dict(frequences)


# ==========================================
# 8. PREPARER LE LIVRE
# ==========================================

def preparer_livre(contenu, vectoriseur, vocabulaire):

    tokens = tokeniser_arabe(contenu)

    frequences = extraire_ngrams_caracteres(tokens)

    frequences_filtrees = {}

    for gramme, frequence in frequences.items():

        if gramme in vocabulaire:

            frequences_filtrees[gramme] = frequence

    X = vectoriseur.transform([frequences_filtrees])

    return X, len(tokens)


# ==========================================
# 9. INTERFACE PRINCIPALE
# ==========================================

st.markdown(
    "<h1 style='text-align:center;'>📚 ClassiLivre</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;color:#aaaaaa;'>"
    "Classification thématique des livres arabes"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

try:

    modeles, vectoriseur, vocabulaire = charger_modeles()

    livres = lire_livres()

except Exception as erreur:

    st.error(str(erreur))
    st.stop()


st.subheader("Informations du livre")

# Champ de saisie du titre
titre = st.text_input(
    "Entrer le titre du livre :",
    placeholder="اكتب عنوان الكتاب هنا"
)

# Choisir le classificateur
modele_choisi = st.selectbox(
    "Choisir le classificateur :",
    list(modeles.keys())
)

st.write("")

# Bouton de classification
if st.button("CLASSIFIER LE LIVRE"):

    if not titre.strip():

        st.warning("Veuillez entrer un titre.")

    else:

        correspondances = [
            livre for livre in livres
            if livre["titre"].strip() == titre.strip()
        ]

        if not correspondances:

            st.error(
                "Livre introuvable dans le corpus. "
                "Vérifiez le titre."
            )

        elif len(correspondances) > 1:

            st.warning(
                "Plusieurs livres possèdent ce titre. "
                "Veuillez utiliser un titre unique."
            )

        else:

            livre = correspondances[0]

            # Préparation du contenu
            X, nombre_tokens = preparer_livre(
                livre["contenu"],
                vectoriseur,
                vocabulaire
            )

            # Prédiction
            prediction = modeles[modele_choisi].predict(X)[0]

            st.divider()

            st.subheader("Résultat de classification")

            st.success(
                "Thème prédit : " + prediction
            )

            st.write("**Classificateur :**", modele_choisi)

            st.write("**Titre :**", livre["titre"])

            st.write("**Nombre de tokens :**", nombre_tokens)

            st.write(
                "**Thème réel :**",
                livre["theme"]
            )

st.divider()

st.caption(
    "Classification basée sur les Character N-grams (2, 3 et 4)."
)
