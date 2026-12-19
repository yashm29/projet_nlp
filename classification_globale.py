
from pathlib import Path
from collections import Counter
from functools import lru_cache
import hashlib
import re
import unicodedata
import zipfile

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models_globaux'
RESULTS = ROOT / 'results_globaux'
THEMES = ['Arts', 'Histoire', 'Économie', 'Gestion des entreprises',
          'Littérature', 'Science-fiction', 'Science', 'Psychologie']
METHODES = {'Bag of Words': 'bow', 'TF-IDF': 'tfidf',
            'Word2Vec': 'word2vec', 'Character N-grams': 'ngrams'}
SEED = 42

# 1. Collecte des textes bruts déjà présents dans le projet.
def fichiers_txt(dossier, theme, livres):
    for chemin in sorted(dossier.glob('*.txt')):
        texte = chemin.read_text(encoding='utf-8-sig', errors='replace')
        if 'CONTENU DU LIVRE' in texte:
            texte = texte.split('CONTENU DU LIVRE', 1)[1]
        livres.append({'livre': chemin.stem, 'theme': theme, 'texte': texte,
                       'source': str(chemin.relative_to(ROOT))})


def lire_epub(chemin):
    from bs4 import BeautifulSoup
    morceaux = []
    with zipfile.ZipFile(chemin) as z:
        for nom in sorted(z.namelist()):
            if nom.lower().endswith(('.html', '.htm', '.xhtml')):
                soup = BeautifulSoup(z.read(nom), 'html.parser')
                for balise in soup(['script', 'style']):
                    balise.decompose()
                morceaux.append(soup.get_text(' ', strip=True))
    return '\n'.join(morceaux)


def charger_corpus_global():
    livres = []
    for code, theme in [('theme1', 'Gestion des entreprises'), ('theme2', 'Économie')]:
        fichiers_txt(ROOT / 'student1/corpus' / code, theme, livres)
    for code, theme in [('arts', 'Arts'), ('histoire', 'Histoire')]:
        avant = len(livres)
        fichiers_txt(ROOT / 'corpus/txt' / code, theme, livres)
        if avant == len(livres) and (ROOT / 'corpus.csv').is_file():
            df = pd.read_csv(ROOT / 'corpus.csv', encoding='utf-8-sig')
            for _, r in df[df['theme'] == code].iterrows():
                livres.append({'livre': str(r['livre']), 'theme': theme, 'texte': r['texte'],
                               'source': 'corpus.csv'})
    for code, theme in [('psychology', 'Psychologie'), ('science', 'Science')]:
        fichiers_txt(ROOT / 'student4/corpus' / code / 'txt', theme, livres)
    for code, theme in [('litterature', 'Littérature'), ('science_fiction', 'Science-fiction')]:
        avant = len(livres)
        fichiers_txt(ROOT / 'student3/corpus_brut' / code, theme, livres)
        if avant == len(livres):
            # Le notebook Word2Vec télécharge les EPUB dans data/raw.
            for base in [ROOT, ROOT / 'student3', ROOT / 'etudiant3']:
                fichiers = sorted((base / 'data/raw' / code).glob('*.epub'))
                if fichiers:
                    for chemin in fichiers:
                        livres.append({'livre': chemin.stem, 'theme': theme,
                                       'texte': lire_epub(chemin), 'source': str(chemin.relative_to(ROOT))})
                    break
    df = pd.DataFrame(livres, columns=['livre', 'theme', 'texte', 'source'])
    df = df.dropna(subset=['texte']).copy()
    df['texte'] = df['texte'].astype(str)
    # Écarter les copies exactes et les mêmes identifiants de livre entre classes.
    df['empreinte'] = df['texte'].apply(lambda t: hashlib.sha256(' '.join(t.split()).encode()).hexdigest())
    def identifiant(r):
        x = re.search(r'(?<!\d)\d{8}(?!\d)', r['livre'])
        return x.group() if x else r['source'] + ':' + r['livre']
    df['id'] = df.apply(identifiant, axis=1) if len(df) else pd.Series(dtype=str)
    for colonne in ['id', 'empreinte']:
        ambigus = df.groupby(colonne)['theme'].nunique()
        ambigus = ambigus[ambigus > 1].index
        if len(ambigus):
            print('Doublons entre thèmes écartés :', len(ambigus))
        df = df[~df[colonne].isin(ambigus)].drop_duplicates(colonne)
    return df.reset_index(drop=True)


# 2. Prétraitement commun : normalisation, tokenisation, stopwords.
# On ne modifie pas les prétraitements des notebooks individuels.
def normaliser(texte):
    texte = unicodedata.normalize('NFKC', texte)
    texte = re.sub(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]', '', texte)
    texte = texte.replace('ـ', '')
    return re.sub(r'[أإآٱ]', 'ا', texte).replace('ى', 'ي')


@lru_cache(maxsize=1)
def mots_vides():
    from nltk.corpus import stopwords
    return {normaliser(mot) for mot in stopwords.words('arabic')}


def preprocess(texte):
    tokens = re.findall(r'[\u0621-\u063A\u0641-\u064A]+', normaliser(texte))
    stop = mots_vides()
    return [mot for mot in tokens if len(mot) > 1 and mot not in stop]


# 3. Représentations. Le TF-IDF global utilise la version sklearn standard.
# Le Word2Vec représente chaque livre par la moyenne de ses vecteurs de mots.
def vecteur_w2v(tokens, wv):
    compteur = Counter(tokens)
    total = 0
    vecteur = np.zeros(wv.vector_size, dtype=np.float32)
    for mot, n in compteur.items():
        if mot in wv:
            vecteur += n * wv[mot]
            total += n
    if total:
        vecteur /= total
    return vecteur


def construire_representation(methode, train):
    if methode == 'Word2Vec':
        from gensim.models import Word2Vec
        passages = [doc[i:i+500] for doc in train for i in range(0, len(doc), 500)]
        w2v = Word2Vec(sentences=passages, vector_size=100, window=5, min_count=2,
                       max_final_vocab=30000, sg=1, epochs=10, workers=1, seed=SEED)
        return w2v.wv
    if methode == 'TF-IDF':
        vec = TfidfVectorizer(max_features=8000, min_df=1, token_pattern=r'(?u)\b\w+\b')
    elif methode == 'Bag of Words':
        vec = CountVectorizer(max_features=8000, min_df=1, token_pattern=r'(?u)\b\w+\b')
    else:
        vec = CountVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=12000)
    vec.fit([' '.join(doc) for doc in train])
    return vec


def vectoriser(methode, documents, vec):
    if methode == 'Word2Vec':
        return np.array([vecteur_w2v(doc, vec) for doc in documents])
    X = vec.transform([' '.join(doc) for doc in documents])
    # Normalisation L2 des comptages pour limiter l'effet de la longueur des livres.
    return normalize(X, norm='l2') if methode != 'TF-IDF' else X


def classifieurs():
    return {'SVM': SVC(kernel='linear'), 'KNN': KNeighborsClassifier(n_neighbors=3),
            'Decision Tree': DecisionTreeClassifier(random_state=SEED),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=SEED),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=SEED)}


# 4. Entraîner les mêmes cinq classifieurs pour chacune des quatre méthodes.
def entrainer():
    df = charger_corpus_global()
    df['tokens'] = df['texte'].apply(preprocess)
    df = df[df['tokens'].apply(len) >= 100].reset_index(drop=True)
    effectifs = df['theme'].value_counts().reindex(THEMES, fill_value=0)
    print('\nLivres exploitables par thème :\n', effectifs)
    if (effectifs < 10).any():
        raise ValueError('Corpus incomplet. Il faut au moins 10 livres exploitables par thème pour le découpage, '
                         'et 25 pour respecter le sujet. Ajouter les textes manquants avant de continuer. '\
                         + str(effectifs[effectifs < 10].to_dict()))
    if (effectifs < 25).any():
        print('ATTENTION : moins de 25 livres pour certains thèmes après filtrage. Compléter le corpus pour le rendu.')
    # Un livre = une observation. Validation pour choisir le défaut ; test indépendant.
    indices = list(df.index)
    train_val, test = train_test_split(indices, test_size=.2, random_state=SEED, stratify=df['theme'])
    train, val = train_test_split(train_val, test_size=.25, random_state=SEED, stratify=df.loc[train_val, 'theme'])
    df['ensemble'] = 'train'
    df.loc[val, 'ensemble'] = 'validation'
    df.loc[test, 'ensemble'] = 'test'
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df[['livre', 'theme', 'source', 'ensemble']].to_csv(RESULTS / 'partition.csv', index=False, encoding='utf-8-sig')
    print('Train :', len(train), '| Validation :', len(val), '| Test :', len(test))
    lignes = []
    for methode, cle in METHODES.items():
        print('\nMéthode :', methode, flush=True)
        vec = construire_representation(methode, df.loc[train, 'tokens'].tolist())
        X_train = vectoriser(methode, df.loc[train, 'tokens'], vec)
        X_val = vectoriser(methode, df.loc[val, 'tokens'], vec)
        X_test = vectoriser(methode, df.loc[test, 'tokens'], vec)
        y_train, y_val, y_test = [df.loc[i, 'theme'] for i in (train, val, test)]
        modeles = classifieurs()
        scores = {}
        for nom, modele in modeles.items():
            modele.fit(X_train, y_train)
            scores[nom] = f1_score(y_val, modele.predict(X_val), average='macro', zero_division=0)
            y_pred = modele.predict(X_test)
            ligne = {'Méthode': methode, 'Classifieur': nom, 'F1 validation': scores[nom],
                     'Accuracy': accuracy_score(y_test, y_pred),
                     'Precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
                     'Recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
                     'F1-score': f1_score(y_test, y_pred, average='macro', zero_division=0)}
            lignes.append(ligne)
            cm = confusion_matrix(y_test, y_pred, labels=THEMES)
            pd.DataFrame(cm, index=THEMES, columns=THEMES).to_csv(RESULTS / f'{cle}_{nom}.csv', encoding='utf-8-sig')
            print(nom, ':', round(ligne['F1-score'], 4), flush=True)
        meilleur = max(scores, key=scores.get)
        joblib.dump({'vectoriseur': vec, 'modeles': modeles, 'meilleur': meilleur,
                     'classes': THEMES, 'methode': methode}, MODELS / (cle + '.pkl'), compress=3)
    pd.DataFrame(lignes).to_csv(RESULTS / 'resultats.csv', index=False, encoding='utf-8-sig')
    print('\nEntraînement global terminé. Les modèles et résultats individuels sont inchangés.')


# 5. Fonctions appelées par la nouvelle interface (pas de réentraînement).
def charger_modele(methode):
    p = MODELS / (METHODES[methode] + '.pkl')
    if not p.is_file():
        raise FileNotFoundError('Modèle global absent : lancer python classification_globale.py')
    data = joblib.load(p)
    if set(data['classes']) != set(THEMES) or any(set(m.classes_) != set(THEMES) for m in data['modeles'].values()):
        raise ValueError('Ce modèle ne couvre pas les huit thèmes.')
    return data


def predire_global(texte, methode, nom, data):
    tokens = preprocess(texte)
    if not tokens:
        raise ValueError('Aucun mot arabe exploitable.')
    vec = data['vectoriseur']
    X = vectoriser(methode, [tokens], vec)
    if not (X.nnz if hasattr(X, 'nnz') else np.any(X)):
        raise ValueError('Aucun signal connu du modèle : prédiction impossible.')
    if methode == 'Word2Vec':
        oov = sum(t not in vec for t in tokens) / len(tokens)
        unite = 'tokens'
    else:
        termes = vec.build_analyzer()(' '.join(tokens))
        oov = sum(t not in vec.vocabulary_ for t in termes) / max(1, len(termes))
        unite = 'n-grammes' if methode == 'Character N-grams' else 'tokens'
    theme = data['modeles'][nom].predict(X)[0]
    return theme, tokens, oov, unite


if __name__ == '__main__':
    entrainer()
