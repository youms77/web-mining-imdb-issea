[English version](README.en.md)

# Thèmes et sentiment des critiques de films IMDb

## Présentation

Ce projet de fouille de textes identifie les thèmes récurrents des critiques de films IMDb et prédit leur sentiment, favorable ou défavorable. Les thèmes sont extraits par factorisation matricielle non négative (NMF) et comparés à ceux des modèles LDA et BERTopic.

Un SVM linéaire calibré classe correctement 92,05 % des 9 915 critiques de test. Les résultats sont présentés dans une application Streamlit, qui analyse aussi une nouvelle critique et signale les cas incertains.

## Consultation

- [Ouvrir l'application](https://web-mining-imdb-issea.streamlit.app)

## Résultats principaux

- Classification du sentiment : le SVM linéaire calibré classe correctement 92,05 % des 9 915 critiques de test. Lorsque la probabilité estimée est comprise entre 0,28 et 0,72, l'application affiche « incertain ».
- Extraction des thèmes : le modèle NMF retenu comporte 8 thèmes. L'application permet de le comparer à LDA et à BERTopic.

Les résultats détaillés figurent dans `reports/metrics.json`.

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `app/` | Application Streamlit, 6 pages : Accueil, Analyse descriptive, Exploration des thèmes, Performances des modèles, Analyse d'une nouvelle critique, Méthodologie et limites (point d'entrée `app/app.py`) et ses dépendances légères `app/requirements.txt` |
| `src/` | Code : prétraitement, vectorisation, thèmes, modèles, évaluation |
| `models/deploy/` | SVM calibré, NMF et ressources WordNet embarquées, avec leurs notices de licence |
| `notebooks/` | Notebook du projet, sans les sorties |
| `reports/` | Mesures de performance (`metrics.json`) et figures |
| `livrables/` | Présentation du projet (PowerPoint) |
| `colab/` | Scripts du calcul BERTopic sur le corpus entier (Google Colab, BGE-M3), sans les résultats bruts |
| `tests/` | Tests `pytest`, dont ceux de l'application (`AppTest`) |
| `.streamlit/config.toml` | Thème de l'application |

Le corpus n'est pas inclus dans le dépôt ; la section « Données » indique où le télécharger.

## Exécution locale

Sous Windows, avec Python 3.12 (lanceur `py`), depuis la racine du dépôt :

```powershell
.\lancer_application.ps1
```

Au premier lancement, le script crée l'environnement `.venv` et installe les dépendances de `app/requirements.txt`. L'application s'ouvre ensuite à l'adresse http://localhost:8501.

## Installation complète et tests

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```
Les tests qui dépendent du corpus sont ignorés (`skipped`) en son absence. Le fichier `requirements-avance.txt` concerne uniquement BERTopic.

## Données

- Corpus : Kaggle, *IMDB Dataset of 50K Movie Reviews* (https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). À placer dans `data/raw/IMDB Dataset.csv` pour rejouer le notebook et les scripts de `src/`.
- Licence du corpus : non précisée par Kaggle. Le fichier `SOURCES.md` donne le détail des sources.
- L'application affiche une critique entière et 8 courts extraits (160 caractères au plus), listés dans `docs/extraits_application.md`.

## Notebook

Les sorties du notebook `notebooks/projet4_imdb.ipynb` ont été retirées, car elles reproduisaient des extraits de critiques. L'exécution du notebook avec le corpus les régénère.

## Déploiement sur Streamlit Community Cloud

1. Sur https://share.streamlit.io, se connecter et autoriser GitHub.
2. « Create app », puis « Yup, I have an app ».
3. Choisir ce dépôt, la branche, et le fichier principal `app/app.py`.
4. Dans « Advanced settings », choisir Python 3.12 (impossible à changer après coup sans supprimer l'application).
5. « Deploy ». Le fichier `app/requirements.txt` est lu en priorité sur celui de la racine.

- **Mise à jour :** tout envoi sur la branche déployée met l'application à jour.
- **Réveil :** sans visite pendant 12 heures, l'application se met en veille. Le bouton « Yes, get this app back up! » la relance.
- **Redémarrage :** « Manage app », menu à trois points, « Reboot app ».
- **Suppression :** « Manage app », menu à trois points, « Delete app ».

## Limites

- Le modèle a été entraîné sur des critiques complètes en anglais. Ses prédictions sont moins fiables pour une phrase isolée, un texte dans une autre langue, un avis neutre ou un propos sarcastique.
- La séparation entre entraînement et test est aléatoire et ne tient pas compte du film. La performance mesurée sur l'échantillon de test peut donc être légèrement surestimée.

## Auteur

YOUMBI BILLONG Joël, Club DataTech, ISSEA (Yaoundé).
