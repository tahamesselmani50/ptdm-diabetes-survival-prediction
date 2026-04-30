# 🩺 PTDM Predictor

**Prédiction du Diabète Post-Transplantation (PTDM)** — Application Streamlit

## Fonctionnalités

- **Vue d'ensemble** : Métriques de performance (PR-AUC, ROC-AUC, Recall, F2), courbes ROC et PR, matrice de confusion
- **Exploration (EDA)** : Distribution de la cible, valeurs manquantes, matrice de corrélation
- **Modélisation** : Résultats CV, optimisation du seuil, importance des variables
- **Prédiction** : Import CSV, prédiction en lot, description automatique du niveau de risque et export des résultats

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

## Données requises

Le modèle d'entraînement utilise `archive (1)/Survival_Predictions.csv`.
Dans l'application, chargez ensuite votre propre fichier CSV pour obtenir les prédictions.

## Format CSV attendu

Le fichier à prédire doit contenir les colonnes cliniques utilisées par le modèle. Si certaines colonnes manquent, l'application les complète automatiquement avec des valeurs manquantes avant la prédiction.

Vous pouvez télécharger un template depuis l'interface Streamlit.

## Pipeline ML

- Nettoyage automatique (leakage, normalisation, encodage)
- Split stratifié Train / Validation / Test
- Prétraitement : imputation + scaling + OneHotEncoding
- Sélection embedded (L1 LogisticRegression)
- Modèles : Logistic Regression, Random Forest
- Optimisation du seuil via F2-score sur validation
- Évaluation finale sur test
