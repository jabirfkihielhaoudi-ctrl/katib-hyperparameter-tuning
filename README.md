# Hyperparameter Tuning with Kubeflow Katib

## Description
Ce projet automatise l'optimisation des hyperparamètres d'un modèle Random Forest avec Kubeflow Katib, en utilisant GitHub Actions et un cluster Kubernetes temporaire.

## Technologies
- Python et Scikit-learn
- Random Forest
- Kubeflow Katib v0.19.0
- Kubernetes (Kind)
- Docker
- PostgreSQL
- GitHub Actions

## Dataset
Le dataset Iris contient 150 observations réparties en trois classes.

## Méthodologie
L'algorithme Random Search teste huit configurations d'hyperparamètres avec pour objectif de maximiser l'accuracy de validation.

## Résultats
- Essais réussis : 8/8
- Meilleure accuracy : 91,11 %
- Accuracy moyenne : 90,28 %
- n_estimators : 75
- max_depth : 4
- min_samples_split : 9

## Exécution
Accéder à Actions > Katib Experiment > Run workflow. Le cluster est créé automatiquement sans installation locale de Kubernetes.

## Limites
Les résultats correspondent au jeu de validation. Une évaluation sur un jeu de test indépendant est nécessaire pour confirmer la généralisation du modèle.

## Dashboard des résultats

![Kubeflow Katib Dashboard](dashboard.png)
