import time
time.sleep(20)

import argparse
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Hyperparamètres à optimiser
parser = argparse.ArgumentParser()

parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--max_depth", type=int, default=5)
parser.add_argument("--min_samples_split", type=int, default=2)

args = parser.parse_args()

# Chargement des données
X, y = load_iris(return_X_y=True)

# Division des données
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Création du modèle
model = RandomForestClassifier(
    n_estimators=args.n_estimators,
    max_depth=args.max_depth,
    min_samples_split=args.min_samples_split,
    random_state=42
)

# Entraînement
model.fit(X_train, y_train)

# Prédiction
y_pred = model.predict(X_val)

# Évaluation
accuracy = accuracy_score(y_val, y_pred)

# Métrique récupérée par Katib
print(f"accuracy={accuracy:.4f}", flush=True)
