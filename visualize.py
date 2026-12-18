import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Charger les résultats Katib
with open("results/trials.json") as f:
    trials = json.load(f)

with open("results/experiment.json") as f:
    experiment = json.load(f)

best_name = experiment["status"]["currentOptimalTrial"]["bestTrialName"]

# Préparer les données
rows = []

for trial in trials["items"]:

    metrics = trial.get("status", {}).get(
        "observation", {}
    ).get("metrics", [])

    if not metrics:
        continue

    parameters = {
        p["name"]: int(p["value"])
        for p in trial["spec"]["parameterAssignments"]
    }

    accuracy = next(
        float(m["latest"]) * 100
        for m in metrics
        if m["name"] == "accuracy"
    )

    rows.append({
        "trial": trial["metadata"]["name"],
        "date": trial["metadata"]["creationTimestamp"],
        "accuracy": accuracy,
        **parameters
    })

df = pd.DataFrame(rows)
df = df.sort_values(["date", "trial"]).reset_index(drop=True)

df["essai"] = df.index + 1

# Exporter les résultats sous forme de tableau
df.to_csv("results/trials.csv", index=False)

# Création du dashboard
plt.style.use("ggplot")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

fig.suptitle(
    "KUBEFLOW KATIB - RANDOM FOREST DASHBOARD",
    fontsize=20,
    fontweight="bold"
)

colors = [
    "#16A34A" if name == best_name else "#2563EB"
    for name in df["trial"]
]

# Graphique 1 : Accuracy par essai
axes[0, 0].bar(
    df["essai"], df["accuracy"], color=colors
)

axes[0, 0].set_title("Accuracy par essai")
axes[0, 0].set_xlabel("Essai")
axes[0, 0].set_ylabel("Accuracy (%)")
axes[0, 0].set_ylim(0, 105)

for i, value in enumerate(df["accuracy"]):
    axes[0, 0].text(
        i + 1, value + 1,
        f"{value:.2f}%",
        ha="center",
        fontsize=9
    )

# Graphiques 2, 3 et 4
parameters = [
    "n_estimators",
    "max_depth",
    "min_samples_split"
]

for ax, param in zip(
    [axes[0, 1], axes[1, 0], axes[1, 1]],
    parameters
):
    ax.scatter(
        df[param],
        df["accuracy"],
        c=colors,
        s=100
    )

    ax.set_title(f"Accuracy vs {param}")
    ax.set_xlabel(param)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(
        max(0, df["accuracy"].min() - 2),
        min(102, df["accuracy"].max() + 2)
    )

# Indicateurs principaux
fig.text(
    0.5, 0.93,
    f"Best accuracy: {df['accuracy'].max():.2f}%"
    f"   |   Average: {df['accuracy'].mean():.2f}%"
    f"   |   Trials with metrics: {len(df)}",
    ha="center",
    fontsize=12
)

plt.tight_layout(rect=[0, 0, 1, 0.90])

plt.savefig(
    "results/dashboard.png",
    dpi=200,
    bbox_inches="tight"
)

print("Dashboard generated successfully!")
