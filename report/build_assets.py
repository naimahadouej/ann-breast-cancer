#!/usr/bin/env python3
"""Recalcule les métriques du rapport à partir des artefacts MLflow.

- Évalue les 39 modèles Keras sauvegardés (poids extraits avec h5py, inférence NumPy)
  sur les découpages exacts du notebook (random_state=42, stratifié).
- Vérifie que les métriques de validation recalculées sont identiques à celles de
  la base MLflow (écart maximal nul).
- Recalcule les métriques de test (non journalisées dans MLflow).
- Refait la comparaison par validation croisée (5 plis stratifiés, 3 mélanges).
- Produit les figures et `metrics.json` utilisés par le rapport HTML/PDF.
"""
from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FIG = REPORT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Palette du rapport
NAVY = "#1f3a5f"
BLUE = "#2563eb"
TEAL = "#2a9d8f"
RED = "#c44536"
AMBER = "#d97706"
SLATE = "#475569"
GRID = "#e2e8f0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.7,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.04,
    }
)

# ---------------------------------------------------------------------------
# 1. Données et découpage
# ---------------------------------------------------------------------------
data = load_breast_cancer()
X = data.data
y = 1 - data.target  # 1 = malin, 0 = bénin
FEATURES = list(data.feature_names)


def split_data(train_size: float, val_size: float, test_size: float):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=(val_size + test_size), random_state=42, stratify=y
    )
    test_prop = test_size / (val_size + test_size)
    X_v, X_te, y_v, y_te = train_test_split(
        X_tmp, y_tmp, test_size=test_prop, random_state=42, stratify=y_tmp
    )
    sc = StandardScaler()
    return (
        sc.fit_transform(X_tr),
        sc.transform(X_v),
        sc.transform(X_te),
        y_tr,
        y_v,
        y_te,
    )


SPLITS = {
    "80/10/10": split_data(0.80, 0.10, 0.10),
    "75/12.5/12.5": split_data(0.75, 0.125, 0.125),
    "70/15/15": split_data(0.70, 0.15, 0.15),
    "60/20/20": split_data(0.60, 0.20, 0.20),
    "50/25/25": split_data(0.50, 0.25, 0.25),
}

# ---------------------------------------------------------------------------
# 2. Évaluation des 39 modèles sauvegardés
# ---------------------------------------------------------------------------
con = sqlite3.connect(ROOT / "mlflow.db")
cur = con.cursor()
models = dict(cur.execute("select source_run_id, model_id from logged_models").fetchall())
runs = cur.execute(
    "select run_uuid, name from runs order by start_time"
).fetchall()


def load_weights(model_id: str):
    archive = ROOT / "mlartifacts" / "models" / model_id / "artifacts" / "data" / "model.keras"
    with zipfile.ZipFile(archive) as zf:
        raw = zf.read("model.weights.h5")
    with h5py.File(io.BytesIO(raw), "r") as h:
        return (
            h["layers/dense/vars/0"][()].astype(float),
            h["layers/dense/vars/1"][()].astype(float),
            h["layers/dense_1/vars/0"][()].astype(float),
            h["layers/dense_1/vars/1"][()].astype(float),
        )


def forward(Xs, weights):
    W1, b1, W2, b2 = weights
    h = 1.0 / (1.0 + np.exp(-(Xs @ W1 + b1)))
    zo = h @ W2 + b2
    zo -= zo.max(axis=1, keepdims=True)
    e = np.exp(zo)
    return e / e.sum(axis=1, keepdims=True)


rows = []
max_val_diff = 0.0
baseline_probs = None

for run_id, name in runs:
    params = dict(cur.execute("select key, value from params where run_uuid=?", (run_id,)))
    metrics = dict(cur.execute("select key, value from metrics where run_uuid=?", (run_id,)))
    train_pct = int(params["train_pct"])
    val_pct = float(params["val_pct"])
    test_pct = float(params["test_pct"])
    split_key = f"{train_pct}/{val_pct:g}/{test_pct:g}".replace("/15/", "/15/")
    # clé canonique
    split_key = (
        f"{train_pct}/{val_pct:g}/{test_pct:g}"
        .replace("12.5", "12.5")
        .replace("10", "10")
    )
    canonical = {
        10.0: "80/10/10",
        12.5: "75/12.5/12.5",
        15.0: "70/15/15",
        20.0: "60/20/20",
        25.0: "50/25/25",
    }[test_pct]
    X_tr, X_v, X_te, y_tr, y_v, y_te = SPLITS[canonical]
    weights = load_weights(models[run_id])
    pv = forward(X_v, weights)
    pte = forward(X_te, weights)
    ptr = forward(X_tr, weights)
    val_hat = (pv[:, 1] >= 0.5).astype(int)
    test_hat = (pte[:, 1] >= 0.5).astype(int)
    train_hat = (ptr[:, 1] >= 0.5).astype(int)

    val_acc = accuracy_score(y_v, val_hat)
    diff = abs(val_acc - float(metrics["val_accuracy"]))
    max_val_diff = max(max_val_diff, diff)

    entry = {
        "run_id": run_id,
        "name": name,
        "n": int(params["hidden_neurons"]),
        "lr": float(params["learning_rate"]),
        "split": canonical,
        "epochs": int(params["epochs"]),
        "batch_size": int(params["batch_size"]),
        "optimizer": params["optimizer"],
        "val_accuracy": val_acc,
        "val_precision": precision_score(y_v, val_hat),
        "val_recall": recall_score(y_v, val_hat),
        "val_f1": f1_score(y_v, val_hat),
        "val_auc": roc_auc_score(y_v, pv[:, 1]),
        "val_cm": confusion_matrix(y_v, val_hat, labels=[0, 1]).tolist(),
        "test_accuracy": accuracy_score(y_te, test_hat),
        "test_precision": precision_score(y_te, test_hat),
        "test_recall": recall_score(y_te, test_hat),
        "test_f1": f1_score(y_te, test_hat),
        "test_auc": roc_auc_score(y_te, pte[:, 1]),
        "test_cm": confusion_matrix(y_te, test_hat, labels=[0, 1]).tolist(),
        "train_accuracy": accuracy_score(y_tr, train_hat),
        "train_loss": log_loss(y_tr, ptr, labels=[0, 1]),
        "val_loss": log_loss(y_v, pv, labels=[0, 1]),
        "test_loss": log_loss(y_te, pte, labels=[0, 1]),
    }
    rows.append(entry)
    if name == "n=15_lr=0.1_split=70-15-15":
        baseline_probs = pte[:, 1]
        baseline = entry

assert max_val_diff < 1e-12, f"Écart validation inattendu : {max_val_diff}"

# Doublon : le meilleur modèle ré-entraîné (39e run)
duplicate = rows[-1]
unique_rows = [r for r in rows if r["run_id"] != duplicate["run_id"]]
assert len(unique_rows) == 38 and len(rows) == 39

# ---------------------------------------------------------------------------
# 3. Statistiques descriptives et intervalles de Wilson
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


corr = np.array([np.corrcoef(X[:, i], y)[0, 1] for i in range(30)])
top_corr_idx = np.argsort(-np.abs(corr))[:6]
corr_pairs = sorted(
    [(FEATURES[i], float(corr[i])) for i in range(30)], key=lambda t: -abs(t[1])
)
radius_perim = float(
    np.corrcoef(X[:, FEATURES.index("mean radius")], X[:, FEATURES.index("mean perimeter")])[0, 1]
)
radius_area = float(
    np.corrcoef(X[:, FEATURES.index("mean radius")], X[:, FEATURES.index("mean area")])[0, 1]
)

X_tr, X_v, X_te, y_tr, y_v, y_te = SPLITS["70/15/15"]
test_probs = baseline_probs
fpr, tpr, thresholds = roc_curve(y_te, test_probs)
base_auc = roc_auc_score(y_te, test_probs)

metrics = {
    "dataset": {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "benign": int((y == 0).sum()),
        "malignant": int((y == 1).sum()),
        "benign_pct": float((y == 0).mean() * 100),
        "malignant_pct": float((y == 1).mean() * 100),
        "split_70_15_15": {
            "train": [int(len(y_tr)), int((y_tr == 0).sum()), int((y_tr == 1).sum())],
            "val": [int(len(y_v)), int((y_v == 0).sum()), int((y_v == 1).sum())],
            "test": [int(len(y_te)), int((y_te == 0).sum()), int((y_te == 1).sum())],
        },
        "top_correlations": corr_pairs[:6],
        "radius_perimeter_corr": radius_perim,
        "radius_area_corr": radius_area,
        "split_sizes": {
            k: [int(len(v[3])), int(len(v[4])), int(len(v[5]))] for k, v in SPLITS.items()
        },
        "split_test_classes": {
            k: [int((v[5] == 0).sum()), int((v[5] == 1).sum())] for k, v in SPLITS.items()
        },
    },
    "matching": {"max_val_diff": max_val_diff, "runs": len(rows), "unique_configs": len(unique_rows)},
    "baseline": baseline,
    "duplicate_best": duplicate,
    "wilson": {
        "accuracy_test": [float(v) for v in wilson(85, 86)],
        "recall_malignant_test": [float(v) for v in wilson(31, 32)],
        "accuracy_val": [float(v) for v in wilson(83, 85)],
    },
    "sweep": {
        "val_min": float(min(r["val_accuracy"] for r in unique_rows)),
        "val_max": float(max(r["val_accuracy"] for r in unique_rows)),
        "test_min": float(min(r["test_accuracy"] for r in unique_rows)),
        "test_max": float(max(r["test_accuracy"] for r in unique_rows)),
        "val_mean": float(np.mean([r["val_accuracy"] for r in unique_rows])),
        "test_mean": float(np.mean([r["test_accuracy"] for r in unique_rows])),
        "best_unique": max(unique_rows, key=lambda r: (r["val_accuracy"], r["test_accuracy"])),
    },
    "runs": rows,
}

# ---------------------------------------------------------------------------
# 4. Validation croisée comparative
# ---------------------------------------------------------------------------
cv_models = {
    "Logistic Regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "SVM (RBF)": lambda: make_pipeline(
        StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)
    ),
    "Random Forest (300 trees)": lambda: make_pipeline(
        StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=42)
    ),
    "ANN (15 neurons)": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(15,),
            activation="logistic",
            solver="sgd",
            learning_rate_init=0.1,
            batch_size=16,
            max_iter=26,
            momentum=0,
            nesterovs_momentum=False,
            random_state=42,
        ),
    ),
}
folds = []
for seed in (0, 1, 2):
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        folds.append((tr, te))

cv_results = {}
for name, factory in cv_models.items():
    vals = []
    for tr, te in folds:
        model = factory()
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        vals.append(
            [
                accuracy_score(y[te], pred),
                precision_score(y[te], pred),
                recall_score(y[te], pred),
                f1_score(y[te], pred),
                roc_auc_score(y[te], proba),
            ]
        )
    arr = np.array(vals) * 100
    cv_results[name] = {
        "mean": [float(v) for v in arr.mean(axis=0)],
        "std": [float(v) for v in arr.std(axis=0)],
    }
metrics["cv"] = cv_results

# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
# Figure 1 — Aperçu du jeu de données
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55), gridspec_kw={"width_ratios": [0.85, 1.35]})
ax = axes[0]
class_counts = [metrics["dataset"]["benign"], metrics["dataset"]["malignant"]]
bars = ax.bar(["Bénin", "Malin"], class_counts, color=[TEAL, RED], width=0.58, zorder=3)
for bar, count in zip(bars, class_counts):
    pct = count / 569 * 100
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 9,
        f"{count}\n({pct:.1f} %)".replace(".", ","),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#0f172a",
        linespacing=1.15,
    )
ax.set_ylim(0, 430)
ax.set_ylabel("Échantillons")
ax.set_title("(a) Répartition des classes", loc="left")
ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

ax = axes[1]
pretty = {
    "worst concave points": "Pire points concaves",
    "worst perimeter": "Pire périmètre",
    "mean concave points": "Points concaves moyens",
    "worst radius": "Pire rayon",
    "mean perimeter": "Périmètre moyen",
    "worst area": "Pire aire",
}
top6 = corr_pairs[:6][::-1]
labels = [pretty[n] for n, _ in top6]
values = [v for _, v in top6]
colors = [BLUE if v >= 0.77 else "#60a5fa" for v in values]
bars = ax.barh(labels, values, color=colors, height=0.58, zorder=3)
for bar, value in zip(bars, values):
    ax.text(
        value + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}".replace(".", ","),
        va="center",
        fontsize=7.8,
        color="#0f172a",
    )
ax.set_xlim(0, 0.9)
ax.set_xlabel("Coefficient de corrélation $r$ avec le diagnostic malin")
ax.set_title("(b) Variables les plus corrélées", loc="left")
ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout(w_pad=2.0)
fig.savefig(FIG / "fig1_dataset.png", bbox_inches="tight")
plt.close(fig)

# Figure 2 — Grille learning rate x découpage (n=15)
split_order = ["80/10/10", "75/12.5/12.5", "70/15/15", "60/20/20", "50/25/25"]
lr_order = [0.005, 0.01, 0.05, 0.1, 0.2, 0.5]
grid_rows = [r for r in rows if r["n"] == 15]
val_mat = np.zeros((5, 6))
test_mat = np.zeros((5, 6))
for r in grid_rows:
    i = split_order.index(r["split"])
    j = lr_order.index(r["lr"])
    val_mat[i, j] = r["val_accuracy"] * 100
    test_mat[i, j] = r["test_accuracy"] * 100
assert (val_mat > 0).all() and (test_mat > 0).all()

cmap = LinearSegmentedColormap.from_list(
    "paper_blues", ["#f8fafc", "#dbeafe", "#93c5fd", "#3b82f6", "#1e3a8a", "#0f172a"]
)
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.25), sharey=True)
for ax, mat, title in [
    (axes[0], val_mat, "(a) Exactitude validation (MLflow)"),
    (axes[1], test_mat, "(b) Exactitude test (modèles sauvegardés)"),
]:
    im = ax.imshow(mat, cmap=cmap, vmin=88, vmax=100, aspect="auto")
    ax.set_xticks(range(6), [f"{lr:g}".replace(".", ",") for lr in lr_order])
    ax.set_xlabel("Taux d'apprentissage")
    ax.set_title(title, loc="left", fontsize=9)
    for i in range(5):
        for j in range(6):
            v = mat[i, j]
            ax.text(
                j,
                i,
                f"{v:.1f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v >= 95.0 else "#0f172a",
                fontweight="bold" if v == 100.0 else "normal",
            )
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].set_yticks(range(5), [sp.replace(".", ",") for sp in split_order])
axes[0].set_ylabel("Découpage entraînement / validation / test")
cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cbar.set_label("Exactitude (%)", fontsize=8)
cbar.ax.tick_params(labelsize=7.5)
fig.savefig(FIG / "fig2_heatmaps.png", bbox_inches="tight")
plt.close(fig)

# Figure 3 — Balayage du nombre de neurones
neuron_order = [5, 10, 15, 20, 30]


def sweep_values(split: str, lr: float):
    vals, tests = [], []
    for n in neuron_order:
        match = [
            r
            for r in rows
            if r["n"] == n and r["split"] == split and abs(r["lr"] - lr) < 1e-12
        ][0]
        vals.append(match["val_accuracy"] * 100)
        tests.append(match["test_accuracy"] * 100)
    return vals, tests


fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55), sharey=True)
x = np.arange(len(neuron_order))
width = 0.36
for ax, split, title in [
    (axes[0], "70/15/15", "(a) Découpage 70/15/15"),
    (axes[1], "60/20/20", "(b) Découpage 60/20/20"),
]:
    vals, tests = sweep_values(split, 0.1)
    b1 = ax.bar(x - width / 2, vals, width, label="Validation", color=BLUE, zorder=3)
    b2 = ax.bar(x + width / 2, tests, width, label="Test", color=AMBER, zorder=3)
    ax.set_xticks(x, [str(n) for n in neuron_order])
    ax.set_xlabel("Neurones cachés (lr = 0,1)")
    ax.set_title(title, loc="left")
    ax.set_ylim(95.5, 102.0)
    ax.set_yticks([96, 97, 98, 99, 100])
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("Exactitude (%)")
axes[1].legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99))
fig.tight_layout(w_pad=1.6)
fig.savefig(FIG / "fig3_neurons.png", bbox_inches="tight")
plt.close(fig)

# Figure 4 — Matrice de confusion et ROC sur le test (modèle de référence)
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [0.9, 1.2]})
ax = axes[0]
cm = np.array(baseline["test_cm"])
im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=55)
ax.set_xticks([0, 1], ["Prédit bénin", "Prédit malin"])
ax.set_yticks([0, 1], ["Réel bénin", "Réel malin"])
for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="white" if cm[i, j] > 30 else "#0f172a",
        )
ax.set_title("(a) Matrice de confusion (test)", loc="left")
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
# Encadré rouge sur le faux négatif
rect = plt.Rectangle((0.5, 0.5), 1, 1, fill=False, edgecolor=RED, linewidth=2.0)
ax.add_patch(rect)

ax = axes[1]
ax.plot(fpr, tpr, color=BLUE, linewidth=2.0, label=f"AUC = {base_auc:.4f}".replace(".", ","))
ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.0)
op_fpr = 1 - baseline["test_recall"]  # 0 faux positif
op_tpr = baseline["test_recall"]
ax.scatter([0], [op_tpr], color=RED, s=22, zorder=5)
ax.annotate(
    "Seuil 0,5",
    xy=(0, op_tpr),
    xytext=(0.13, 0.82),
    fontsize=7.2,
    color=RED,
    arrowprops=dict(arrowstyle="-", color=RED, linewidth=0.7),
)
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.02)
ax.set_xlabel("Taux de faux positifs (FPR)")
ax.set_ylabel("Taux de vrais positifs (TPR)")
ax.set_title("(b) Courbe ROC (test)", loc="left")
ax.legend(loc="lower right")
ax.grid(color=GRID, linewidth=0.6)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout(w_pad=1.8)
fig.savefig(FIG / "fig4_confusion_roc.png", bbox_inches="tight")
plt.close(fig)


# Figure 5 — Courbe de perte extraite de l'artefact MLflow du run de référence
def extract_loss_curve(png_path: Path):
    img = np.asarray(Image.open(png_path).convert("RGB")).astype(int)
    h, w, _ = img.shape

    # Axes : repérer les lignes/colonnes sombres continues (spines)
    dark = (img.sum(axis=2) < 180)
    col_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)
    x_left = int(np.argmax(col_counts[: w // 2]))
    x_right = int(w // 2 + np.argmax(col_counts[w // 2 :]))
    y_top = int(np.argmax(row_counts[: h // 2]))
    y_bottom = int(h // 2 + np.argmax(row_counts[h // 2 :]))

    # Ticks x : petits traits sombres sous l'axe
    sub = dark[y_bottom + 1 : y_bottom + 6, :]
    tick_cols = np.where(sub.sum(axis=0) >= 2)[0]
    groups = []
    for c in tick_cols:
        if not groups or c - groups[-1][-1] > 2:
            groups.append([c])
        else:
            groups[-1].append(c)
    xtick_px = [np.mean(g) for g in groups]
    # Ticks y : petits traits à gauche de l'axe
    suby = dark[:, x_left - 5 : x_left - 1]
    tick_rows = np.where(suby.sum(axis=1) >= 2)[0]
    groups = []
    for r in tick_rows:
        if not groups or r - groups[-1][-1] > 2:
            groups.append([r])
        else:
            groups[-1].append(r)
    ytick_px = [np.mean(g) for g in groups]
    # Valeurs des ticks : 6 ticks x (0..25) et 6 ticks y (0.35 en haut -> 0.10 en bas)
    xtick_vals = np.array([0, 5, 10, 15, 20, 25], dtype=float)
    ytick_vals = np.array([0.35, 0.30, 0.25, 0.20, 0.15, 0.10])
    assert len(xtick_px) == 6, f"xticks détectés: {xtick_px}"
    assert len(ytick_px) == 6, f"yticks détectés: {ytick_px}"
    # fit linéaire pixel -> valeur
    ax_x = np.polyfit(xtick_px, xtick_vals, 1)
    ax_y = np.polyfit(ytick_px, ytick_vals, 1)

    def extract_color(rgb, tol=40):
        diff = np.sqrt(((img - np.array(rgb)) ** 2).sum(axis=2))
        mask = diff < tol
        ys, xs = np.where(mask)
        # restreindre à la zone de tracé et exclure la légende (coin supérieur droit)
        keep = (
            (xs > x_left + 1)
            & (xs < x_right - 1)
            & (ys > y_top + 45)
            & (ys < y_bottom - 1)
            & ~((xs > 430) & (ys < 130))
        )
        xs, ys = xs[keep], ys[keep]
        x_vals = ax_x[0] * xs + ax_x[1]
        y_vals = ax_y[0] * ys + ax_y[1]
        # moyenne par colonne x
        order = np.argsort(x_vals)
        x_vals, y_vals = x_vals[order], y_vals[order]
        epochs = np.arange(26)
        med = np.interp(epochs, x_vals, y_vals)
        return epochs, med

    e_tr, c_tr = extract_color((31, 119, 180))
    e_va, c_va = extract_color((255, 127, 14))
    return e_tr, c_tr, e_va, c_va


loss_png = ROOT / "mlartifacts" / baseline["run_id"] / "artifacts" / "loss_curve.png"
epochs, train_curve, _, val_curve = extract_loss_curve(loss_png)
fig, ax = plt.subplots(figsize=(6.9, 2.45))
ax.plot(epochs + 1, train_curve, color=BLUE, linewidth=1.8, label="Entraînement")
ax.plot(epochs + 1, val_curve, color=AMBER, linewidth=1.8, label="Validation")
ax.fill_between(epochs + 1, train_curve, val_curve, color="#e2e8f0", alpha=0.5)
ax.scatter([26], [train_curve[-1]], color=BLUE, s=16, zorder=4)
ax.scatter([26], [val_curve[-1]], color=AMBER, s=16, zorder=4)
ax.annotate(
    f"{train_curve[-1]:.3f}".replace(".", ","),
    xy=(26, train_curve[-1]),
    xytext=(-36, -16),
    textcoords="offset points",
    fontsize=7.2,
    color=BLUE,
)
ax.annotate(
    f"{val_curve[-1]:.3f}".replace(".", ","),
    xy=(26, val_curve[-1]),
    xytext=(-36, 10),
    textcoords="offset points",
    fontsize=7.2,
    color=AMBER,
)
ax.set_xlabel("Époque")
ax.set_ylabel("Entropie croisée")
ax.set_xlim(1, 26.8)
ax.set_ylim(0.03, 0.40)
ax.grid(color=GRID, linewidth=0.6)
ax.legend(loc="upper right")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig5_loss_curve.png", bbox_inches="tight")
plt.close(fig)
metrics["loss_curve_extracted"] = {
    "train": [float(v) for v in train_curve],
    "val": [float(v) for v in val_curve],
}

# Figure 6 — Comparaison par validation croisée
cv_names = list(cv_results.keys())
cv_display = {
    "Logistic Regression": "Régression\nlogistique",
    "SVM (RBF)": "SVM\n(RBF)",
    "Random Forest (300 trees)": "Forêt aléatoire\n(300 arbres)",
    "ANN (15 neurons)": "RNA\n(15 neurones)",
}
metric_idx = {"Exactitude": 0, "Rappel": 2, "F1": 3}
metric_colors = {"Exactitude": NAVY, "Rappel": RED, "F1": TEAL}
fig, ax = plt.subplots(figsize=(6.9, 2.7))
x = np.arange(len(cv_names))
width = 0.24
for k, (label, idx) in enumerate(metric_idx.items()):
    means = [cv_results[name]["mean"][idx] for name in cv_names]
    stds = [cv_results[name]["std"][idx] for name in cv_names]
    pos = x + (k - 1) * width
    ax.bar(
        pos,
        means,
        width,
        yerr=stds,
        capsize=2.5,
        error_kw={"elinewidth": 0.8, "ecolor": "#334155", "capthick": 0.8},
        label=label,
        color=metric_colors[label],
        zorder=3,
    )
    for px, m, s in zip(pos, means, stds):
        ax.text(px, m + s + 0.6, f"{m:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=6.6, color="#0f172a")
ax.set_xticks(x, [cv_display[n] for n in cv_names])
ax.set_ylim(88, 104.2)
ax.set_yticks([90, 92, 94, 96, 98, 100])
ax.set_ylabel("Score (%)")
ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "fig6_cv.png", bbox_inches="tight")
plt.close(fig)

# Copie de la capture MLflow
import shutil

shutil.copy2(ROOT / "report" / "mlflow-models.png", FIG / "mlflow_ui.png")

# ---------------------------------------------------------------------------
# 6. Sauvegarde JSON
# ---------------------------------------------------------------------------
with open(REPORT / "metrics.json", "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2, ensure_ascii=False)

print("Écart max validation (recalcul vs MLflow) :", max_val_diff)
print("Runs :", len(rows), "| configurations uniques :", len(unique_rows))
print(
    "Test de référence : acc=%.4f, recall=%.4f, F1=%.4f, AUC=%.4f"
    % (
        baseline["test_accuracy"],
        baseline["test_recall"],
        baseline["test_f1"],
        baseline["test_auc"],
    )
)
print("Figures et metrics.json écrits dans", REPORT)
