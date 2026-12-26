# src/tracking.py
from pathlib import Path
import mlflow
import mlflow.keras
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve)

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_NAME = "ANN_Breast_Cancer_WDBC"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (ROOT / "mlartifacts").as_uri()


def init_mlflow():
    """Même base que 'mlflow ui' lancé à la racine du projet."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(run_name, params, model, X, y, history=None, split_name="val"):
    """Logge un run complet. X, y = jeu d'évaluation (val pendant le tuning)."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)

        proba_raw = model.predict(X, verbose=0)
        if proba_raw.ndim == 2 and proba_raw.shape[1] > 1:
            proba = proba_raw[:, 1]  # proba classe positive (malin=1)
        else:
            proba = proba_raw.ravel()
        pred = (proba >= 0.5).astype(int)

        mlflow.log_metrics({
            f"{split_name}_accuracy":  accuracy_score(y, pred),
            f"{split_name}_precision": precision_score(y, pred),
            f"{split_name}_recall":    recall_score(y, pred),
            f"{split_name}_f1":        f1_score(y, pred),
            f"{split_name}_auc":       roc_auc_score(y, proba),
        })

        # Matrice de confusion
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(confusion_matrix(y, pred),
                               display_labels=["Benin", "Malin"]).plot(ax=ax)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        # Courbe ROC
        fpr, tpr, _ = roc_curve(y, proba)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr)
        ax.plot([0, 1], [0, 1], "--")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title("ROC")
        mlflow.log_figure(fig, "roc_curve.png")
        plt.close(fig)

        # Courbe de loss
        if history is not None:
            fig, ax = plt.subplots()
            ax.plot(history.history["loss"], label="train")
            if "val_loss" in history.history:
                ax.plot(history.history["val_loss"], label="val")
            ax.legend()
            ax.set_title("Loss")
            mlflow.log_figure(fig, "loss_curve.png")
            plt.close(fig)

        mlflow.keras.log_model(model, name="model")