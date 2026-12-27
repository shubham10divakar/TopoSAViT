"""Metrics and figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


def short_name(name):
    """'Corn_(maize)___healthy' -> 'Corn healthy' (crop kept: two are 'healthy')."""
    crop, disease = name.split("___")
    crop, disease = crop.split("_")[0], disease.strip("_").replace("_", " ")
    return disease if disease.startswith(crop) else f"{crop} {disease}"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm, classes, path):
    names = [short_name(c) for c in classes]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names,
                yticklabels=names, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="TopoSA-ViT confusion matrix")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, path)


def plot_lambdas(lambdas, path, init=0.1):
    """Heads differ per block, so missing cells are masked."""
    data = np.full((len(lambdas), max(map(len, lambdas.values()))), np.nan)
    for i, values in enumerate(lambdas.values()):
        data[i, :len(values)] = values
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(data, mask=np.isnan(data), annot=True, fmt=".2f", cmap="Blues",
                yticklabels=list(lambdas), xticklabels=range(1, data.shape[1] + 1),
                ax=left)
    left.set(xlabel="Head", title="Learned topology weight per head")
    values = data[~np.isnan(data)]
    right.hist(values, bins=20, color="#4878a8", edgecolor="white")
    right.axvline(init, color="black", ls="--", label=f"Initial value {init}")
    right.axvline(values.mean(), color="#c44e52", label=f"Mean {values.mean():.3f}")
    right.set(xlabel="Topology weight", ylabel="Heads",
              title="Distribution over all heads")
    right.legend()
    _save(fig, path)


def write_report(y_true, y_pred, classes, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = range(len(classes))
    kw = dict(labels=labels, target_names=classes, zero_division=0)
    text = classification_report(y_true, y_pred, digits=4, **kw)
    (out / "classification_report.txt").write_text(text, encoding="utf-8")
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "n": len(y_true),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(confusion_matrix(y_true, y_pred, labels=labels), classes,
                   out / "confusion_matrix.png")
    return metrics, text
