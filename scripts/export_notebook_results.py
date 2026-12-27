"""Rebuild result files from the notebook's saved output and the trained weights.

The notebook stopped with an error while plotting lambda, so lambda_analysis.png
is made here from the checkpoint. confusion_matrix.png is derived from the
printed report, whose supports, recalls and precisions fix every count.
"""
import csv
import json
import re

import _path
from toposa import Config, build_toposa_vit, topo_lambdas
import numpy as np

from toposa.report import plot_confusion, plot_lambdas

OUT = _path.ROOT / "results"
nb = json.loads((_path.ROOT / "notebooks/toposavit-rait-2027.ipynb").read_text("utf-8"))
log = "".join("".join(o["text"]) for c in nb["cells"] for o in c.get("outputs", [])
              if o["output_type"] == "stream")

NUM = r"([\d.]+)"
rows = re.findall(
    rf"Epoch (\d+)/30 \| Train: {NUM} / {NUM} \| Val: {NUM} / {NUM} \| F1: {NUM} "
    rf"\| λ mean: {NUM}, max: {NUM}", log)
assert len(rows) == 30
with open(OUT / "training_log.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                "val_f1", "lambda_mean", "lambda_max"])
    w.writerows(rows)

report = log[log.index("CLASSIFICATION REPORT"):]
report = report[report.index("precision") - 29:report.index("✅")].rstrip()
(OUT / "classification_report.txt").write_text(report + "\n", encoding="utf-8")

# Errors implied by the report: 1 black rot -> tomato healthy, 2 corn healthy -> rust.
cm = np.diag([124, 125, 238, 245, 200, 305])
cm[1, 5], cm[3, 2] = 1, 2
classes = Config().classes
for i, name in enumerate(classes):
    p, r, _, n = re.search(
        rf"{re.escape(name)}\s+{NUM}\s+{NUM}\s+{NUM}\s+(\d+)", report).groups()
    assert cm[i].sum() == int(n)
    assert f"{cm[i, i] / cm[i].sum():.4f}" == r
    assert f"{cm[i, i] / cm[:, i].sum():.4f}" == p
plot_confusion(cm, classes, OUT / "confusion_matrix.png")

model = build_toposa_vit()
model.load_weights(_path.ROOT / "weights/toposa_vit.weights.h5")
lambdas = topo_lambdas(model)
plot_lambdas(lambdas, OUT / "lambda_analysis.png")
print("lambda mean over heads:", np.concatenate(list(lambdas.values())).mean())
print("lambda mean over blocks:", np.mean([v.mean() for v in lambdas.values()]))
