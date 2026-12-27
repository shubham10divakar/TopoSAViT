"""Train TopoSA-ViT with Keras.

python scripts/train.py --data path/to/PlantVillage/raw/color
"""
import argparse
import math
from dataclasses import replace
from pathlib import Path

import _path  # noqa: F401
from toposa import Config, build_toposa_vit, count_params, topo_lambdas
import keras
import numpy as np
from sklearn.metrics import f1_score

from toposa.data import get_loaders
from toposa.report import plot_lambdas, write_report


def cosine_lr(epoch, cfg):
    if epoch < cfg.warmup_epochs:
        return cfg.lr * (epoch + 1) / cfg.warmup_epochs
    t = (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * t))


class Validate(keras.callbacks.Callback):
    """Validate each epoch and keep the weights with the best weighted F1."""

    def __init__(self, loader, path):
        super().__init__()
        self.loader, self.path, self.best = loader, str(path), -1.0

    def on_epoch_end(self, epoch, logs):
        logits = self.model.predict(self.loader, verbose=0)
        labels = self.loader.dataset.labels
        onehot = np.eye(logits.shape[1], dtype="float32")[labels]
        pred = logits.argmax(1)
        logs["val_loss"] = float(self.model.loss(onehot, logits))
        logs["val_accuracy"] = float((pred == labels).mean())
        logs["val_f1"] = float(f1_score(labels, pred, average="weighted"))
        lambdas = topo_lambdas(self.model)
        if lambdas:
            logs["lambda_mean"] = float(np.mean([v.mean() for v in lambdas.values()]))
            logs["lambda_max"] = float(max(v.max() for v in lambdas.values()))
        print(f"\nval_loss {logs['val_loss']:.4f}  val_accuracy "
              f"{logs['val_accuracy']:.4f}  val_f1 {logs['val_f1']:.4f}")
        if logs["val_f1"] > self.best:
            self.best = logs["val_f1"]
            self.model.save_weights(self.path)


def main():
    d = Config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder with one subfolder per class")
    p.add_argument("--out", default="runs/toposa_vit")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--grad-accum", type=int, default=d.grad_accum)
    p.add_argument("--seed", type=int, default=d.seed,
                   help="seeds both the split and the training")
    p.add_argument("--workers", type=int, default=d.num_workers)
    p.add_argument("--no-topo", action="store_true",
                   help="ablation: remove the descriptor and the topology bias")
    a = p.parse_args()
    cfg = replace(d, epochs=a.epochs, batch_size=a.batch_size,
                  grad_accum=a.grad_accum, seed=a.seed, num_workers=a.workers,
                  use_topo=not a.no_topo)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    keras.utils.set_random_seed(cfg.seed)
    train, val = get_loaders(a.data, cfg)
    model = build_toposa_vit(cfg)
    print("Parameters: {:,} (topology pathway: {:,})".format(*count_params(model)))

    model.compile(
        optimizer=keras.optimizers.AdamW(
            cfg.lr, weight_decay=cfg.weight_decay, epsilon=1e-8,
            global_clipnorm=cfg.clip_norm,
            gradient_accumulation_steps=cfg.grad_accum if cfg.grad_accum > 1 else None),
        loss=keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=cfg.label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    best = out / "best.weights.h5"
    model.fit(train, epochs=cfg.epochs, callbacks=[
        keras.callbacks.LearningRateScheduler(lambda e: cosine_lr(e, cfg)),
        Validate(val, best),
        keras.callbacks.CSVLogger(str(out / "training_log.csv")),
    ])

    model.load_weights(best)
    pred = model.predict(val, verbose=0).argmax(1)
    print(write_report(val.dataset.labels, pred, cfg.classes, out)[1])
    if cfg.use_topo:
        plot_lambdas(topo_lambdas(model), out / "lambda_analysis.png", cfg.topo_lambda)


if __name__ == "__main__":
    main()
