"""Evaluate Keras weights on the validation split.

python scripts/evaluate.py --data path/to/PlantVillage/raw/color
"""
import argparse
from dataclasses import replace

import _path
from toposa import Config, build_toposa_vit
from toposa.data import get_loaders
from toposa.report import write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default=str(_path.ROOT / "weights/toposa_vit.weights.h5"))
    p.add_argument("--out", default="runs/evaluation")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-topo", action="store_true", help="for ablation weights")
    a = p.parse_args()
    cfg = replace(Config(), batch_size=a.batch_size, num_workers=a.workers,
                  use_topo=not a.no_topo)
    _, val = get_loaders(a.data, cfg)
    model = build_toposa_vit(cfg)
    model.load_weights(a.weights)
    pred = model.predict(val, verbose=1).argmax(1)
    print(write_report(val.dataset.labels, pred, cfg.classes, a.out)[1])


if __name__ == "__main__":
    main()
