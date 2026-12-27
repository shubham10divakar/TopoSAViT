"""The Keras model must match the notebook's PyTorch model."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toposa import Config, build_toposa_vit, count_params
import keras
import torch


@pytest.fixture(scope="module")
def images():
    return np.random.default_rng(0).normal(size=(4, 224, 224, 3)).astype("float32")


@pytest.fixture(scope="module")
def keras_model():
    model = build_toposa_vit()
    model.load_weights(ROOT / "weights/toposa_vit.weights.h5")
    return model


def test_parameter_counts():
    # Values printed by the notebook.
    assert count_params(build_toposa_vit()) == (6_936_678, 128_532)


def test_matches_notebook_model(keras_model, images):
    nb = json.loads((ROOT / "notebooks/toposavit-rait-2027.ipynb").read_text("utf-8"))
    source = max(("".join(c["source"]) for c in nb["cells"]), key=len)
    namespace = {"__name__": "notebook"}  # defines the classes, skips training
    exec(compile(source, "notebook", "exec"), namespace)
    reference = namespace["TopoSAViT"]()
    reference.load_state_dict(torch.load(
        ROOT / "weights/best_toposa_v2.pth", map_location="cpu", weights_only=True))
    reference.eval()
    with torch.no_grad():
        expected = reference(torch.from_numpy(images).permute(0, 3, 1, 2)).numpy()
    actual = keras_model.predict(images, verbose=0)
    np.testing.assert_allclose(actual, expected, atol=1e-3)


def test_topology_bias_changes_output(keras_model, images):
    before = keras_model.predict(images, verbose=0)
    lams = [l.attn.topo_lambda for l in keras_model.layers if "_block" in l.name]
    saved = [keras.ops.convert_to_numpy(v).copy() for v in lams]
    try:
        for v in lams:
            v.assign(np.zeros(v.shape))
        after = keras_model.predict(images, verbose=0)
    finally:
        for v, s in zip(lams, saved):
            v.assign(s)
    assert np.abs(before - after).max() > 1e-3


def test_ablation_has_no_topology_parameters():
    model = build_toposa_vit(replace(Config(), use_topo=False))
    assert count_params(model) == (6_936_678 - 128_532, 0)
