"""Convert the notebook's PyTorch checkpoint to Keras weights."""
import _path
from toposa import build_toposa_vit, count_params
from toposa.convert import load_torch_state
import torch

W = _path.ROOT / "weights"
state = torch.load(W / "best_toposa_v2.pth", map_location="cpu", weights_only=True)
model = load_torch_state(build_toposa_vit(), state)
model.save_weights(W / "toposa_vit.weights.h5")
print("Saved. Parameters: {:,} (topology pathway: {:,})".format(*count_params(model)))
