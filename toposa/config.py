"""Hyperparameters. Defaults are the ones used in the paper notebook."""
from dataclasses import dataclass

CLASSES = (
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___healthy",
    "Tomato___Early_blight",
    "Tomato___healthy",
)


@dataclass(frozen=True)
class Config:
    # Data
    classes: tuple = CLASSES
    img_size: int = 224
    seed: int = 42
    num_workers: int = 2

    # Architecture (one entry per stage)
    dims: tuple = (128, 192, 256, 256)
    depths: tuple = (2, 2, 4, 2)
    heads: tuple = (2, 4, 4, 8)
    topo_dim: int = 16
    topo_lambda: float = 0.1
    use_topo: bool = True  # False gives the no-topology ablation
    dropout: float = 0.1
    drop_path: float = 0.15

    # Training
    batch_size: int = 4
    grad_accum: int = 8  # effective batch size 32
    epochs: int = 30
    lr: float = 3e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    clip_norm: float = 1.0

    @property
    def num_classes(self):
        return len(self.classes)
