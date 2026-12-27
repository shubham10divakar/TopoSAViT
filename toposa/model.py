"""Hierarchical TopoSA-ViT."""
import numpy as np
import keras
from keras import layers

from .config import Config
from .layers import LN_EPS, ConvBN, TopologicalDescriptor, TopoSABlock


def build_toposa_vit(cfg=Config()):
    """Images [B, 224, 224, 3] -> logits [B, num_classes].

    Stem 224 -> 28, then stages at 28, 14, 7 and 7. Every stage computes one
    descriptor from its input features and shares it across its blocks.
    """
    inputs = keras.Input((cfg.img_size, cfg.img_size, 3), name="image")
    x = ConvBN(32, stride=2, name="stem_1")(inputs)
    x = ConvBN(64, stride=2, name="stem_2")(x)
    x = ConvBN(cfg.dims[0], stride=2, name="stem_3")(x)

    drop_path = np.linspace(0, cfg.drop_path, sum(cfg.depths)).tolist()
    block = 0
    for s, (dim, depth, heads) in enumerate(zip(cfg.dims, cfg.depths, cfg.heads)):
        if s in (1, 2):  # the last stage refines at the same resolution
            x = ConvBN(dim, stride=2, activation=False, name=f"stage{s}_merge")(x)
        size = x.shape[1]
        topo = None
        if cfg.use_topo:
            topo = TopologicalDescriptor(dim, cfg.topo_dim, name=f"stage{s}_topo")(x)
        x = layers.Reshape((size * size, dim), name=f"stage{s}_tokens")(x)
        for b in range(depth):
            layer = TopoSABlock(
                dim, heads, size, cfg.topo_dim, cfg.topo_lambda, cfg.use_topo,
                cfg.dropout, drop_path[block], name=f"stage{s}_block{b}")
            x = layer(x, topo) if cfg.use_topo else layer(x)
            block += 1
        x = layers.Reshape((size, size, dim), name=f"stage{s}_map")(x)

    x = layers.LayerNormalization(epsilon=LN_EPS, name="norm")(x)
    x = layers.GlobalAveragePooling2D(data_format="channels_last", name="pool")(x)
    outputs = layers.Dense(
        cfg.num_classes, name="head", dtype="float32",
        kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02))(x)
    return keras.Model(inputs, outputs, name="toposa_vit")


def count_params(model):
    """(trainable parameters, trainable parameters of the topology pathway)."""
    size = lambda v: int(np.prod(v.shape))
    total = sum(size(v) for v in model.trainable_variables)
    topo = sum(size(v) for v in model.trainable_variables if "topo" in v.path)
    return total, topo


def topo_lambdas(model):
    """Learned per-head lambda values, keyed by block name."""
    return {
        layer.name: keras.ops.convert_to_numpy(layer.attn.topo_lambda)
        for layer in model.layers
        if isinstance(layer, TopoSABlock) and layer.attn.use_topo
    }
