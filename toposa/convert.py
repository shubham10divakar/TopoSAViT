"""Copy weights of the notebook's PyTorch model into the Keras model."""
import numpy as np


def load_torch_state(model, state):
    """Load a PyTorch state dict. Raises if any tensor is missing or unused."""
    state = {k: v.detach().cpu().numpy() for k, v in state.items()
             if not k.endswith(("num_batches_tracked", "rel_pos_index"))}

    def conv_bn(layer, conv, bn):
        w = state.pop(f"{conv}.weight")
        # Regular: OIHW -> HWIO. Depthwise: (C, 1, H, W) -> (H, W, C, 1).
        order = (2, 3, 0, 1) if layer.cfg["depthwise"] else (2, 3, 1, 0)
        layer.conv.set_weights([np.transpose(w, order)])
        layer.bn.set_weights([state.pop(f"{bn}.{n}") for n in
                              ("weight", "bias", "running_mean", "running_var")])

    def dense(layer, key):
        layer.set_weights([state.pop(f"{key}.weight").T, state.pop(f"{key}.bias")])

    def norm(layer, key):
        layer.set_weights([state.pop(f"{key}.weight"), state.pop(f"{key}.bias")])

    for i in range(3):
        conv_bn(model.get_layer(f"stem_{i + 1}"), f"stem.stem.{3 * i}",
                f"stem.stem.{3 * i + 1}")

    for layer in model.layers:
        stage, _, part = layer.name.partition("_")
        if not stage.startswith("stage"):
            continue
        root = f"stages.{stage[5:]}"
        if part == "merge":
            conv_bn(layer, f"{root}.downsample.merge.0", f"{root}.downsample.merge.1")
        elif part == "topo":
            t = f"{root}.topo"
            conv_bn(layer.h0_in, f"{t}.h0.0", f"{t}.h0.1")
            conv_bn(layer.h0_out, f"{t}.h0.3", f"{t}.h0.4")
            conv_bn(layer.h1_in, f"{t}.h1.0", f"{t}.h1.1")
            conv_bn(layer.h1_out, f"{t}.h1.3", f"{t}.h1.4")
            for i, scale in enumerate(layer.scales):
                conv_bn(scale, f"{t}.scales.{i}.0", f"{t}.scales.{i}.1")
            conv_bn(layer.mix, f"{t}.interaction.0", f"{t}.interaction.1")
            conv_bn(layer.mix_dw, f"{t}.interaction.3", f"{t}.interaction.4")
        elif part.startswith("block"):
            b = f"{root}.blocks.{part[5:]}"
            norm(layer.norm1, f"{b}.norm1")
            norm(layer.norm2, f"{b}.norm2")
            dense(layer.attn.qkv, f"{b}.attn.qkv")
            dense(layer.attn.proj, f"{b}.attn.proj")
            norm(layer.attn.topo_norm, f"{b}.attn.topo_norm")
            layer.attn.rel_pos_bias.assign(state.pop(f"{b}.attn.rel_pos_bias_table"))
            layer.attn.topo_lambda.assign(state.pop(f"{b}.attn.topo_lambda"))
            dense(layer.fc1, f"{b}.mlp.fc1")
            dense(layer.fc2, f"{b}.mlp.fc2")

    norm(model.get_layer("norm"), "norm")
    dense(model.get_layer("head"), "head")
    if state:
        raise ValueError(f"Unused PyTorch tensors: {sorted(state)}")
    return model
