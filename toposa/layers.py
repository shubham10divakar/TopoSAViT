"""TopoSA-ViT building blocks (channels-last, backend-agnostic keras.ops)."""
import numpy as np
import keras
from keras import layers, ops

# PyTorch defaults, so that converted weights reproduce the original outputs.
BN = dict(momentum=0.9, epsilon=1e-5)
LN_EPS = 1e-5


def _gelu(x):
    return ops.gelu(x, approximate=False)


class ConvBN(layers.Layer):
    """Explicitly padded conv -> BatchNorm -> optional GELU.

    Padding is explicit because Keras "same" pads strided convs asymmetrically.
    """

    def __init__(self, filters, kernel=3, stride=1, dilation=1,
                 depthwise=False, activation=True, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(filters=filters, kernel=kernel, stride=stride,
                        dilation=dilation, depthwise=depthwise,
                        activation=activation)
        pad = dilation * (kernel - 1) // 2
        self.pad = layers.ZeroPadding2D(pad, data_format="channels_last") if pad else None
        # Equivalent to torch kaiming_normal_(mode="fan_out"). Depthwise fan-out
        # is computed differently by the two frameworks, so it is set directly.
        if depthwise:
            std = float(np.sqrt(2.0 / (filters * kernel * kernel)))
            self.conv = layers.DepthwiseConv2D(
                kernel, strides=stride, dilation_rate=dilation, use_bias=False,
                data_format="channels_last", name="conv",
                depthwise_initializer=keras.initializers.RandomNormal(stddev=std))
        else:
            self.conv = layers.Conv2D(
                filters, kernel, strides=stride, dilation_rate=dilation,
                use_bias=False, data_format="channels_last", name="conv",
                kernel_initializer=keras.initializers.VarianceScaling(
                    2.0, "fan_out", "untruncated_normal"))
        self.bn = layers.BatchNormalization(axis=-1, name="bn", **BN)
        self.activation = activation

    def build(self, input_shape):
        shape = tuple(input_shape)
        if self.pad is not None:
            shape = self.pad.compute_output_shape(shape)
        self.conv.build(shape)
        self.bn.build(self.conv.compute_output_shape(shape))
        self.built = True

    def call(self, x, training=None):
        if self.pad is not None:
            x = self.pad(x)
        x = self.bn(self.conv(x), training=training)
        return _gelu(x) if self.activation else x

    def get_config(self):
        return {**super().get_config(), **self.cfg}


class TopologicalDescriptor(layers.Layer):
    """Learned structural descriptor: [B, H, W, C] -> [B, H*W, topo_dim].

    Three groups of convolutional branches are concatenated and mixed:
      h0      local 3x3 branch, motivated by connected components
      h1      dilated 3x3 branch, motivated by loops and enclosures
      scales  dilations 1, 2 and 4, motivated by multi-scale persistence

    The branches are topology-*inspired*. They do not compute persistent homology.
    """

    def __init__(self, in_channels, topo_dim=16, **kwargs):
        super().__init__(**kwargs)
        self.in_channels, self.topo_dim = in_channels, topo_dim
        mid = max(in_channels // 4, 16)
        self.h0_in = ConvBN(mid, 1, name="h0_in")
        self.h0_out = ConvBN(3, 3, activation=False, name="h0_out")
        self.h1_in = ConvBN(mid, 1, name="h1_in")
        self.h1_out = ConvBN(3, 3, dilation=2, activation=False, name="h1_out")
        self.scales = [ConvBN(1, 3, dilation=d, activation=False, name=f"scale_{d}")
                       for d in (1, 2, 4)]
        self.mix = ConvBN(topo_dim, 1, name="mix")
        self.mix_dw = ConvBN(topo_dim, 3, depthwise=True, activation=False,
                             name="mix_dw")

    def build(self, input_shape):
        b, h, w, c = input_shape
        mid = max(self.in_channels // 4, 16)
        for layer in (self.h0_in, self.h1_in, *self.scales):
            layer.build((b, h, w, c))
        self.h0_out.build((b, h, w, mid))
        self.h1_out.build((b, h, w, mid))
        self.mix.build((b, h, w, 9))
        self.mix_dw.build((b, h, w, self.topo_dim))
        self.built = True

    def call(self, x, training=None):
        h0 = self.h0_out(self.h0_in(x, training=training), training=training)
        h1 = self.h1_out(self.h1_in(x, training=training), training=training)
        ms = [s(x, training=training) for s in self.scales]
        t = self.mix(ops.concatenate([h0, h1, *ms], axis=-1), training=training)
        t = self.mix_dw(t, training=training)
        return ops.reshape(t, (-1, t.shape[1] * t.shape[2], self.topo_dim))

    def compute_output_shape(self, input_shape):
        b, h, w, _ = input_shape
        return (b, h * w, self.topo_dim)

    def get_config(self):
        return {**super().get_config(), "in_channels": self.in_channels,
                "topo_dim": self.topo_dim}


def relative_position_index(size):
    """[N, N] index into a (2*size-1)^2 relative position bias table."""
    coords = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"))
    coords = coords.reshape(2, -1)
    rel = coords[:, :, None] - coords[:, None, :] + size - 1
    return (rel[0] * (2 * size - 1) + rel[1]).astype("int32")


class TopoSA(layers.Layer):
    """Topological Structure-Aware multi-head self-attention.

    A = softmax(Q K^T / sqrt(d) + RPB + lambda_h * phi(T))
    phi(T)_ij = -||T_i - T_j||^2 / topo_dim,  T = LayerNorm(descriptor)

    lambda_h is learned per head. Without a descriptor (topo=None) this is
    plain self-attention with relative position bias.
    """

    def __init__(self, dim, num_heads, spatial_size, topo_dim=16,
                 topo_lambda=0.1, use_topo=True, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(dim=dim, num_heads=num_heads, spatial_size=spatial_size,
                        topo_dim=topo_dim, topo_lambda=topo_lambda,
                        use_topo=use_topo, dropout=dropout)
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.spatial_size, self.topo_dim = spatial_size, topo_dim
        self.lambda_init, self.use_topo = topo_lambda, use_topo
        init = keras.initializers.TruncatedNormal(stddev=0.02)
        self.qkv = layers.Dense(dim * 3, kernel_initializer=init, name="qkv")
        self.proj = layers.Dense(dim, kernel_initializer=init.clone(), name="proj")
        self.attn_drop = layers.Dropout(dropout)
        self.proj_drop = layers.Dropout(dropout)
        if use_topo:
            self.topo_norm = layers.LayerNormalization(epsilon=LN_EPS, name="topo_norm")
        self.rel_index = relative_position_index(spatial_size).reshape(-1)

    def build(self, x_shape, topo_shape=None):
        self.qkv.build(x_shape)
        self.proj.build(x_shape)
        self.rel_pos_bias = self.add_weight(
            name="rel_pos_bias",
            shape=((2 * self.spatial_size - 1) ** 2, self.num_heads),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02))
        if self.use_topo:
            self.topo_norm.build((None, None, self.topo_dim))
            self.topo_lambda = self.add_weight(
                name="topo_lambda", shape=(self.num_heads,),
                initializer=keras.initializers.Constant(self.lambda_init))
        self.built = True

    def call(self, x, topo=None, training=None):
        n = self.spatial_size ** 2
        qkv = ops.reshape(self.qkv(x), (-1, n, 3, self.num_heads, self.head_dim))
        qkv = ops.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.head_dim ** -0.5

        rpb = ops.take(self.rel_pos_bias, self.rel_index, axis=0)
        rpb = ops.transpose(ops.reshape(rpb, (n, n, self.num_heads)), (2, 0, 1))
        attn = attn + ops.cast(rpb, attn.dtype)[None]

        if self.use_topo:
            t = self.topo_norm(topo)
            sq = ops.sum(ops.square(t), axis=-1)
            dist = sq[:, :, None] + sq[:, None, :] - 2.0 * ops.matmul(
                t, ops.transpose(t, (0, 2, 1)))
            phi = ops.cast(-dist / self.topo_dim, attn.dtype)
            lam = ops.cast(self.topo_lambda, attn.dtype)
            attn = attn + ops.reshape(lam, (1, -1, 1, 1)) * phi[:, None]

        attn = self.attn_drop(ops.softmax(attn, axis=-1), training=training)
        out = ops.transpose(ops.matmul(attn, v), (0, 2, 1, 3))
        out = self.proj(ops.reshape(out, (-1, n, self.dim)))
        return self.proj_drop(out, training=training)

    def compute_output_shape(self, x_shape, topo_shape=None):
        return x_shape

    def get_config(self):
        return {**super().get_config(), **self.cfg}


class TopoSABlock(layers.Layer):
    """Pre-norm transformer block: TopoSA and MLP, each with stochastic depth."""

    def __init__(self, dim, num_heads, spatial_size, topo_dim=16,
                 topo_lambda=0.1, use_topo=True, dropout=0.1, drop_path=0.0,
                 mlp_ratio=4, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(dim=dim, num_heads=num_heads, spatial_size=spatial_size,
                        topo_dim=topo_dim, topo_lambda=topo_lambda,
                        use_topo=use_topo, dropout=dropout, drop_path=drop_path,
                        mlp_ratio=mlp_ratio)
        self.dim, self.hidden = dim, int(dim * mlp_ratio)
        init = keras.initializers.TruncatedNormal(stddev=0.02)
        self.norm1 = layers.LayerNormalization(epsilon=LN_EPS, name="norm1")
        self.attn = TopoSA(dim, num_heads, spatial_size, topo_dim, topo_lambda,
                           use_topo, dropout, name="attn")
        self.norm2 = layers.LayerNormalization(epsilon=LN_EPS, name="norm2")
        self.fc1 = layers.Dense(self.hidden, kernel_initializer=init, name="fc1")
        self.fc2 = layers.Dense(dim, kernel_initializer=init.clone(), name="fc2")
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)
        # Dropout with one mask value per sample is stochastic depth.
        self.path1 = layers.Dropout(drop_path, noise_shape=(None, 1, 1))
        self.path2 = layers.Dropout(drop_path, noise_shape=(None, 1, 1))

    def build(self, x_shape, topo_shape=None):
        for layer in (self.norm1, self.attn, self.norm2, self.fc1):
            layer.build(x_shape)
        self.fc2.build((*x_shape[:-1], self.hidden))
        self.built = True

    def call(self, x, topo=None, training=None):
        h = self.attn(self.norm1(x), topo, training=training)
        x = x + self.path1(h, training=training)
        h = self.drop1(_gelu(self.fc1(self.norm2(x))), training=training)
        h = self.drop2(self.fc2(h), training=training)
        return x + self.path2(h, training=training)

    def compute_output_shape(self, x_shape, topo_shape=None):
        return x_shape

    def get_config(self):
        return {**super().get_config(), **self.cfg}
