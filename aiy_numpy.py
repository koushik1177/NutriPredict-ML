"""CPU forward pass for the bundled AIY Food V1 MobileNet float graph.

The layer index points into the original flatbuffer. Its SHA-256 pins the exact
graph, including SAME padding, ReLU6, global average pooling and quantization.
"""

import hashlib
import json

import numpy as np


def load_forward(weights):
    index = json.loads(weights.with_name("aiy_layers.json").read_text())
    raw = weights.read_bytes()
    if hashlib.sha256(raw).hexdigest() != index["sha256"]:
        raise ValueError("The bundled AIY photo model failed its integrity check.")

    def tensor(spec):
        offset, shape = spec
        return np.frombuffer(
            raw, dtype="<f4", count=int(np.prod(shape)), offset=offset
        ).reshape(shape)

    layers = [
        (
            layer["kind"],
            layer["stride"],
            layer["relu6"],
            tensor(layer["kernel"]),
            tensor(layer["bias"]),
        )
        for layer in index["layers"]
    ]

    def forward(pixels):
        x = (pixels.astype(np.float32) - 128) / 128
        for kind, stride, relu6, kernel, bias in layers:
            _, kh, kw, channels = kernel.shape
            if not relu6:  # The final classifier follows the 6x6 average pool.
                x = x.mean(axis=(0, 1), keepdims=True)
            if kh == kw == 1:
                x = np.einsum("hwc,oc->hwo", x, kernel[:, 0, 0, :])
            else:
                h, w = x.shape[:2]
                oh, ow = (h + stride - 1) // stride, (w + stride - 1) // stride
                ph, pw = (oh - 1) * stride + kh - h, (ow - 1) * stride + kw - w
                padded = np.pad(
                    x, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0))
                )
                out_channels = channels if kind == "depthwise" else kernel.shape[0]
                x = np.zeros((oh, ow, out_channels), dtype=np.float32)
                for y in range(kh):
                    for col in range(kw):
                        patch = padded[
                            y : y + oh * stride : stride,
                            col : col + ow * stride : stride,
                        ]
                        if kind == "depthwise":
                            x += patch * kernel[0, y, col]
                        else:
                            x += np.einsum("hwc,oc->hwo", patch, kernel[:, y, col])
            x += bias
            if relu6:
                np.clip(x, 0, 6, out=x)
        probs = np.exp(x.ravel() - x.max())
        probs /= probs.sum()
        return np.clip(np.floor(probs * 256 + 0.5), 0, 255) / 256

    return forward
