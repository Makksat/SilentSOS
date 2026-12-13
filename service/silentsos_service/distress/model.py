"""Tiny softmax MLP in numpy: train, save/load JSON, predict. No extra dependencies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

CLASSES = ("open-palm", "thumb-folded", "closed-fist", "other")
FORMAT = "silentsos-pose-mlp/1"


@dataclass
class PoseModel:
    mean: np.ndarray
    std: np.ndarray
    w1: Optional[np.ndarray]  # None = softmax regression (no hidden layer)
    b1: Optional[np.ndarray]
    w2: np.ndarray
    b2: np.ndarray
    classes: tuple[str, ...] = CLASSES
    meta: dict = field(default_factory=dict)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        h = (x - self.mean) / self.std
        if self.w1 is not None:
            h = np.maximum(h @ self.w1 + self.b1, 0.0)
        z = h @ self.w2 + self.b2
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    def n_params(self) -> int:
        arrays = [self.w2, self.b2] + ([self.w1, self.b1] if self.w1 is not None else [])
        return int(sum(a.size for a in arrays))

    def to_json(self) -> dict:
        def arr(a):
            return None if a is None else np.round(a, 6).tolist()

        return {
            "format": FORMAT, "classes": list(self.classes), "meta": self.meta,
            "mean": arr(self.mean), "std": arr(self.std),
            "w1": arr(self.w1), "b1": arr(self.b1), "w2": arr(self.w2), "b2": arr(self.b2),
        }

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PoseModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"unsupported model format {data.get('format')!r}")

        def arr(key):
            return None if data[key] is None else np.asarray(data[key], dtype=np.float64)

        return cls(arr("mean"), arr("std"), arr("w1"), arr("b1"), arr("w2"), arr("b2"),
                   tuple(data["classes"]), data.get("meta", {}))


def train(
    x: np.ndarray, y: np.ndarray, hidden: int = 32, epochs: int = 30, lr: float = 3e-3,
    weight_decay: float = 1e-4, batch: int = 512, seed: int = 0, class_weights: Optional[np.ndarray] = None,
    n_classes: int = len(CLASSES),
) -> PoseModel:
    """Adam on weighted cross-entropy. hidden=0 gives softmax regression."""
    rng = np.random.default_rng(seed)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    xs = (x - mean) / std
    cw = np.ones(n_classes) if class_weights is None else np.asarray(class_weights, dtype=np.float64)
    d = xs.shape[1]
    params: dict[str, np.ndarray] = {}
    if hidden:
        params["w1"] = rng.normal(0, np.sqrt(2 / d), (d, hidden))
        params["b1"] = np.zeros(hidden)
        params["w2"] = rng.normal(0, np.sqrt(1 / hidden), (hidden, n_classes))
    else:
        params["w2"] = rng.normal(0, np.sqrt(1 / d), (d, n_classes))
    params["b2"] = np.zeros(n_classes)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(xs))
        for start in range(0, len(xs), batch):
            idx = order[start:start + batch]
            xb, yb = xs[idx], y[idx]
            wb = cw[yb]
            if hidden:
                pre = xb @ params["w1"] + params["b1"]
                h = np.maximum(pre, 0.0)
            else:
                h = xb
            z = h @ params["w2"] + params["b2"]
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            g = p.copy()
            g[np.arange(len(yb)), yb] -= 1.0
            g *= (wb / wb.sum())[:, None]
            grads = {"w2": h.T @ g + weight_decay * params["w2"], "b2": g.sum(axis=0)}
            if hidden:
                gh = (g @ params["w2"].T) * (pre > 0)
                grads["w1"] = xb.T @ gh + weight_decay * params["w1"]
                grads["b1"] = gh.sum(axis=0)
            step += 1
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return PoseModel(mean, std, params.get("w1"), params.get("b1"), params["w2"], params["b2"])
