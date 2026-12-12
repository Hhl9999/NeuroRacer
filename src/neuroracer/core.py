"""core.py — Seeded RNG + Neural-Network Genome with evolving topology mask.

Faithful Python/NumPy port of NeuroMario's js/core.js
(https://github.com/vahmoh/NeuroMario):
- Deterministic Mulberry32 PRNG + Box-Muller Gaussian sampling
- Feed-forward neural network with per-connection on/off binary mask (`m`),
  so evolution modifies BOTH weights/biases AND network topology
- Neuron-wise crossover (each neuron inherits its whole incoming row)
- Weight, bias, and structural (connection toggle) mutation
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

# 7 raycast distance sensors + 4 proprioception inputs -> 12 -> 8 -> 4 controls
RAY_ANGLES_DEG: tuple[float, ...] = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
INPUT_NAMES: tuple[str, ...] = (
    "R-90",
    "R-60",
    "R-30",
    "R0",
    "R+30",
    "R+60",
    "R+90",
    "SPD",
    "ANG",
    "OFF",
    "HDG",
)
OUTPUT_NAMES: tuple[str, ...] = ("LEFT", "RIGHT", "GAS", "BRK")
NN_LAYERS: tuple[int, ...] = (len(INPUT_NAMES), 12, 8, len(OUTPUT_NAMES))

# Gentle initial nudge (analogous to NeuroMario's RIGHT +0.6 / LEFT -0.3)
# so first-generation cars actually accelerate forward instead of sitting still.
DEFAULT_OUTPUT_BIAS_NUDGE: dict[int, float] = {2: 0.6, 3: -0.35}


class RNG:
    """Deterministic Mulberry32 PRNG matching NeuroMario's RNG class."""

    def __init__(self, seed: int) -> None:
        self.s: int = (seed & 0xFFFFFFFF) or 1

    def next(self) -> float:
        self.s = (self.s + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        inner = (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)
        t = (t ^ ((t + inner) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def int(self, a: int, b: int) -> int:
        return a + int(self.next() * (b - a + 1))

    def gauss(self) -> float:
        u = 0.0
        while u == 0.0:
            u = self.next()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * self.next())


class Genome:
    """Feed-forward network with per-connection binary mask for topology evolution."""

    def __init__(self, layers: Sequence[int]) -> None:
        self.layers: tuple[int, ...] = tuple(layers)
        self.w: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.m: list[np.ndarray] = []
        for idx in range(1, len(self.layers)):
            n_in, n_out = self.layers[idx - 1], self.layers[idx]
            self.w.append(np.zeros((n_out, n_in), dtype=np.float32))
            self.b.append(np.zeros((n_out,), dtype=np.float32))
            self.m.append(np.zeros((n_out, n_in), dtype=np.uint8))

    @classmethod
    def random(
        cls,
        layers: Sequence[int],
        rng: RNG,
        density: float = 0.45,
        output_bias_nudge: Mapping[int, float] | None = DEFAULT_OUTPUT_BIAS_NUDGE,
    ) -> Genome:
        g = cls(layers)
        for l_idx in range(len(g.w)):
            n_in = g.layers[l_idx]
            n_out = g.layers[l_idx + 1]
            std = 1.6 / math.sqrt(n_in * density)
            w = g.w[l_idx]
            m = g.m[l_idx]
            b = g.b[l_idx]
            for o in range(n_out):
                for i in range(n_in):
                    w[o, i] = rng.gauss() * std
                    m[o, i] = 1 if rng.next() < density else 0
                b[o] = rng.gauss() * 0.2
        if output_bias_nudge:
            last_b = g.b[-1]
            for idx, delta in output_bias_nudge.items():
                if 0 <= idx < len(last_b):
                    last_b[idx] += delta
        return g

    def clone(self) -> Genome:
        g = Genome(self.layers)
        for l_idx in range(len(self.w)):
            g.w[l_idx][:] = self.w[l_idx]
            g.b[l_idx][:] = self.b[l_idx]
            g.m[l_idx][:] = self.m[l_idx]
        return g

    def make_acts(self) -> list[np.ndarray]:
        return [np.zeros((n,), dtype=np.float32) for n in self.layers]

    def forward(self, obs: np.ndarray, acts: list[np.ndarray]) -> np.ndarray:
        acts[0][:] = obs
        for l_idx in range(len(self.w)):
            eff_w = self.w[l_idx] * self.m[l_idx]
            np.tanh(eff_w @ acts[l_idx] + self.b[l_idx], out=acts[l_idx + 1])
        return acts[-1]

    @classmethod
    def crossover(cls, a: Genome, b: Genome, rng: RNG) -> Genome:
        """Neuron-wise crossover: each neuron inherits its entire incoming row."""
        g = cls(a.layers)
        for l_idx in range(len(a.w)):
            n_out = a.layers[l_idx + 1]
            for o in range(n_out):
                src = a if rng.next() < 0.5 else b
                g.w[l_idx][o, :] = src.w[l_idx][o, :]
                g.m[l_idx][o, :] = src.m[l_idx][o, :]
                g.b[l_idx][o] = src.b[l_idx][o]
        return g

    def mutate(self, rng: RNG, rate: float, sigma: float, struct_rate: float) -> None:
        """Mutate weights, biases, and connection on/off topology masks."""
        for l_idx in range(len(self.w)):
            w = self.w[l_idx]
            m = self.m[l_idx]
            b = self.b[l_idx]
            n_out, n_in = w.shape
            for o in range(n_out):
                for i in range(n_in):
                    if rng.next() < rate:
                        if rng.next() < 0.06:
                            val = rng.gauss()
                        else:
                            val = float(w[o, i]) + rng.gauss() * sigma
                        if val > 4.0:
                            val = 4.0
                        elif val < -4.0:
                            val = -4.0
                        w[o, i] = val
                    if rng.next() < struct_rate:
                        m[o, i] ^= 1
                if rng.next() < rate:
                    bval = float(b[o]) + rng.gauss() * sigma
                    if bval > 3.0:
                        bval = 3.0
                    elif bval < -3.0:
                        bval = -3.0
                    b[o] = bval

    def active_count(self) -> int:
        return int(sum(int(mask.sum()) for mask in self.m))

    def total_count(self) -> int:
        return int(sum(mask.size for mask in self.m))

    def eff_matrix(self, layer_idx: int) -> np.ndarray:
        """Effective (masked) weight matrix for visualization."""
        return self.w[layer_idx] * self.m[layer_idx]

    def to_dict(self) -> dict:
        return {
            "layers": list(self.layers),
            "w": [arr.tolist() for arr in self.w],
            "b": [arr.tolist() for arr in self.b],
            "m": [arr.tolist() for arr in self.m],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Genome:
        g = cls(data["layers"])
        for l_idx in range(len(g.w)):
            g.w[l_idx] = np.asarray(data["w"][l_idx], dtype=np.float32)
            g.b[l_idx] = np.asarray(data["b"][l_idx], dtype=np.float32)
            g.m[l_idx] = np.asarray(data["m"][l_idx], dtype=np.uint8)
        return g

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        payload = {"genome": self.to_dict(), "metadata": metadata or {}}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> tuple[Genome, dict]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload["genome"]), payload.get("metadata", {})
