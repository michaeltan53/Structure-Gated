from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fisher import FisherProfiles, isotonic_increasing


class MonotoneLatticeWeight:
    """Per-degradation 1-D lattice with non-negative adjacent increments."""

    def __init__(self, types: list[str], centers: np.ndarray, values: dict[str, np.ndarray]):
        self.types = list(types)
        self.centers = np.asarray(centers, dtype=float)
        self.values = {key: np.asarray(value, dtype=float) for key, value in values.items()}

    @classmethod
    def fit(cls, profiles: FisherProfiles, types: list[str]) -> "MonotoneLatticeWeight":
        values = {}
        for kind in types:
            typed = profiles.table[profiles.table["degradation_type"] == kind]
            target = typed["w_diag"].to_numpy(dtype=float)
            weights = (
                typed["fit_weight"].to_numpy(dtype=float)
                if "fit_weight" in typed.columns
                else np.ones(len(typed), dtype=float)
            )
            values[kind] = np.clip(isotonic_increasing(target, weights), 0.0, 1.0)
        return cls(types, profiles.centers, values)

    def predict(self, state: np.ndarray, kinds: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        kinds = np.asarray(kinds).astype(str)
        output = np.empty(len(state), dtype=float)
        for kind in np.unique(kinds):
            mask = kinds == kind
            if kind in self.values:
                profile = self.values[kind]
            else:
                profile = np.mean(np.vstack([self.values[key] for key in self.types]), axis=0)
            output[mask] = np.interp(state[mask], self.centers, profile)
        return np.clip(output, 0.0, 1.0)

    @property
    def parameter_count(self) -> int:
        return len(self.types) * len(self.centers)


class UnconstrainedMLPWeight:
    def __init__(self, types: list[str], hidden: int, seed: int):
        self.types = list(types)
        self.hidden = int(hidden)
        self.rng = np.random.default_rng(seed)
        input_size = 1 + len(types)
        self.w1 = self.rng.normal(0.0, 0.25, (input_size, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = self.rng.normal(0.0, 0.25, (hidden, 1))
        self.b2 = np.zeros(1)

    def _inputs(self, state: np.ndarray, kinds: np.ndarray) -> np.ndarray:
        kinds = np.asarray(kinds).astype(str)
        onehot = np.zeros((len(kinds), len(self.types)), dtype=float)
        mapping = {kind: index for index, kind in enumerate(self.types)}
        for row, kind in enumerate(kinds):
            if kind in mapping:
                onehot[row, mapping[kind]] = 1.0
        return np.column_stack([state, onehot])

    def fit(self, profiles: FisherProfiles, cfg: dict) -> "UnconstrainedMLPWeight":
        states: list[float] = []
        kinds: list[str] = []
        targets: list[float] = []
        for _, row in profiles.table.iterrows():
            states.append(float(row["s"]))
            kinds.append(str(row["degradation_type"]))
            targets.append(float(row["w_diag"]))
        x = self._inputs(np.asarray(states), np.asarray(kinds))
        y = np.asarray(targets)[:, None]
        parameters = [self.w1, self.b1, self.w2, self.b2]
        first = [np.zeros_like(p) for p in parameters]
        second = [np.zeros_like(p) for p in parameters]
        lr = float(cfg["mlp_learning_rate"])
        decay = float(cfg["weight_decay"])
        for step in range(1, int(cfg["mlp_steps"]) + 1):
            hidden = np.tanh(x @ self.w1 + self.b1)
            logits = hidden @ self.w2 + self.b2
            prediction = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            dlogit = 2.0 * (prediction - y) * prediction * (1.0 - prediction) / len(y)
            gradients = [
                x.T @ ((dlogit @ self.w2.T) * (1.0 - hidden**2)) + decay * self.w1,
                ((dlogit @ self.w2.T) * (1.0 - hidden**2)).sum(axis=0),
                hidden.T @ dlogit + decay * self.w2,
                dlogit.sum(axis=0),
            ]
            for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
                first[index] = 0.9 * first[index] + 0.1 * gradient
                second[index] = 0.999 * second[index] + 0.001 * gradient**2
                m_hat = first[index] / (1.0 - 0.9**step)
                v_hat = second[index] / (1.0 - 0.999**step)
                parameter -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return self

    def predict(self, state: np.ndarray, kinds: np.ndarray) -> np.ndarray:
        x = self._inputs(np.asarray(state, dtype=float), np.asarray(kinds))
        hidden = np.tanh(x @ self.w1 + self.b1)
        logits = hidden @ self.w2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -30, 30)))

    @property
    def parameter_count(self) -> int:
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size


@dataclass
class FusionPolicy:
    mode: str
    monotone: MonotoneLatticeWeight
    unconstrained: UnconstrainedMLPWeight
    admitted: dict[str, bool]
    confidence_threshold: float

    def weights(self, state: np.ndarray, kind: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        if self.mode == "always_monotone":
            return self.monotone.predict(state, kind)
        if self.mode == "unconstrained":
            return self.unconstrained.predict(state, kind)
        monotone_weight = self.monotone.predict(state, kind)
        mlp_weight = self.unconstrained.predict(state, kind)
        use_structure = np.array(
            [self.admitted.get(str(k), False) and float(c) >= self.confidence_threshold for k, c in zip(kind, confidence, strict=True)]
        )
        return np.where(use_structure, monotone_weight, mlp_weight)

    def fuse(self, semantic: np.ndarray, geometry: np.ndarray, state: np.ndarray, kind: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weight = self.weights(state, kind, confidence)
        fused = (1.0 - weight) * semantic + weight * geometry
        return fused, weight
