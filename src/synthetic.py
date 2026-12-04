from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _trajectory(kind: str, frames: int, rng: np.random.Generator) -> np.ndarray:
    start = rng.uniform(0.02, 0.18)
    end = rng.uniform(0.82, 0.98)
    t = np.linspace(0.0, 1.0, frames)
    if rng.random() < 0.45:
        s = start + (end - start) * (0.25 * t + 0.75 * t**2)
    else:
        jump = rng.integers(max(2, frames // 3), max(3, 2 * frames // 3))
        s = np.linspace(start, min(0.45, end), frames)
        s[jump:] += rng.uniform(0.30, 0.55)
    if kind == "noise":
        s += 0.025 * np.sin(4 * np.pi * t + rng.uniform(0, np.pi))
    return np.clip(s, 0.0, 1.0)


def _separation(kind: str, s: float) -> tuple[float, float, float]:
    semantic = 1.65 - 0.55 * s
    if kind == "compression":
        q = 0.20 + 3.1 * s
        rho = 0.08
    elif kind == "noise":
        q = 1.45 + 0.20 * s + 0.12 * np.sin(2.0 * np.pi * s)
        rho = 0.12
    elif kind == "blur":
        q = 0.85 + 2.0 * s**3
        rho = 0.10
    elif kind == "downsample":
        q = 1.10 + 0.90 * np.sin(2.5 * np.pi * s)
        rho = 0.10
    elif kind == "moire":
        q = 1.15 + 0.82 * np.sin(4.0 * np.pi * s + 0.3)
        rho = 0.15
    elif kind == "correlated":
        q = 0.55 + 2.0 * s
        rho = 0.80
    elif kind == "multi_crossing":
        q = 1.25 + 0.95 * np.sin(5.0 * np.pi * s)
        rho = 0.18
    else:
        raise ValueError(kind)
    q = max(q, 0.08)
    geometry = semantic * q
    return semantic, geometry, rho


def _split_sizes(data_cfg: dict) -> Iterable[tuple[str, int]]:
    yield "train", int(data_cfg["n_train_per_class"])
    yield "calibration", int(data_cfg["n_calibration_per_class"])
    yield "test", int(data_cfg["n_test_per_class"])
    yield "certification", int(data_cfg["n_certification_per_class"])


def generate_dataset(config: dict, seed: int) -> pd.DataFrame:
    """Generate independent video sequences with seven non-stationary states.

    State estimates are generated from physical state only; they never consume y.
    This makes the leakage diagnostic meaningful instead of circular.
    """

    data_cfg = config["data"]
    kinds = list(data_cfg["degradation_types"])
    frames = int(data_cfg["frames_per_sequence"])
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    seq_serial = 0

    for split, per_class in _split_sizes(data_cfg):
        for y in (0, 1):
            for local in range(per_class):
                kind = kinds[(local + y + seq_serial) % len(kinds)]
                s_values = _trajectory(kind, frames, rng)
                seq_id = f"{split}-{y}-{seq_serial:06d}"
                source_id = f"source-{split}-{y}-{seq_serial:06d}"
                seq_serial += 1
                type_is_correct = rng.random() >= 0.025
                wrong_kind = kinds[(kinds.index(kind) + rng.integers(1, len(kinds))) % len(kinds)]
                type_hat = kind if type_is_correct else wrong_kind
                type_confidence = rng.uniform(0.88, 0.99) if type_is_correct else rng.uniform(0.45, 0.72)

                for t, s_true in enumerate(s_values):
                    semantic_delta, geometry_delta, rho = _separation(kind, float(s_true))
                    covariance = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
                    sign = 1.0 if y == 1 else -1.0
                    mean = sign * 0.5 * np.array([semantic_delta, geometry_delta])
                    scores = rng.multivariate_normal(mean, covariance)
                    s_hat = float(np.clip(s_true + rng.normal(0.0, 0.030), 0.0, 1.0))
                    rows.append(
                        {
                            "sequence_id": seq_id,
                            "source_id": source_id,
                            "split": split,
                            "frame_idx": t,
                            "y": y,
                            "degradation_type": kind,
                            "s_true": float(s_true),
                            "s_hat": s_hat,
                            "type_hat": type_hat,
                            "type_confidence": float(type_confidence),
                            "x_semantic": float(scores[0]),
                            "x_geometry": float(scores[1]),
                        }
                    )

    frame = pd.DataFrame(rows)
    return frame.sort_values(["split", "sequence_id", "frame_idx"]).reset_index(drop=True)
