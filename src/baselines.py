from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def tail_pad_prefix(values: np.ndarray, target_length: int) -> np.ndarray:
    """Causal tail-frame replication used for fixed-receptive-field prefix baselines."""
    values = np.asarray(values)
    if len(values) == 0:
        raise ValueError("cannot pad an empty prefix")
    if len(values) >= target_length:
        return values[:target_length]
    return np.concatenate([values, np.repeat(values[-1:], target_length - len(values), axis=0)], axis=0)


@dataclass
class FixedBranchPolicy:
    branch: str

    def fuse(self, semantic, geometry, state, kind, confidence):
        del state, kind, confidence
        if self.branch == "semantic":
            score = np.asarray(semantic, dtype=float)
        elif self.branch == "geometry":
            score = np.asarray(geometry, dtype=float)
        else:
            raise ValueError(self.branch)
        return score, np.zeros_like(score)

