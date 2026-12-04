from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import FusionPolicy
from .statistics import fit_logistic


@dataclass
class SequentialResult:
    sequence_id: str
    source_id: str
    y: int
    decision: int | None
    tau: int
    covered: bool
    flips: float
    final_u: float


class HistoryConditionalScorer:
    def __init__(self, ema_decay: float, max_frames: int):
        self.ema_decay = float(ema_decay)
        self.max_frames = int(max_frames)
        self.model: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _features(self, frame: pd.DataFrame, policy: FusionPolicy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        work = frame.sort_values(["sequence_id", "frame_idx"]).copy()
        fused, _ = policy.fuse(
            work["x_semantic"].to_numpy(dtype=float),
            work["x_geometry"].to_numpy(dtype=float),
            work["s_hat"].to_numpy(dtype=float),
            work["type_hat"].astype(str).to_numpy(),
            work["type_confidence"].to_numpy(dtype=float),
        )
        work["fused"] = fused
        features: list[list[float]] = []
        labels: list[int] = []
        indices: list[int] = []
        for _, seq in work.groupby("sequence_id", sort=False):
            ema = 0.0
            for index, row in seq.iterrows():
                phi = float(row["fused"])
                features.append(
                    [
                        phi,
                        ema,
                        float(row["s_hat"]),
                        float(row["type_confidence"]),
                        min(float(row["frame_idx"]), self.max_frames - 1) / max(self.max_frames - 1, 1),
                    ]
                )
                labels.append(int(row["y"]))
                indices.append(index)
                ema = self.ema_decay * ema + (1.0 - self.ema_decay) * phi
        return np.asarray(features), np.asarray(labels), np.asarray(indices)

    def fit(self, frame: pd.DataFrame, policy: FusionPolicy, cfg: dict) -> "HistoryConditionalScorer":
        features, labels, _ = self._features(frame, policy)
        self.model = fit_logistic(
            features,
            labels,
            steps=int(cfg["steps"]),
            learning_rate=float(cfg["learning_rate"]),
            l2=float(cfg["l2"]),
        )
        return self

    def frame_evidence(self, frame: pd.DataFrame, policy: FusionPolicy) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("scorer has not been fitted")
        features, _, indices = self._features(frame, policy)
        weights, mean, scale = self.model
        standardized = (features - mean) / scale
        design = np.column_stack([np.ones(len(standardized)), standardized])
        logits = np.clip(design @ weights, -12.0, 12.0)
        result = frame.copy()
        result.loc[indices, "z"] = logits
        return result.sort_values(["sequence_id", "frame_idx"])


def run_stopping_policy(
    evidence: pd.DataFrame,
    lower: float,
    upper: float,
    max_frames: int,
) -> pd.DataFrame:
    records: list[dict] = []
    for sequence_id, seq in evidence.groupby("sequence_id", sort=False):
        seq = seq.sort_values("frame_idx").head(max_frames)
        cumulative_path = np.cumsum(seq["z"].to_numpy(dtype=float))
        signs = cumulative_path >= 0.0
        flip_count = int(np.count_nonzero(signs[1:] != signs[:-1]))
        decision: int | None = None
        tau = len(seq)
        for observed, cumulative in enumerate(cumulative_path, start=1):
            if cumulative <= lower:
                decision = 0
                tau = observed
                break
            if cumulative >= upper:
                decision = 1
                tau = observed
                break
        first = seq.iloc[0]
        records.append(
            {
                "sequence_id": str(sequence_id),
                "source_id": str(first["source_id"]),
                "y": int(first["y"]),
                "decision": decision,
                "tau": int(tau),
                "covered": decision is not None,
                "flips": flip_count / max(len(cumulative_path) - 1, 1),
                "final_u": float(cumulative_path[-1]),
            }
        )
    return pd.DataFrame(records)


def sequence_metrics(results: pd.DataFrame) -> dict[str, float]:
    authentic = results[results["y"] == 0]
    nonreal = results[results["y"] == 1]
    covered_0 = authentic[authentic["covered"]]
    covered_1 = nonreal[nonreal["covered"]]
    cov0 = len(covered_0) / max(len(authentic), 1)
    cov1 = len(covered_1) / max(len(nonreal), 1)
    far = float((covered_1["decision"] == 0).mean()) if len(covered_1) else 1.0
    frr = float((covered_0["decision"] == 1).mean()) if len(covered_0) else 1.0
    return {
        "cov0": cov0,
        "cov1": cov1,
        "far_sel": far,
        "frr_sel": frr,
        "expected_tau": float(results["tau"].mean()),
        "flip_rate": float(results["flips"].mean()),
        "n0": int(len(authentic)),
        "n1": int(len(nonreal)),
        "m0": int(len(covered_0)),
        "m1": int(len(covered_1)),
        "false_accepts": int((covered_1["decision"] == 0).sum()),
    }


def calibrate_thresholds(evidence: pd.DataFrame, cfg: dict) -> tuple[float, float, dict[str, float]]:
    max_frames = int(cfg["max_frames"])
    paths: list[np.ndarray] = []
    labels: list[int] = []
    lengths: list[int] = []
    for _, seq in evidence.groupby("sequence_id", sort=False):
        path = np.cumsum(seq.sort_values("frame_idx")["z"].to_numpy(dtype=float)[:max_frames])
        if len(path) == 0:
            continue
        lengths.append(len(path))
        if len(path) < max_frames:
            path = np.pad(path, (0, max_frames - len(path)), mode="edge")
        paths.append(path)
        labels.append(int(seq["y"].iloc[0]))
    path_matrix = np.vstack(paths)
    label_array = np.asarray(labels, dtype=int)
    length_array = np.asarray(lengths, dtype=int)
    valid_steps = np.arange(max_frames)[None, :] < length_array[:, None]
    max_abs = float(np.max(np.abs(path_matrix)))
    grid_size = int(cfg["threshold_grid_size"])
    magnitudes = np.linspace(max(0.15, max_abs / (grid_size * 2)), max_abs * 0.98, grid_size)
    best: tuple[float, float, dict[str, float]] | None = None
    best_objective = float("inf")
    fallback: tuple[float, float, dict[str, float]] | None = None
    fallback_penalty = float("inf")
    for lower_mag in magnitudes:
        for upper in magnitudes:
            lower = -float(lower_mag)
            accept_hits = (path_matrix <= lower) & valid_steps
            reject_hits = (path_matrix >= upper) & valid_steps
            has_accept = accept_hits.any(axis=1)
            has_reject = reject_hits.any(axis=1)
            first_accept = np.where(has_accept, accept_hits.argmax(axis=1) + 1, max_frames + 1)
            first_reject = np.where(has_reject, reject_hits.argmax(axis=1) + 1, max_frames + 1)
            accept_first = first_accept < first_reject
            reject_first = first_reject < first_accept
            covered = accept_first | reject_first
            decision = np.where(accept_first, 0, np.where(reject_first, 1, -1))
            tau = np.minimum(np.minimum(first_accept, first_reject), length_array)
            mask0 = label_array == 0
            mask1 = ~mask0
            covered0 = covered & mask0
            covered1 = covered & mask1
            metrics = {
                "cov0": float(covered0.sum() / max(mask0.sum(), 1)),
                "cov1": float(covered1.sum() / max(mask1.sum(), 1)),
                "far_sel": float(((decision == 0) & covered1).sum() / max(covered1.sum(), 1)),
                "frr_sel": float(((decision == 1) & covered0).sum() / max(covered0.sum(), 1)),
                "expected_tau": float(tau.mean()),
                "flip_rate": float("nan"),
                "n0": int(mask0.sum()),
                "n1": int(mask1.sum()),
                "m0": int(covered0.sum()),
                "m1": int(covered1.sum()),
                "false_accepts": int(((decision == 0) & covered1).sum()),
            }
            objective = metrics["frr_sel"] + float(cfg["latency_weight"]) * metrics["expected_tau"] / max_frames
            feasible = (
                metrics["cov0"] >= float(cfg["min_coverage"])
                and metrics["cov1"] >= float(cfg["min_coverage"])
                and metrics["far_sel"] <= float(cfg["max_far"])
                and metrics["false_accepts"] <= int(cfg.get("max_calibration_false_accepts", 10**9))
            )
            if feasible and objective < best_objective:
                metrics["calibration_feasible"] = True
                best = (lower, float(upper), metrics)
                best_objective = objective
            violation = (
                max(0.0, float(cfg["min_coverage"]) - metrics["cov0"])
                + max(0.0, float(cfg["min_coverage"]) - metrics["cov1"])
                + 5.0 * max(0.0, metrics["far_sel"] - float(cfg["max_far"]))
                + 0.1 * max(0, metrics["false_accepts"] - int(cfg.get("max_calibration_false_accepts", 10**9)))
                + 0.01 * objective
            )
            if violation < fallback_penalty:
                metrics["calibration_feasible"] = False
                fallback = (lower, float(upper), metrics)
                fallback_penalty = violation
    if best is not None:
        return best
    assert fallback is not None
    return fallback
