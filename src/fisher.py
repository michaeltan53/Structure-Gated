from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FisherProfiles:
    table: pd.DataFrame
    centers: np.ndarray


def isotonic_increasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    levels: list[float] = []
    masses: list[float] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, (value, mass) in enumerate(zip(y, w, strict=True)):
        levels.append(float(value))
        masses.append(float(max(mass, 1e-12)))
        starts.append(index)
        ends.append(index + 1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            new_mass = masses[-2] + masses[-1]
            new_level = (levels[-2] * masses[-2] + levels[-1] * masses[-1]) / new_mass
            levels[-2:] = [new_level]
            masses[-2:] = [new_mass]
            ends[-2:] = [ends[-1]]
            starts.pop()
    result = np.empty_like(y)
    for level, start, end in zip(levels, starts, ends, strict=True):
        result[start:end] = level
    return result


def estimate_fisher_profiles(
    frame: pd.DataFrame,
    degradation_types: list[str],
    n_bins: int,
    min_count: int,
    j_min: float,
) -> FisherProfiles:
    centers = (np.arange(n_bins) + 0.5) / n_bins
    work = frame.copy()
    work["state_bin"] = np.minimum((work["s_true"].to_numpy() * n_bins).astype(int), n_bins - 1)
    records: list[dict] = []
    for kind in degradation_types:
        typed = work[work["degradation_type"] == kind]
        for state_bin, center in enumerate(centers):
            cell = typed[typed["state_bin"] == state_bin]
            record = {"degradation_type": kind, "state_bin": state_bin, "s": center}
            valid = True
            for branch, column in (("s", "x_semantic"), ("g", "x_geometry")):
                authentic = cell[cell["y"] == 0][column].to_numpy(dtype=float)
                nonreal = cell[cell["y"] == 1][column].to_numpy(dtype=float)
                if min(len(authentic), len(nonreal)) < min_count:
                    valid = False
                    delta = np.nan
                    variance = np.nan
                    fisher = np.nan
                else:
                    delta = float(nonreal.mean() - authentic.mean())
                    variance = float(0.5 * (authentic.var(ddof=1) + nonreal.var(ddof=1)))
                    fisher = abs(delta) / max(variance, 1e-8)
                record[f"delta_{branch}"] = delta
                record[f"v_{branch}"] = variance
                record[f"j_{branch}"] = fisher
                record[f"n_{branch}_0"] = len(authentic)
                record[f"n_{branch}_1"] = len(nonreal)
            record["valid"] = valid and record["j_s"] >= j_min
            record["q"] = record["j_g"] / record["j_s"] if record["valid"] else np.nan
            records.append(record)
    table = pd.DataFrame(records)
    for kind in degradation_types:
        mask = table["degradation_type"] == kind
        q = table.loc[mask, "q"].to_numpy(dtype=float)
        if np.isnan(q).all():
            table.loc[mask, "q"] = 1.0
        else:
            good = np.flatnonzero(np.isfinite(q))
            table.loc[mask, "q"] = np.interp(np.arange(len(q)), good, q[good])
    table["w_diag"] = table["q"] / (1.0 + table["q"])
    table["fit_weight"] = table[["n_s_0", "n_s_1", "n_g_0", "n_g_1"]].min(axis=1).clip(lower=1)
    return FisherProfiles(table=table, centers=centers)


def monotonic_deviation(values: np.ndarray) -> tuple[float, np.ndarray]:
    projection = isotonic_increasing(np.asarray(values, dtype=float))
    return float(np.max(np.abs(values - projection))), projection


def fisher_value(w: np.ndarray, delta_s: np.ndarray, delta_g: np.ndarray, v_s: np.ndarray, v_g: np.ndarray, c: np.ndarray | float = 0.0) -> np.ndarray:
    numerator = ((1.0 - w) * delta_s + w * delta_g) ** 2
    denominator = (1.0 - w) ** 2 * v_s + w**2 * v_g + 2.0 * w * (1.0 - w) * c
    return numerator / np.maximum(denominator, 1e-12)
