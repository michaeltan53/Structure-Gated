from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd


def load_score_plugin(specification: str) -> Callable:
    """Load `package.module:function` without coupling this repo to a detector."""
    if ":" not in specification:
        raise ValueError("plugin must use package.module:function syntax")
    module_name, function_name = specification.split(":", 1)
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    if not callable(function):
        raise TypeError(f"{specification} is not callable")
    return function


def load_npz_score_pair(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    archive = np.load(path)
    if "x_semantic" not in archive or "x_geometry" not in archive:
        raise ValueError("NPZ must contain x_semantic and x_geometry")
    semantic = np.asarray(archive["x_semantic"], dtype=float).reshape(-1)
    geometry = np.asarray(archive["x_geometry"], dtype=float).reshape(-1)
    if len(semantic) != len(geometry):
        raise ValueError("semantic and geometry score arrays must have equal length")
    return semantic, geometry


def merge_external_baseline(frame: pd.DataFrame, score_csv: str | Path, column_name: str) -> pd.DataFrame:
    scores = pd.read_csv(score_csv)
    required = {"sequence_id", "frame_idx", "score"}
    if required - set(scores.columns):
        raise ValueError(f"baseline CSV must contain {sorted(required)}")
    scores = scores.rename(columns={"score": column_name})
    merged = frame.merge(scores, on=["sequence_id", "frame_idx"], how="left", validate="one_to_one")
    if merged[column_name].isna().any():
        missing = merged.loc[merged[column_name].isna(), ["sequence_id", "frame_idx"]].head()
        raise ValueError(f"baseline scores are incomplete; first missing rows:\n{missing}")
    return merged

