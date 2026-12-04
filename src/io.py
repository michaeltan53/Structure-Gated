from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, cls=NumpyJSONEncoder),
        encoding="utf-8",
    )


def write_run_metadata(path: str | Path, experiment: str, config: dict[str, Any], frame: pd.DataFrame) -> None:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, cls=NumpyJSONEncoder).encode("utf-8")
    fingerprint_columns = [
        "sequence_id", "source_id", "split", "frame_idx", "y", "degradation_type",
        "s_true", "s_hat", "type_hat", "type_confidence", "x_semantic", "x_geometry",
    ]
    row_hashes = pd.util.hash_pandas_object(frame[fingerprint_columns], index=False).to_numpy(dtype=np.uint64)
    split_counts = frame.groupby("split")["sequence_id"].nunique().to_dict()
    write_json(
        path,
        {
            "experiment": experiment,
            "config_sha256": hashlib.sha256(canonical).hexdigest(),
            "frame_manifest_sha256": hashlib.sha256(row_hashes.tobytes()).hexdigest(),
            "data_mode": config["data"]["mode"],
            "n_frames": len(frame),
            "n_sequences": frame["sequence_id"].nunique(),
            "sequences_by_split": split_counts,
            "source_disjoint_checked": True,
            "certification_one_trajectory_per_source_checked": True,
        },
    )


def load_frame_data(config: dict[str, Any], seed: int) -> pd.DataFrame:
    data_cfg = config["data"]
    if data_cfg["mode"] == "synthetic":
        from .synthetic import generate_dataset

        return generate_dataset(config, seed)
    if data_cfg["mode"] == "csv":
        frame = pd.read_csv(data_cfg["csv_path"])
        validate_frame_data(frame, require_all_splits=True, degradation_types=list(data_cfg["degradation_types"]))
        return frame
    raise ValueError(f"unknown data.mode: {data_cfg['mode']}")


REQUIRED_COLUMNS = {
    "sequence_id",
    "source_id",
    "split",
    "frame_idx",
    "y",
    "degradation_type",
    "s_true",
    "s_hat",
    "type_hat",
    "type_confidence",
    "x_semantic",
    "x_geometry",
}


def validate_frame_data(
    frame: pd.DataFrame,
    require_all_splits: bool = False,
    degradation_types: list[str] | None = None,
) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame["sequence_id"].isna().any() or frame["source_id"].isna().any():
        raise ValueError("sequence_id and source_id cannot be null")
    if not set(frame["y"].unique()).issubset({0, 1}):
        raise ValueError("y must be 0 (H0) or 1 (H1)")
    if not frame["s_true"].between(0, 1).all() or not frame["s_hat"].between(0, 1).all():
        raise ValueError("s_true and s_hat must lie in [0,1]")
    if not frame["type_confidence"].between(0, 1).all():
        raise ValueError("type_confidence must lie in [0,1]")
    numeric = ["frame_idx", "y", "s_true", "s_hat", "type_confidence", "x_semantic", "x_geometry"]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("numeric input columns must be finite")
    frame_indices = frame["frame_idx"].to_numpy(dtype=float)
    if (frame_indices < 0).any() or not np.equal(frame_indices, np.floor(frame_indices)).all():
        raise ValueError("frame_idx must contain non-negative integers")
    if degradation_types is not None:
        unknown = set(frame["degradation_type"].astype(str).unique()) - set(map(str, degradation_types))
        if unknown:
            raise ValueError(f"unknown degradation_type values: {sorted(unknown)}")
    duplicated = frame.duplicated(["sequence_id", "frame_idx"])
    if duplicated.any():
        raise ValueError("duplicate (sequence_id, frame_idx) rows")
    sequence_splits = frame.groupby("sequence_id")["split"].nunique()
    if (sequence_splits > 1).any():
        raise ValueError("a sequence cannot cross splits")
    for column in ("source_id", "y", "degradation_type"):
        inconsistent = frame.groupby("sequence_id")[column].nunique(dropna=False)
        if (inconsistent > 1).any():
            raise ValueError(f"{column} must be constant within each sequence")
    source_splits = frame.groupby("source_id")["split"].nunique()
    if (source_splits > 1).any():
        raise ValueError("a source cannot cross splits")
    cert = frame[frame["split"] == "certification"]
    if not cert.empty and cert.groupby("source_id")["sequence_id"].nunique().max() > 1:
        raise ValueError("certification permits at most one trajectory per source_id")
    if "generator_id" in frame.columns:
        generator_splits = frame.dropna(subset=["generator_id"]).groupby("generator_id")["split"].nunique()
        if (generator_splits > 1).any():
            raise ValueError("generator_id cannot cross splits (generator-disjoint protocol)")
    if require_all_splits:
        required = {"train", "calibration", "test", "certification"}
        absent = required - set(frame["split"].unique())
        if absent:
            raise ValueError(f"missing required splits: {sorted(absent)}")
        per_split_labels = frame.groupby("split")["y"].nunique()
        unbalanced = [split for split in required if per_split_labels.get(split, 0) != 2]
        if unbalanced:
            raise ValueError(f"every required split must contain both labels: {sorted(unbalanced)}")
