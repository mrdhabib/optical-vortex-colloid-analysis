"""Trajectory linking and drift correction."""

from __future__ import annotations

import pandas as pd
import trackpy as tp


class TrackingError(ValueError):
    """Raised for invalid tracking inputs."""


def link_trajectories(
    detections: pd.DataFrame,
    *,
    search_range_px: float = 9.0,
    memory_frames: int = 3,
) -> pd.DataFrame:
    """Link detections into trajectories. Requires columns frame, x_px, y_px."""
    if detections is None or len(detections) == 0:
        raise TrackingError("Detection table is empty")
    missing = [c for c in ("frame", "x_px", "y_px") if c not in detections.columns]
    if missing:
        raise TrackingError(f"Detection table missing required columns: {missing}")

    work = detections.sort_values(["frame", "y_px", "x_px"], kind="mergesort").reset_index(
        drop=True
    )
    link_input = work.rename(columns={"x_px": "x", "y_px": "y"})
    linked = tp.link(link_input, search_range=search_range_px, memory=memory_frames)
    linked = linked.rename(columns={"x": "x_px", "y": "y_px"})
    return linked.sort_values(["particle", "frame"], kind="mergesort").reset_index(drop=True)


def compute_and_subtract_drift(linked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute drift; keep distinct pre-drift and post-drift coordinate columns."""
    if "particle" not in linked.columns:
        raise TrackingError("Linked table must contain a 'particle' column")

    work = linked.sort_values(["particle", "frame"], kind="mergesort").reset_index(drop=True)
    work["x_px_pre_drift"] = work["x_px"]
    work["y_px_pre_drift"] = work["y_px"]

    drift_input = work.rename(columns={"x_px": "x", "y_px": "y"}).reset_index(drop=True)
    drift = tp.compute_drift(drift_input[["x", "y", "frame", "particle"]])
    corrected = tp.subtract_drift(
        drift_input[["x", "y", "frame", "particle"]].copy(),
        drift,
    ).reset_index(drop=True)
    if "particle" not in corrected.columns or "frame" not in corrected.columns:
        corrected = corrected.reset_index()
    corrected = corrected.sort_values(["particle", "frame"], kind="mergesort").reset_index(
        drop=True
    )
    work = work.sort_values(["particle", "frame"], kind="mergesort").reset_index(drop=True)
    if len(corrected) != len(work):
        raise TrackingError(
            f"Drift correction changed row count ({len(work)} -> {len(corrected)})."
        )
    work["x_px_post_drift"] = corrected["x"].to_numpy()
    work["y_px_post_drift"] = corrected["y"].to_numpy()
    work["x_px"] = work["x_px_post_drift"]
    work["y_px"] = work["y_px_post_drift"]

    drift_out = drift.reset_index()
    if "frame" not in drift_out.columns:
        drift_out = drift_out.rename(columns={drift_out.columns[0]: "frame"})
    drift_out = drift_out.rename(columns={"x": "drift_x_px", "y": "drift_y_px"})
    return work, drift_out


def add_micrometer_columns(
    tracks: pd.DataFrame,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    *,
    x_col: str = "x_px",
    y_col: str = "y_px",
    x_um_col: str = "x_um",
    y_um_col: str = "y_um",
) -> pd.DataFrame:
    """Add micrometer columns without overwriting pixel coordinates."""
    if pixel_size_x_um <= 0 or pixel_size_y_um <= 0:
        raise TrackingError("pixel sizes must be positive")
    out = tracks.copy()
    out[x_um_col] = out[x_col] * float(pixel_size_x_um)
    out[y_um_col] = out[y_col] * float(pixel_size_y_um)
    return out


def add_pre_post_drift_micrometer_columns(
    tracks: pd.DataFrame,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> pd.DataFrame:
    """Add distinct pre/post-drift micrometer columns from pixel columns."""
    required = {
        "x_px_pre_drift",
        "y_px_pre_drift",
        "x_px_post_drift",
        "y_px_post_drift",
    }
    missing = required - set(tracks.columns)
    if missing:
        raise TrackingError(f"Tracks missing columns: {sorted(missing)}")
    out = tracks.copy()
    out["x_um_pre_drift"] = out["x_px_pre_drift"] * float(pixel_size_x_um)
    out["y_um_pre_drift"] = out["y_px_pre_drift"] * float(pixel_size_y_um)
    out["x_um_post_drift"] = out["x_px_post_drift"] * float(pixel_size_x_um)
    out["y_um_post_drift"] = out["y_px_post_drift"] * float(pixel_size_y_um)
    # Keep generic x_um/y_um aligned with the post-drift analysis coordinates.
    out["x_um"] = out["x_um_post_drift"]
    out["y_um"] = out["y_um_post_drift"]
    return out


def filter_short_tracks(
    tracks: pd.DataFrame,
    minimum_track_length_frames: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter short trajectories; return (filtered, length summary)."""
    if minimum_track_length_frames < 1:
        raise TrackingError("minimum_track_length_frames must be >= 1")
    lengths = tracks.groupby("particle")["frame"].nunique().rename("n_frames")
    summary = lengths.reset_index()
    summary["kept"] = summary["n_frames"] >= minimum_track_length_frames
    keep_ids = summary.loc[summary["kept"], "particle"]
    filtered = tracks[tracks["particle"].isin(keep_ids)].copy()
    filtered = filtered.sort_values(["particle", "frame"], kind="mergesort").reset_index(
        drop=True
    )
    return filtered, summary
