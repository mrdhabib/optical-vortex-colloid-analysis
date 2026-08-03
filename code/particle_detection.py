"""Particle detection using Trackpy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import trackpy as tp

QUALITY_COLUMNS = ("mass", "size", "ecc", "signal", "raw_mass", "ep")


class DetectionError(ValueError):
    """Raised when particle detection fails."""


def _odd_diameter(diameter: int | float) -> int:
    value = int(round(diameter))
    if value < 1:
        raise DetectionError(f"detection diameter must be >= 1, got {diameter}")
    if value % 2 == 0:
        value += 1
    return value


def detect_particles(
    image: np.ndarray,
    *,
    diameter_px: int | float = 9,
    separation_px: int | float = 9,
    minmass: float = 90,
    engine: str = "python",
    pixel_size_x_um: float | None = None,
    pixel_size_y_um: float | None = None,
    frame: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Detect particles in a single grayscale frame.

    Returns a table with pixel (and optional micrometer) coordinates plus
    available Trackpy quality columns, and a short summary dictionary.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise DetectionError(f"Expected 2-D image, got shape {image.shape}")

    diameter = _odd_diameter(diameter_px)
    locate_kwargs = {
        "diameter": diameter,
        "separation": separation_px,
        "minmass": minmass,
    }
    if engine != "auto":
        locate_kwargs["engine"] = engine

    raw = tp.locate(image, **locate_kwargs)
    if raw is None or len(raw) == 0:
        raise DetectionError(
            "No particles detected. Adjust diameter_px, separation_px, or minmass."
        )

    out = pd.DataFrame(index=np.arange(len(raw)))
    out["particle_id"] = np.arange(len(raw), dtype=int)
    out["frame"] = int(frame)
    out["x_px"] = raw["x"].to_numpy(dtype=float)
    out["y_px"] = raw["y"].to_numpy(dtype=float)

    for col in QUALITY_COLUMNS:
        if col in raw.columns:
            out[col] = raw[col].to_numpy()

    if pixel_size_x_um is not None and pixel_size_y_um is not None:
        out["x_um"] = out["x_px"] * float(pixel_size_x_um)
        out["y_um"] = out["y_px"] * float(pixel_size_y_um)

    summary = {
        "n_particles": int(len(out)),
        "frame": int(frame),
        "parameters": {
            "diameter_px": diameter,
            "separation_px": separation_px,
            "minmass": minmass,
            "engine": engine,
        },
        "image_shape": list(image.shape),
    }
    return out, summary
