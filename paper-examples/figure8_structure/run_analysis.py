#!/usr/bin/env python3
"""Reproduce the microscopy, area-fraction, and orientation views of Figure 8."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import yaml
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from particle_detection import detect_particles  # noqa: E402
from structural_analysis import (  # noqa: E402
    analyze_structure,
    voronoi_cell_polygons_um,
)


def analyze_frame(
    path: Path, frame: dict, params: dict, output: Path
) -> tuple[np.ndarray, pd.DataFrame, list, dict]:
    image = np.asarray(tifffile.imread(path))
    if image.ndim == 3:
        image = image[..., 0]
    detections, detection_summary = detect_particles(
        image,
        diameter_px=params["detection"]["diameter_px"],
        separation_px=params["detection"]["separation_px"],
        minmass=params["detection"]["minmass"],
        engine=params["detection"]["engine"],
        pixel_size_x_um=params["pixel_size_x_um"],
        pixel_size_y_um=params["pixel_size_y_um"],
        frame=int(frame["source_index"]),
    )
    structure = analyze_structure(
        detections[["x_px", "y_px"]].to_numpy(),
        image.shape,
        pixel_size_x_um=params["pixel_size_x_um"],
        pixel_size_y_um=params["pixel_size_y_um"],
        particle_diameter_um=params["particle_diameter_um"],
        smoothing_shells=params["structure"]["smoothing_shells"],
        include_central_in_psi6_smoothing=params["structure"][
            "include_central_in_psi6_smoothing"
        ],
        include_central_in_area_fraction_smoothing=params["structure"][
            "include_central_in_area_fraction_smoothing"
        ],
        boundary_margin_um=params["structure"]["boundary_margin_um"],
        display_angle_offset_deg=params["structure"]["display_angle_offset_deg"],
    )
    polygons, _, valid = voronoi_cell_polygons_um(
        structure[["x_um", "y_um"]].to_numpy(),
        image.shape,
        pixel_size_x_um=params["pixel_size_x_um"],
        pixel_size_y_um=params["pixel_size_y_um"],
    )
    structure["voronoi_is_valid"] = valid
    stem = path.stem
    detections.to_parquet(
        output / f"{stem}_detections.parquet", compression="zstd", index=False
    )
    structure.to_parquet(
        output / f"{stem}_structure.parquet", compression="zstd", index=False
    )
    summary = {
        "file": frame["file"],
        "time_min": frame["time_min"],
        "n_particles": int(detection_summary["n_particles"]),
        "median_psi6_magnitude_smoothed": float(
            structure["psi6_smoothed_magnitude"].median()
        ),
        "median_local_area_fraction_smoothed": float(
            structure["local_area_fraction_smoothed"].median()
        ),
    }
    return image, structure, polygons, summary


def add_voronoi(
    ax, polygons: list, values: np.ndarray, *, cmap: str, value_range: list[float]
):
    selected = [
        (polygon, value)
        for polygon, value in zip(polygons, values, strict=True)
        if polygon is not None and np.isfinite(value)
    ]
    collection = PolyCollection(
        [item[0] for item in selected],
        array=np.asarray([item[1] for item in selected]),
        cmap=cmap,
        norm=Normalize(*value_range),
        edgecolors="#202020",
        linewidths=0.12,
    )
    ax.add_collection(collection)
    return collection


def apply_display_crop(ax, params: dict) -> None:
    crop = params["plot"]["display_crop_px"]
    sx, sy = params["pixel_size_x_um"], params["pixel_size_y_um"]
    ax.set_xlim(crop["x_min"] * sx, crop["x_max"] * sx)
    ax.set_ylim(crop["y_max"] * sy, crop["y_min"] * sy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    example_dir = Path(__file__).resolve().parent
    params = yaml.safe_load(
        (example_dir / "parameters.yml").read_text(encoding="utf-8")
    )
    output = example_dir / "expected_output"
    output.mkdir(parents=True, exist_ok=True)

    results = []
    summaries = []
    for frame in params["frames"]:
        result = analyze_frame(example_dir / frame["file"], frame, params, output)
        results.append(result)
        summaries.append(result[3])
        print(f"{frame['label']}: {result[3]['n_particles']} particles")

    figure, axes = plt.subplots(
        3, len(results), figsize=(10.8, 8.4), constrained_layout=True
    )
    area_collection = orientation_collection = None
    for column, ((image, structure, polygons, _), frame) in enumerate(
        zip(results, params["frames"], strict=True)
    ):
        height, width = image.shape
        extent = [
            0,
            width * params["pixel_size_x_um"],
            height * params["pixel_size_y_um"],
            0,
        ]
        axes[0, column].imshow(
            image,
            cmap="gray",
            extent=extent,
            vmin=np.percentile(image, 1),
            vmax=np.percentile(image, 99.7),
        )
        axes[0, column].set_title(frame["label"])
        area_collection = add_voronoi(
            axes[1, column],
            polygons,
            structure["local_area_fraction_smoothed"].to_numpy(),
            cmap="viridis",
            value_range=params["plot"]["local_area_fraction_range"],
        )
        orientation_collection = add_voronoi(
            axes[2, column],
            polygons,
            structure["display_orientation_smoothed_deg"].to_numpy(),
            cmap="hsv",
            value_range=params["plot"]["orientation_range_deg"],
        )
        for row in (1, 2):
            axes[row, column].scatter(
                structure["x_um"], structure["y_um"], s=0.35, c="white", linewidths=0
            )
        for row in range(3):
            apply_display_crop(axes[row, column], params)

    axes[0, 0].set_ylabel("Microscopy")
    axes[1, 0].set_ylabel("Local area fraction")
    axes[2, 0].set_ylabel("Local orientation")
    figure.colorbar(
        area_collection,
        ax=axes[1, :],
        label="Local area fraction",
        shrink=0.78,
        pad=0.015,
    )
    figure.colorbar(
        orientation_collection,
        ax=axes[2, :],
        label="Orientation (degrees)",
        shrink=0.78,
        pad=0.015,
    )
    figure.savefig(output / "figure8_reproduction.png", dpi=220)
    plt.close(figure)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    print(f"Wrote {output / 'figure8_reproduction.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
