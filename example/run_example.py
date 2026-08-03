#!/usr/bin/env python3
"""Run the compact soft-matter example workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tifffile
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from particle_detection import detect_particles  # noqa: E402
from rotational_analysis import (  # noqa: E402
    compute_rotational_dynamics,
    estimate_rotation_center,
)
from structural_analysis import analyze_structure  # noqa: E402


def main() -> int:
    example_dir = Path(__file__).parent
    params = yaml.safe_load((example_dir / "parameters.yml").read_text(encoding="utf-8"))
    out = example_dir / "expected_output"
    out.mkdir(parents=True, exist_ok=True)

    image = tifffile.imread(example_dir / "sample_frame.tif")
    dets, summary = detect_particles(
        image,
        diameter_px=params["detection"]["diameter_px"],
        separation_px=params["detection"]["separation_px"],
        minmass=params["detection"]["minmass"],
        engine=params["detection"]["engine"],
        pixel_size_x_um=params["pixel_size_x_um"],
        pixel_size_y_um=params["pixel_size_y_um"],
    )
    dets.to_csv(out / "detections.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, cmap="gray")
    ax.scatter(dets["x_px"], dets["y_px"], s=12, facecolors="none", edgecolors="r")
    ax.set_title(f"Detections (n={summary['n_particles']})")
    fig.savefig(out / "detection_overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    struct = analyze_structure(
        dets[["x_px", "y_px"]].to_numpy(),
        image.shape,
        pixel_size_x_um=params["pixel_size_x_um"],
        pixel_size_y_um=params["pixel_size_y_um"],
        particle_diameter_um=params["particle_diameter_um"],
        smoothing_shells=params["structure"]["smoothing_shells"],
        include_central_particle_in_smoothing=params["structure"][
            "include_central_particle_in_smoothing"
        ],
        boundary_margin_um=params["structure"]["boundary_margin_um"],
        display_angle_offset_deg=params["structure"]["display_angle_offset_deg"],
    )
    struct.to_csv(out / "structure.csv", index=False)

    tracks = pd.read_csv(example_dir / "sample_tracks.csv")
    center = estimate_rotation_center(
        tracks,
        initial_center_um=(
            params["rotation"]["initial_center_x_um"],
            params["rotation"]["initial_center_y_um"],
        ),
    )
    pd.Series(center).to_json(out / "rotation_center.json")

    results = compute_rotational_dynamics(
        tracks,
        center_x_um=center["optimized_center_x_um"],
        center_y_um=center["optimized_center_y_um"],
        frame_rate_hz=params["frame_rate_hz"],
        radial_bin_width_um=params["rotation"]["radial_bin_width_um"],
        temporal_bin_frames=params["rotation"]["temporal_bin_frames"],
    )
    results["observations"].to_csv(out / "observations.csv", index=False)
    results["per_radial_bin"].to_csv(out / "per_radial_bin.csv", index=False)
    pd.Series(results["summary"]).to_json(out / "rotational_summary.json")

    print(f"Wrote outputs to {out}")
    print(f"Detected particles: {summary['n_particles']}")
    print(f"Median |psi6|: {struct['psi6_magnitude'].median():.3f}")
    print(
        "Rotation center (µm): "
        f"({center['optimized_center_x_um']:.3f}, {center['optimized_center_y_um']:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
