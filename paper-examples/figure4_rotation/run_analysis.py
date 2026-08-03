#!/usr/bin/env python3
"""Calculate and plot angular velocity for four Figure 4 example movies."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from rotational_analysis import paper_reproduction  # noqa: E402


def analyze_movie(example_dir: Path, shared: dict, movie: dict) -> dict:
    """Return one angular velocity and particle-level spread for one movie."""
    tracks = pd.read_parquet(example_dir / movie["tracks_file"])
    acquisition = shared["acquisition"]
    analysis = shared["analysis"]
    result = paper_reproduction(
        tracks,
        center_x_um=movie["rotation_center_um"][0],
        center_y_um=movie["rotation_center_um"][1],
        frame_rate_hz=acquisition["frame_rate_hz"],
        radial_bin_width_um=analysis["radial_bin_width_um"],
        minimum_radial_bin_um=analysis["minimum_radial_bin_um"],
        maximum_radial_bin_um=movie.get(
            "maximum_radial_bin_um", analysis["maximum_radial_bin_um"]
        ),
        start_frame=acquisition["analysis_start_frame"],
        end_frame=acquisition["analysis_end_frame"],
        minimum_track_observations=analysis["minimum_track_observations"],
        x_col="x_um_post_drift",
        y_col="y_um_post_drift",
    )
    particle_summary = result["summary"]["particle_summary"]
    return {
        "panel": movie["panel"],
        "defocus_um": movie["display_defocus_um"],
        "angular_velocity_deg_min": particle_summary["median_angular_velocity_deg_min"],
        "standard_deviation_deg_min": particle_summary[
            "std_angular_velocity_deg_min_across_particles_p5_p95_capped"
        ],
        "n_particles": particle_summary["n_particles_included"],
    }


def plot_angular_velocity(summary: pd.DataFrame, output: Path) -> None:
    """Use the units and visual convention of Figure 4b in the paper."""
    figure, axis = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    axis.errorbar(
        summary["defocus_um"],
        summary["angular_velocity_deg_min"],
        yerr=summary["standard_deviation_deg_min"],
        fmt="o",
        color="black",
        markersize=4.5,
        capsize=2.5,
        elinewidth=1.0,
        zorder=2,
    )
    axis.scatter(
        summary["defocus_um"],
        summary["angular_velocity_deg_min"],
        s=72,
        facecolors="none",
        edgecolors="red",
        linewidths=1.1,
        zorder=3,
    )
    for row in summary.itertuples(index=False):
        label_offset = (-8, 8) if row.panel == "c" else (-8, -15)
        axis.annotate(
            row.panel,
            (row.defocus_um, row.angular_velocity_deg_min),
            xytext=label_offset,
            textcoords="offset points",
            fontsize=10,
        )
    axis.set_xlabel("Defocus (µm)")
    axis.set_ylabel(r"$\langle\omega\rangle$ (deg. min$^{-1}$)")
    axis.set_xlim(-130, -20)
    axis.set_ylim(0, 24)
    axis.set_xticks(range(-130, -19, 10))
    axis.set_yticks(range(0, 25, 3))
    axis.minorticks_on()
    axis.tick_params(which="both", direction="in", top=True, right=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main() -> int:
    example_dir = Path(__file__).resolve().parent
    parameters = yaml.safe_load(
        (example_dir / "parameters.yml").read_text(encoding="utf-8")
    )
    output_dir = example_dir / "expected_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        analyze_movie(example_dir, parameters["shared"], movie)
        for movie in parameters["movies"]
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "angular_velocity.csv", index=False)
    plot_angular_velocity(summary, output_dir / "angular_velocity.png")

    for row in rows:
        print(
            f"Panel {row['panel']}: {row['angular_velocity_deg_min']:.3f} ± "
            f"{row['standard_deviation_deg_min']:.3f} deg/min "
            f"({row['n_particles']} particles)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
