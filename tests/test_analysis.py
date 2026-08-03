"""Tests for soft-matter particle analysis."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from particle_detection import DetectionError, detect_particles  # noqa: E402
from rotational_analysis import (  # noqa: E402
    compute_paper_reproduction_angular_velocity,
    compute_rotational_dynamics,
    estimate_rotation_center,
    paper_style_angular_velocity_summary,
    particle_angular_velocity_summary,
    select_radial_bins,
)
from structural_analysis import (  # noqa: E402
    analyze_structure,
    display_orientation,
    local_area_fraction,
    orientation_from_psi6,
    smooth_scalar_field,
    voronoi_cell_polygons_um,
)
from trajectory_tracking import (  # noqa: E402
    compute_and_subtract_drift,
    link_trajectories,
)


def hex_lattice_um(
    n: int = 8,
    spacing_um: float = 10.0,
    origin_um: float = 30.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Perfect hexagonal lattice in physical micrometers."""
    pts = []
    for j in range(n):
        for i in range(n):
            x = origin_um + i * spacing_um + (0.5 * spacing_um if j % 2 else 0.0)
            y = origin_um + j * spacing_um * np.sqrt(3) / 2
            pts.append((x, y))
    positions = np.asarray(pts, dtype=float)
    if abs(angle_deg) > 0:
        rad = np.deg2rad(angle_deg)
        c, s = np.cos(rad), np.sin(rad)
        rot = np.array([[c, -s], [s, c]])
        center = positions.mean(axis=0)
        positions = (positions - center) @ rot.T + center
    return positions


def test_perfect_hex_psi6_isotropic():
    positions_um = hex_lattice_um()
    # Isotropic 1 µm/pixel: px == um
    df = analyze_structure(
        positions_um,
        (200, 200),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        particle_diameter_um=3.0,
        boundary_margin_um=0.0,
    )
    interior = ~df["is_boundary"]
    assert df.loc[interior, "psi6_magnitude"].median() > 0.9


def test_anisotropic_hex_lattice_preserves_psi6_and_orientation():
    """Physical hex lattice viewed through anisotropic pixels must stay ordered."""
    angle_deg = 15.0
    positions_um = hex_lattice_um(angle_deg=angle_deg)
    pixel_size_x_um = 1.0
    pixel_size_y_um = 2.0
    positions_px = np.column_stack(
        [
            positions_um[:, 0] / pixel_size_x_um,
            positions_um[:, 1] / pixel_size_y_um,
        ]
    )
    # Image large enough to contain all particles in pixel space
    image_shape = (
        int(np.ceil(positions_px[:, 1].max()) + 20),
        int(np.ceil(positions_px[:, 0].max()) + 20),
    )

    df = analyze_structure(
        positions_px,
        image_shape,
        pixel_size_x_um=pixel_size_x_um,
        pixel_size_y_um=pixel_size_y_um,
        particle_diameter_um=3.0,
        boundary_margin_um=0.0,
        display_angle_offset_deg=30.0,
    )
    interior = ~df["is_boundary"]
    assert df.loc[interior, "psi6_magnitude"].median() > 0.9

    median_orient = float(np.median(df.loc[interior, "orientation_deg"]))
    expected = angle_deg % 60
    delta = min(abs(median_orient - expected), 60 - abs(median_orient - expected))
    assert delta < 5.0

    np.testing.assert_allclose(
        df["orientation_deg"],
        orientation_from_psi6(
            df["psi6_real"].to_numpy() + 1j * df["psi6_imag"].to_numpy()
        ),
    )
    assert "display_orientation_deg" in df.columns
    np.testing.assert_allclose(
        df["display_orientation_deg"],
        display_orientation(df["orientation_deg"], 30.0),
    )
    assert "voronoi_area_um2" in df.columns
    assert np.isfinite(df.loc[df["voronoi_is_valid"], "voronoi_area_um2"]).all()
    assert "voronoi_area_px2" not in df.columns


def test_display_offset_does_not_change_science():
    positions = hex_lattice_um()
    df0 = analyze_structure(
        positions,
        (200, 200),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        particle_diameter_um=3.0,
        display_angle_offset_deg=0.0,
    )
    df30 = analyze_structure(
        positions,
        (200, 200),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        particle_diameter_um=3.0,
        display_angle_offset_deg=30.0,
    )
    np.testing.assert_allclose(df0["orientation_deg"], df30["orientation_deg"])


def test_area_fraction_and_invalid_cells():
    frac = local_area_fraction(np.array([10.0, np.nan, 0.0]), particle_diameter_um=2.0)
    assert np.isclose(frac[0], np.pi / 10.0)
    assert np.isnan(frac[1]) and np.isnan(frac[2])


def test_detection_on_example():
    image = tifffile.imread(ROOT / "example" / "sample_frame.tif")
    dets, summary = detect_particles(
        image,
        diameter_px=11,
        separation_px=9,
        minmass=50,
        engine="python",
        pixel_size_x_um=0.277,
        pixel_size_y_um=0.277,
    )
    assert summary["n_particles"] > 20
    assert {"x_px", "y_px", "x_um", "y_um"} <= set(dets.columns)


def test_empty_detection_raises():
    with pytest.raises(DetectionError):
        detect_particles(np.zeros((32, 32)), diameter_px=9, minmass=1e9)


def test_linking_and_drift():
    rows = []
    for p in range(4):
        for f in range(15):
            rows.append(
                {"frame": f, "x_px": 10.0 * p + 0.05 * f, "y_px": 10.0 * p + 0.02 * f}
            )
    linked = link_trajectories(pd.DataFrame(rows), search_range_px=5, memory_frames=2)
    corrected, drift = compute_and_subtract_drift(linked)
    assert {"x_px_pre_drift", "x_px_post_drift"} <= set(corrected.columns)
    assert "drift_x_px" in drift.columns


def test_rotation_center_and_skipped_frames():
    tracks = pd.read_csv(ROOT / "example" / "sample_tracks.csv")
    center = estimate_rotation_center(tracks, initial_center_um=(25.0, 25.0))
    assert center["success"]
    assert abs(center["optimized_center_x_um"] - 27.7) < 2.0

    results = compute_rotational_dynamics(
        tracks,
        center_x_um=27.7,
        center_y_um=27.7,
        frame_rate_hz=2.0,
        radial_bin_width_um=7.0,
        temporal_bin_frames=5,
    )
    first = results["observations"].groupby("particle").head(1)
    assert first["angular_velocity_rad_s"].isna().all()
    p0 = results["observations"][results["observations"]["particle"] == 0]
    gap = p0[p0["frame"] == 11]
    assert gap["delta_frame"].iloc[0] == 2


def test_first_velocity_not_zero():
    df = pd.DataFrame(
        {
            "particle": [0, 0, 0],
            "frame": [0, 1, 2],
            "x_um": [1.0, 0.0, -1.0],
            "y_um": [0.0, 1.0, 0.0],
        }
    )
    results = compute_rotational_dynamics(
        df, center_x_um=0.0, center_y_um=0.0, frame_rate_hz=1.0
    )
    assert np.isnan(results["observations"].loc[0, "angular_velocity_rad_s"])
    assert results["summary"]["n_observations_valid_velocity"] == 2


def test_orientation_helper():
    psi6 = np.exp(6j * np.deg2rad(12.0))
    assert np.isclose(orientation_from_psi6(psi6), 12.0 % 60, atol=1e-6)


def test_scalar_smoothing_and_nan_handling():
    positions = hex_lattice_um(n=6)
    tri = Delaunay(positions)
    values = np.linspace(0.2, 0.8, len(positions))
    values[0] = np.nan
    smoothed = smooth_scalar_field(values, tri, n_shells=1, include_central=True)
    assert smoothed.shape == values.shape
    assert np.isnan(values[0])
    assert np.isfinite(smoothed[1:]).all()
    # Neighbour average around a NaN centre should still be finite when neighbours exist.
    assert np.isfinite(smoothed[0])


def test_boundary_voronoi_cells_are_clipped_and_valid():
    positions = np.array([[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [5.0, 5.0]])
    polygons, areas, valid = voronoi_cell_polygons_um(
        positions,
        (10, 10),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
    )
    assert valid.all()
    assert all(polygon is not None for polygon in polygons)
    assert np.isclose(areas.sum(), 100.0)
    for polygon in polygons:
        assert np.asarray(polygon)[:, 0].min() >= 0.0
        assert np.asarray(polygon)[:, 0].max() <= 10.0
        assert np.asarray(polygon)[:, 1].min() >= 0.0
        assert np.asarray(polygon)[:, 1].max() <= 10.0


def test_raw_and_smoothed_fields_are_separate():
    positions = hex_lattice_um()
    df = analyze_structure(
        positions,
        (200, 200),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        particle_diameter_um=3.0,
        smoothing_shells=2,
        include_central_in_psi6_smoothing=False,
        include_central_in_area_fraction_smoothing=False,
    )
    assert "local_area_fraction" in df.columns
    assert "local_area_fraction_smoothed" in df.columns
    assert "orientation_deg" in df.columns
    assert "orientation_smoothed_deg" in df.columns
    assert "psi6_magnitude" in df.columns
    assert "psi6_smoothed_magnitude" in df.columns
    # Raw columns must remain present and not be identical aliases of smoothed.
    assert (
        not np.allclose(
            df["local_area_fraction"].fillna(-1),
            df["local_area_fraction_smoothed"].fillna(-1),
        )
        or df["local_area_fraction"].isna().any()
    )


def test_two_shell_smoothing_excludes_centre():
    """First+second shells; centre excluded for ψ₆ and area fraction."""
    positions = hex_lattice_um(n=7)
    tri = Delaunay(positions)
    values = np.arange(len(positions), dtype=float)
    # Mark the centre particle with an extreme value that must not enter the average.
    centre = int(np.argmin(np.sum((positions - positions.mean(axis=0)) ** 2, axis=1)))
    values[centre] = 1.0e6
    smoothed = smooth_scalar_field(values, tri, n_shells=2, include_central=False)
    # Neighbour average at the centre must ignore the 1e6 self value.
    assert smoothed[centre] < 1.0e5
    # rebuild expected membership via library neighbour_shells
    from structural_analysis import neighbor_shells

    expected_members = neighbor_shells(tri, centre, 2)
    assert centre not in expected_members
    expected = float(np.nanmean(values[list(expected_members)]))
    assert np.isclose(smoothed[centre], expected)

    df = analyze_structure(
        positions,
        (200, 200),
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        particle_diameter_um=3.0,
        smoothing_shells=2,
        include_central_in_psi6_smoothing=False,
        include_central_in_area_fraction_smoothing=False,
    )
    assert "local_area_fraction" in df.columns
    assert "local_area_fraction_smoothed" in df.columns
    assert "psi6_smoothed_magnitude" in df.columns


def test_figure8_right_field_data_and_parameters():
    """Prepared TIFFs are the checksummed right field used by the manuscript."""
    example_dir = ROOT / "paper-examples" / "figure8_structure"
    field_path = (
        ROOT
        / "paper-examples"
        / "figure8_structure"
        / "raw"
        / "time_000min_right_field.tif"
    )
    if not field_path.exists():
        pytest.skip("Figure 8 data not present")
    image = tifffile.imread(field_path)
    assert image.shape == (714, 661)
    assert image.dtype == np.uint8
    provenance = pd.read_csv(example_dir / "raw" / "data_provenance.csv")
    assert set(provenance["x_min_px"]) == {661}
    assert set(provenance["x_max_px"]) == {1322}
    expected_hash = provenance.loc[
        provenance["prepared_filename"] == field_path.name, "prepared_sha256"
    ].iloc[0]
    assert hashlib.sha256(field_path.read_bytes()).hexdigest() == expected_hash
    params = yaml.safe_load((example_dir / "parameters.yml").read_text())
    assert params["particle_diameter_um"] == 2.84
    assert params["structure"]["include_central_in_psi6_smoothing"] is False
    assert params["structure"]["include_central_in_area_fraction_smoothing"] is True
    assert params["plot"]["local_area_fraction_range"] == [0.4, 0.8]


def test_pixel_to_micrometre_restoration():
    px = 0.277
    tracks = pd.DataFrame(
        {
            "x_px_pre_drift": [10.0, 20.0],
            "y_px_pre_drift": [5.0, 15.0],
            "x_px_post_drift": [10.5, 20.5],
            "y_px_post_drift": [5.5, 15.5],
        }
    )
    restored = tracks.copy()
    restored["x_um_post_drift"] = restored["x_px_post_drift"] * px
    restored["y_um_post_drift"] = restored["y_px_post_drift"] * px
    np.testing.assert_allclose(restored["x_um_post_drift"], [10.5 * px, 20.5 * px])
    np.testing.assert_allclose(restored["y_um_post_drift"], [5.5 * px, 15.5 * px])


def test_radial_selection_literal_semantics():
    from rotational_analysis import select_radial_range

    obs = pd.DataFrame(
        {
            "particle": [0, 0, 0, 1],
            "radius_um": [1.5, 2.0, 60.0, 60.1],
            "angular_velocity_deg_s": [1.0, 2.0, 3.0, 4.0],
        }
    )
    selected, info = select_radial_range(
        obs, minimum_radius_um=2.0, maximum_radius_um=60.0
    )
    assert set(selected["radius_um"]) == {2.0, 60.0}
    assert info["minimum_radius_um"] == 2.0
    assert info["maximum_radius_um"] == 60.0


def test_skipped_frame_timing_uses_delta_frame():
    df = pd.DataFrame(
        {
            "particle": [0, 0, 0],
            "frame": [0, 2, 3],
            "x_um": [1.0, 0.0, -1.0],
            "y_um": [0.0, 1.0, 0.0],
        }
    )
    results = compute_rotational_dynamics(
        df, center_x_um=0.0, center_y_um=0.0, frame_rate_hz=2.0
    )
    obs = results["observations"]
    assert obs.loc[0, "delta_frame"] != obs.loc[0, "delta_frame"]  # NaN
    assert obs.loc[1, "delta_frame"] == 2
    assert np.isclose(obs.loc[1, "delta_time_s"], 1.0)
    assert obs.loc[2, "delta_frame"] == 1
    assert np.isclose(obs.loc[2, "delta_time_s"], 0.5)


def test_radial_selection_and_paper_style_summary():
    tracks = pd.read_csv(ROOT / "example" / "sample_tracks.csv")
    results = compute_rotational_dynamics(
        tracks,
        center_x_um=27.7,
        center_y_um=27.7,
        frame_rate_hz=2.0,
        minimum_radius_um=5.0,
        maximum_radius_um=40.0,
    )
    assert results["summary"]["minimum_radius_um"] == 5.0
    assert results["summary"]["maximum_radius_um"] == 40.0
    assert "paper_style" in results["summary"]
    assert "mean_angular_velocity_deg_min" in results["summary"]["paper_style"]
    paper = paper_style_angular_velocity_summary(results["per_particle"])
    assert paper["n_particles_included"] == len(results["per_particle"])


def test_radial_bin_selection_is_not_literal_radius():
    obs = pd.DataFrame(
        {
            "particle": [0, 0, 1, 1, 2],
            "radial_bin_um": [0.0, 21.0, 28.0, 7.0, 14.0],
            "radius_um": [3.0, 27.5, 30.0, 10.0, 18.0],
        }
    )
    selected, info = select_radial_bins(
        obs, minimum_radial_bin_um=0.0, maximum_radial_bin_um=25.0
    )
    assert set(selected["radial_bin_um"]) == {0.0, 7.0, 14.0, 21.0}
    assert 28.0 not in set(selected["radial_bin_um"])
    assert info["accepted_radial_bin_labels_um"] == [0.0, 7.0, 14.0, 21.0]


def test_paper_reproduction_fills_first_difference_with_zero():
    df = pd.DataFrame(
        {
            "particle": [0, 0, 0],
            "frame": [0, 1, 2],
            "x_um": [1.0, 0.0, -1.0],
            "y_um": [0.0, 1.0, 0.0],
        }
    )
    results = compute_paper_reproduction_angular_velocity(
        df,
        center_x_um=0.0,
        center_y_um=0.0,
        frame_rate_hz=1.0,
        minimum_track_observations=2,
        maximum_radial_bin_um=25.0,
    )
    assert results["observations"].loc[0, "angular_velocity_rad_s"] == 0.0
    assert results["summary"]["analysis_mode"] == "paper_reproduction"


def test_figure4_paper_reproduction_within_one_percent():
    """Figure 4 example values must remain within 1% of the checked results."""
    fig4 = ROOT / "paper-examples" / "figure4_rotation"
    params = yaml.safe_load((fig4 / "parameters.yml").read_text())
    shared = params["shared"]
    expected_deg_s = {"c": 0.01308, "d": 0.06342, "e": 0.27665, "f": 0.37541}
    for movie in params["movies"]:
        panel = movie["panel"]
        tracks_path = fig4 / movie["tracks_file"]
        if not tracks_path.exists():
            pytest.skip(f"Figure 4 tracks missing for panel {panel}")
        tracks = pd.read_parquet(tracks_path)
        cx, cy = movie["rotation_center_um"]
        acquisition = shared["acquisition"]
        analysis = shared["analysis"]
        result = compute_paper_reproduction_angular_velocity(
            tracks,
            center_x_um=cx,
            center_y_um=cy,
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
        calculated = result["summary"]["particle_summary"][
            "median_angular_velocity_deg_s"
        ]
        expected = expected_deg_s[panel]
        rel_err = abs(calculated - expected) / expected
        assert rel_err <= 0.01, (
            f"Panel {panel}: calculated {calculated} vs expected {expected} "
            f"({rel_err * 100:.3f}% > 1%)"
        )
        assert (
            result["summary"]["particle_summary"][
                "std_angular_velocity_deg_s_across_particles_p5_p95_capped"
            ]
            is not None
        )


def test_figure4_compact_schema():
    fig4 = ROOT / "paper-examples" / "figure4_rotation" / "data"
    paths = sorted(fig4.glob("z*_tracks_analysis_ready.parquet"))
    if not paths:
        pytest.skip("Figure 4 tracks missing")
    assert len(paths) == 4
    for path in paths:
        tracks = pd.read_parquet(path)
        assert list(tracks.columns) == [
            "frame",
            "particle",
            "x_um_post_drift",
            "y_um_post_drift",
        ]
        assert str(tracks["frame"].dtype) == "uint16"
        assert str(tracks["particle"].dtype) == "uint32"
        assert str(tracks["x_um_post_drift"].dtype) == "float32"


def test_figure4_public_output_has_one_value_and_spread_per_movie():
    output = (
        ROOT
        / "paper-examples"
        / "figure4_rotation"
        / "expected_output"
        / "angular_velocity.csv"
    )
    if not output.exists():
        pytest.skip("Figure 4 output has not been generated")
    summary = pd.read_csv(output)
    assert list(summary.columns) == [
        "panel",
        "defocus_um",
        "angular_velocity_deg_min",
        "standard_deviation_deg_min",
        "n_particles",
    ]
    assert list(summary["panel"]) == ["c", "d", "e", "f"]
    assert (summary["standard_deviation_deg_min"] > 0).all()
    panel_f = summary.loc[summary["panel"] == "f"].iloc[0]
    assert np.isclose(panel_f["standard_deviation_deg_min"], 0.8425, rtol=0.01)


def test_particle_summary_reports_median_and_capped_std():
    per = pd.DataFrame({"mean_angular_velocity_deg_s": [0.01, 0.02, 0.03, 0.04, 1.0]})
    summary = particle_angular_velocity_summary(per, reported_aggregate="median")
    assert summary["reported_aggregate"] == "median"
    assert np.isclose(summary["median_angular_velocity_deg_s"], 0.03)
    assert (
        summary["std_angular_velocity_deg_s_across_particles_p5_p95_capped"] is not None
    )
