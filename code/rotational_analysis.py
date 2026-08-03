"""Rotation-center estimation and rotational dynamics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class RotationError(ValueError):
    """Raised for invalid rotation analysis inputs."""


def rotation_center_cost(center: np.ndarray, tracks: pd.DataFrame) -> float:
    """Sum of residual variances of unwrapped angle vs frame linear fits."""
    cx, cy = center
    costs: list[float] = []
    for _, group in tracks.groupby("particle"):
        group = group.sort_values("frame", kind="mergesort")
        if len(group) < 2:
            continue
        x = group["x_um"].to_numpy() - cx
        y = group["y_um"].to_numpy() - cy
        theta = np.unwrap(np.arctan2(y, x))
        t = group["frame"].to_numpy(dtype=float)
        coeffs = np.polyfit(t, theta, 1)
        residuals = theta - np.polyval(coeffs, t)
        costs.append(float(np.var(residuals)))
    if not costs:
        return np.inf
    return float(np.sum(costs))


def estimate_rotation_center(
    tracks: pd.DataFrame,
    *,
    initial_center_um: tuple[float, float] | None = None,
    x_col: str = "x_um",
    y_col: str = "y_um",
) -> dict:
    """Estimate rotation center by minimizing angular-residual variance."""
    required = {"particle", "frame", x_col, y_col}
    missing = required - set(tracks.columns)
    if missing:
        raise RotationError(f"Tracks missing columns: {sorted(missing)}")

    work = tracks[["particle", "frame", x_col, y_col]].copy()
    work = work.rename(columns={x_col: "x_um", y_col: "y_um"})
    work = work.sort_values(["particle", "frame"], kind="mergesort")
    n_traj = work["particle"].nunique()

    if initial_center_um is None:
        approx = np.array([work["x_um"].mean(), work["y_um"].mean()], dtype=float)
    else:
        approx = np.asarray(initial_center_um, dtype=float)

    result = minimize(rotation_center_cost, approx, args=(work,), method="Nelder-Mead")
    optimized = np.asarray(result.x, dtype=float)
    return {
        "approximate_center_x_um": float(approx[0]),
        "approximate_center_y_um": float(approx[1]),
        "optimized_center_x_um": float(optimized[0]),
        "optimized_center_y_um": float(optimized[1]),
        "success": bool(result.success),
        "message": str(result.message),
        "cost_initial": float(rotation_center_cost(approx, work)),
        "cost_final": float(result.fun) if np.isfinite(result.fun) else None,
        "n_trajectories": int(n_traj),
        "n_observations": int(len(work)),
        "warning": None
        if n_traj >= 3
        else "Insufficient trajectories to constrain the center reliably.",
    }


def select_radial_range(
    observations: pd.DataFrame,
    *,
    minimum_radius_um: float = 0.0,
    maximum_radius_um: float | None = None,
    radius_col: str = "radius_um",
    upper_bound_exclusive: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Keep observations with radius in a physical interval.

    By default the interval is closed ``[minimum, maximum]``. With
    ``upper_bound_exclusive=True`` the upper bound is open
    (``radius < maximum``), which is useful when matching historical radial
    bins that cover ``0 <= r < bin_width * (n_bins)``.
    """
    if minimum_radius_um < 0:
        raise RotationError("minimum_radius_um must be >= 0")
    if maximum_radius_um is not None and maximum_radius_um < minimum_radius_um:
        raise RotationError("maximum_radius_um must be >= minimum_radius_um")
    if radius_col not in observations.columns:
        raise RotationError(f"Missing radius column '{radius_col}'")

    mask = observations[radius_col] >= float(minimum_radius_um)
    if maximum_radius_um is not None:
        if upper_bound_exclusive:
            mask &= observations[radius_col] < float(maximum_radius_um)
        else:
            mask &= observations[radius_col] <= float(maximum_radius_um)

    selected = observations.loc[mask].copy()
    info = {
        "minimum_radius_um": float(minimum_radius_um),
        "maximum_radius_um": None if maximum_radius_um is None else float(maximum_radius_um),
        "upper_bound_exclusive": bool(upper_bound_exclusive),
        "n_rows_in": int(len(observations)),
        "n_rows_selected": int(len(selected)),
        "n_rows_excluded": int(len(observations) - len(selected)),
        "n_particles_in": int(observations["particle"].nunique())
        if "particle" in observations.columns
        else None,
        "n_particles_selected": int(selected["particle"].nunique())
        if "particle" in selected.columns and len(selected)
        else 0,
    }
    return selected, info


def select_radial_bins(
    observations: pd.DataFrame,
    *,
    minimum_radial_bin_um: float = 0.0,
    maximum_radial_bin_um: float = 25.0,
    radial_bin_col: str = "radial_bin_um",
) -> tuple[pd.DataFrame, dict]:
    """Keep observations whose historical radial-bin labels fall in a range.

    With ``radial_bin = floor(radius / width) * width`` and width 7 µm, the
    condition ``0 <= radial_bin <= 25`` accepts bin labels 0, 7, 14, and 21 µm
    and therefore observations with approximately ``0 <= radius < 28`` µm. The
    cut ``25`` is not a literal physical radius of 25 µm.
    """
    if radial_bin_col not in observations.columns:
        raise RotationError(f"Missing radial-bin column '{radial_bin_col}'")
    if maximum_radial_bin_um < minimum_radial_bin_um:
        raise RotationError("maximum_radial_bin_um must be >= minimum_radial_bin_um")

    mask = (observations[radial_bin_col] >= float(minimum_radial_bin_um)) & (
        observations[radial_bin_col] <= float(maximum_radial_bin_um)
    )
    selected = observations.loc[mask].copy()
    accepted = sorted(
        {
            float(v)
            for v in selected[radial_bin_col].dropna().unique().tolist()
        }
    )
    info = {
        "minimum_radial_bin_um": float(minimum_radial_bin_um),
        "maximum_radial_bin_um": float(maximum_radial_bin_um),
        "accepted_radial_bin_labels_um": accepted,
        "interpretation": (
            "radial_bin is a discrete label floor(radius/width)*width; "
            "maximum_radial_bin_um is not a literal radius cut."
        ),
        "n_rows_in": int(len(observations)),
        "n_rows_selected": int(len(selected)),
        "n_rows_excluded": int(len(observations) - len(selected)),
        "n_particles_in": int(observations["particle"].nunique())
        if "particle" in observations.columns
        else None,
        "n_particles_selected": int(selected["particle"].nunique())
        if "particle" in selected.columns and len(selected)
        else 0,
    }
    return selected, info


def particle_angular_velocity_summary(
    per_particle: pd.DataFrame,
    *,
    velocity_col: str = "mean_angular_velocity_deg_s",
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
    reported_aggregate: str = "median",
) -> dict:
    """Summarise particle-level time-averaged angular velocities.

    Central values are the unclipped mean and median of particle time-averages.
    The particle-to-particle standard deviation used for Figure 4-style error bars
    clips values to the ``percentile_low``–``percentile_high`` range only for
    that std calculation (manuscript / RotationSpeedOnly trimmed std). The
    statistical unit is trajectories (particles in one movie), not independent
    experimental repeats.
    """
    if velocity_col not in per_particle.columns:
        raise RotationError(f"Missing column '{velocity_col}'")
    if reported_aggregate not in {"median", "mean"}:
        raise RotationError("reported_aggregate must be 'median' or 'mean'")

    values = per_particle[velocity_col].dropna().to_numpy(dtype=float)
    n_included = int(len(values))
    n_excluded = int(len(per_particle) - per_particle[velocity_col].notna().sum())
    empty = {
        "n_particles_included": 0,
        "n_particles_excluded_nonfinite": n_excluded,
        "reported_aggregate": reported_aggregate,
        "reported_angular_velocity_deg_s": None,
        "reported_angular_velocity_deg_min": None,
        "median_angular_velocity_deg_s": None,
        "median_angular_velocity_deg_min": None,
        "mean_angular_velocity_deg_s": None,
        "mean_angular_velocity_deg_min": None,
        "std_angular_velocity_deg_s_across_particles": None,
        "std_angular_velocity_deg_s_across_particles_p5_p95_capped": None,
        "std_angular_velocity_deg_min_across_particles_p5_p95_capped": None,
        "mad_angular_velocity_deg_s": None,
        "iqr_angular_velocity_deg_s": None,
        "se_mean_angular_velocity_deg_s": None,
        "percentile_low": float(percentile_low),
        "percentile_high": float(percentile_high),
        "uncertainty_definition": (
            "standard deviation across particle-level time averages after "
            "capping values below the 5th and above the 95th percentile; "
            "statistical unit = particles in one movie"
        ),
    }
    if n_included == 0:
        return empty

    mean_deg_s = float(np.mean(values))
    median_deg_s = float(np.median(values))
    low = float(np.percentile(values, percentile_low))
    high = float(np.percentile(values, percentile_high))
    capped = np.clip(values, low, high)
    std_raw = float(np.std(values, ddof=1)) if n_included > 1 else 0.0
    std_capped = float(np.std(capped, ddof=1)) if n_included > 1 else 0.0
    mad = float(np.median(np.abs(values - median_deg_s)))
    iqr = float(np.percentile(values, 75) - np.percentile(values, 25))
    se = std_raw / np.sqrt(n_included) if n_included > 0 else None
    reported = median_deg_s if reported_aggregate == "median" else mean_deg_s

    return {
        "n_particles_included": n_included,
        "n_particles_excluded_nonfinite": n_excluded,
        "reported_aggregate": reported_aggregate,
        "reported_angular_velocity_deg_s": reported,
        "reported_angular_velocity_deg_min": reported * 60.0,
        "median_angular_velocity_deg_s": median_deg_s,
        "median_angular_velocity_deg_min": median_deg_s * 60.0,
        "mean_angular_velocity_deg_s": mean_deg_s,
        "mean_angular_velocity_deg_min": mean_deg_s * 60.0,
        "std_angular_velocity_deg_s_across_particles": std_raw,
        "std_angular_velocity_deg_s_across_particles_p5_p95_capped": std_capped,
        "std_angular_velocity_deg_min_across_particles_p5_p95_capped": std_capped * 60.0,
        "mad_angular_velocity_deg_s": mad,
        "iqr_angular_velocity_deg_s": iqr,
        "se_mean_angular_velocity_deg_s": float(se) if se is not None else None,
        "percentile_low": float(percentile_low),
        "percentile_high": float(percentile_high),
        "clip_low_deg_s": low,
        "clip_high_deg_s": high,
        "uncertainty_definition": empty["uncertainty_definition"],
    }


def paper_style_angular_velocity_summary(
    per_particle: pd.DataFrame,
    *,
    velocity_col: str = "mean_angular_velocity_deg_s",
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
) -> dict:
    """Backward-compatible alias; defaults to mean as the reported aggregate."""
    return particle_angular_velocity_summary(
        per_particle,
        velocity_col=velocity_col,
        percentile_low=percentile_low,
        percentile_high=percentile_high,
        reported_aggregate="mean",
    )


def compute_rotational_dynamics(
    tracks: pd.DataFrame,
    *,
    center_x_um: float,
    center_y_um: float,
    frame_rate_hz: float,
    radial_bin_width_um: float = 7.0,
    temporal_bin_frames: int = 50,
    start_frame: int | None = None,
    end_frame: int | None = None,
    minimum_radius_um: float = 0.0,
    maximum_radius_um: float | None = None,
    upper_bound_exclusive: bool = False,
    minimum_track_observations: int | None = None,
    x_col: str = "x_um",
    y_col: str = "y_um",
) -> dict:
    """Modern rotational analysis with ``Δt = Δframe / frame_rate_hz``.

    The first trajectory point has undefined velocity (NaN), not zero.
    Skipped frames are handled via actual frame differences. Physical radius
    selection is applied before per-particle averaging.
    """
    if frame_rate_hz <= 0:
        raise RotationError("frame_rate_hz must be positive")
    if radial_bin_width_um <= 0:
        raise RotationError("radial_bin_width_um must be positive")

    required = {"particle", "frame", x_col, y_col}
    missing = required - set(tracks.columns)
    if missing:
        raise RotationError(f"Tracks missing columns: {sorted(missing)}")

    df = tracks.copy()
    if start_frame is not None:
        df = df[df["frame"] >= start_frame]
    if end_frame is not None:
        df = df[df["frame"] <= end_frame]
    if df.empty:
        raise RotationError("No observations remain after frame filtering")

    if minimum_track_observations is not None:
        if minimum_track_observations < 1:
            raise RotationError("minimum_track_observations must be >= 1")
        counts = df["particle"].value_counts()
        keep = counts[counts >= int(minimum_track_observations)].index
        df = df[df["particle"].isin(keep)]
        if df.empty:
            raise RotationError("No observations remain after track-length filtering")

    df = df.sort_values(["particle", "frame"], kind="mergesort").reset_index(drop=True)
    df["x_um_original"] = df[x_col]
    df["y_um_original"] = df[y_col]
    df["x_rel_um"] = df[x_col] - float(center_x_um)
    df["y_rel_um"] = df[y_col] - float(center_y_um)
    df["radius_um"] = np.sqrt(df["x_rel_um"] ** 2 + df["y_rel_um"] ** 2)
    df["angle_rad"] = np.arctan2(df["y_rel_um"], df["x_rel_um"])

    pieces: list[pd.DataFrame] = []
    for _, group in df.groupby("particle", sort=False):
        g = group.sort_values("frame", kind="mergesort").copy()
        g["angle_unwrapped_rad"] = np.unwrap(g["angle_rad"].to_numpy())
        delta_frame = g["frame"].diff()
        delta_angle = g["angle_unwrapped_rad"].diff()
        delta_time_s = delta_frame / float(frame_rate_hz)
        valid = delta_frame.notna() & (delta_frame > 0) & delta_time_s.notna()
        ang_vel = pd.Series(np.nan, index=g.index, dtype=float)
        ang_vel.loc[valid] = delta_angle.loc[valid] / delta_time_s.loc[valid]
        g["delta_frame"] = delta_frame
        g["delta_time_s"] = delta_time_s
        g["delta_angle_rad"] = delta_angle
        g["angular_velocity_rad_s"] = ang_vel
        g["angular_velocity_deg_s"] = ang_vel * (180.0 / np.pi)
        g["angular_velocity_deg_min"] = g["angular_velocity_deg_s"] * 60.0
        g["tangential_velocity_um_s"] = g["radius_um"] * g["angular_velocity_rad_s"]
        g["velocity_is_valid"] = valid & ang_vel.notna()
        pieces.append(g)

    obs = pd.concat(pieces, ignore_index=True)
    obs["radial_bin_um"] = (obs["radius_um"] // radial_bin_width_um) * radial_bin_width_um
    if temporal_bin_frames > 0:
        obs["temporal_bin_start_frame"] = (obs["frame"] // temporal_bin_frames) * temporal_bin_frames
    else:
        obs["temporal_bin_start_frame"] = obs["frame"]

    selected, radial_info = select_radial_range(
        obs,
        minimum_radius_um=minimum_radius_um,
        maximum_radius_um=maximum_radius_um,
        upper_bound_exclusive=upper_bound_exclusive,
    )
    valid_obs = selected[selected["velocity_is_valid"]].copy()

    per_particle = valid_obs.groupby("particle", as_index=False).agg(
        n_valid_steps=("angular_velocity_rad_s", "size"),
        mean_angular_velocity_rad_s=("angular_velocity_rad_s", "mean"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        mean_angular_velocity_deg_min=("angular_velocity_deg_min", "mean"),
        mean_radius_um=("radius_um", "mean"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_radial = valid_obs.groupby("radial_bin_um", as_index=False).agg(
        n_observations=("angular_velocity_rad_s", "size"),
        n_trajectories=("particle", "nunique"),
        median_angular_velocity_deg_s=("angular_velocity_deg_s", "median"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        median_tangential_velocity_um_s=("tangential_velocity_um_s", "median"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_time = valid_obs.groupby(
        ["temporal_bin_start_frame", "radial_bin_um"], as_index=False
    ).agg(
        n_observations=("angular_velocity_deg_s", "size"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        median_angular_velocity_deg_s=("angular_velocity_deg_s", "median"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_time["time_s"] = per_time["temporal_bin_start_frame"] / float(frame_rate_hz)

    summary_stats = particle_angular_velocity_summary(
        per_particle, reported_aggregate="median"
    )
    particle_means = per_particle["mean_angular_velocity_rad_s"]
    summary = {
        "analysis_mode": "modern_analysis",
        "statistical_unit": "trajectories (particle-averaged velocities)",
        "notes": (
            "Modern analysis uses Δt = Δframe / frame_rate_hz and direct "
            "physical-radius selection. Particle-to-particle standard deviation "
            "measures variation among trajectories, not independent "
            "experimental-repeat uncertainty. Error bars use the 5th–95th "
            "percentile-capped standard deviation across particle time averages."
        ),
        "center_x_um": float(center_x_um),
        "center_y_um": float(center_y_um),
        "frame_rate_hz": float(frame_rate_hz),
        "minimum_radius_um": float(minimum_radius_um),
        "maximum_radius_um": None if maximum_radius_um is None else float(maximum_radius_um),
        "upper_bound_exclusive": bool(upper_bound_exclusive),
        "n_observations_total": int(len(obs)),
        "n_observations_after_radial_selection": int(len(selected)),
        "n_observations_valid_velocity": int(len(valid_obs)),
        "n_trajectories": int(obs["particle"].nunique()),
        "n_trajectories_after_radial_selection": int(selected["particle"].nunique())
        if len(selected)
        else 0,
        "mean_angular_velocity_rad_s": float(particle_means.mean())
        if len(particle_means)
        else None,
        "std_angular_velocity_rad_s_across_trajectories": float(particle_means.std())
        if len(particle_means)
        else None,
        "radial_selection": radial_info,
        "particle_summary": summary_stats,
        "paper_style": summary_stats,
    }

    return {
        "observations": obs,
        "observations_selected": selected,
        "per_particle": per_particle,
        "per_radial_bin": per_radial,
        "per_time_bin": per_time,
        "summary": summary,
    }


def compute_paper_reproduction_angular_velocity(
    tracks: pd.DataFrame,
    *,
    center_x_um: float,
    center_y_um: float,
    frame_rate_hz: float,
    radial_bin_width_um: float = 7.0,
    minimum_radial_bin_um: float = 0.0,
    maximum_radial_bin_um: float = 25.0,
    temporal_bin_frames: int = 50,
    start_frame: int | None = None,
    end_frame: int | None = None,
    minimum_track_observations: int = 50,
    x_col: str = "x_um",
    y_col: str = "y_um",
) -> dict:
    """Exact historical Figure 4 angular-velocity definition (paper_reproduction).

    Preserves the recovered ``RotationSpeedOnly`` operation order where it
    affects numerical reproduction:

    1. frame window and minimum trajectory observations;
    2. centre subtraction;
    3. ``arctan2`` then ``groupby(...).transform(np.unwrap)`` *before* sorting;
    4. sort by particle/frame;
    5. ``diff().fillna(0)`` for the first angular difference;
    6. adjacent-frame timing ``ω = Δθ * frame_rate`` (not ``Δθ / (Δframe/fps)``);
    7. ``radial_bin = floor(r/width)*width`` with
       ``minimum_radial_bin <= radial_bin <= maximum_radial_bin``;
    8. per-particle time average;
    9. reported value = median across particles;
    10. uncertainty = p5–p95-capped standard deviation across particles.

    This path preserves the historical method used for the reported figure. It
    is not described as incorrect; ``modern_analysis`` is the reusable path that
    handles irregular frame gaps explicitly and selects on physical radius.
    """
    if frame_rate_hz <= 0:
        raise RotationError("frame_rate_hz must be positive")
    if radial_bin_width_um <= 0:
        raise RotationError("radial_bin_width_um must be positive")
    if minimum_track_observations < 1:
        raise RotationError("minimum_track_observations must be >= 1")

    required = {"particle", "frame", x_col, y_col}
    missing = required - set(tracks.columns)
    if missing:
        raise RotationError(f"Tracks missing columns: {sorted(missing)}")

    df = tracks[["particle", "frame", x_col, y_col]].copy()
    df = df.rename(columns={x_col: "x_um", y_col: "y_um"})
    if "particle" in getattr(df.index, "names", []) or df.index.name is not None:
        df = df.reset_index(drop=True)

    df["frame"] = pd.to_numeric(df["frame"], errors="coerce")
    if start_frame is not None:
        df = df[df["frame"] >= start_frame]
    if end_frame is not None:
        df = df[df["frame"] <= end_frame]
    if df.empty:
        raise RotationError("No observations remain after frame filtering")

    counts = df["particle"].value_counts()
    keep = counts[counts >= int(minimum_track_observations)].index
    df = df[df["particle"].isin(keep)].copy()
    if df.empty:
        raise RotationError("No observations remain after track-length filtering")

    # Historical order: centre → angle → unwrap (unsorted) → radius → sort → diff.
    df["x_rel_um"] = df["x_um"] - float(center_x_um)
    df["y_rel_um"] = df["y_um"] - float(center_y_um)
    df["angle_rad"] = np.arctan2(df["y_rel_um"], df["x_rel_um"])
    df["angle_unwrapped_rad"] = df.groupby("particle")["angle_rad"].transform(np.unwrap)
    df["radius_um"] = np.sqrt(df["x_rel_um"] ** 2 + df["y_rel_um"] ** 2)
    df = df.sort_values(["particle", "frame"], kind="mergesort").reset_index(drop=True)

    delta_angle = df.groupby("particle")["angle_unwrapped_rad"].diff().fillna(0.0)
    delta_frame = df.groupby("particle")["frame"].diff()
    # Historical adjacent-frame timing (ignores irregular gaps).
    ang_vel_rad_s = delta_angle * float(frame_rate_hz)
    df["delta_frame"] = delta_frame
    df["delta_time_s"] = 1.0 / float(frame_rate_hz)
    df["delta_angle_rad"] = delta_angle
    df["angular_velocity_rad_s"] = ang_vel_rad_s
    df["angular_velocity_deg_s"] = ang_vel_rad_s * (180.0 / np.pi)
    df["angular_velocity_deg_min"] = df["angular_velocity_deg_s"] * 60.0
    df["tangential_velocity_um_s"] = df["radius_um"] * df["angular_velocity_rad_s"]
    df["velocity_is_valid"] = True
    df["radial_bin_um"] = (
        df["radius_um"] // float(radial_bin_width_um)
    ) * float(radial_bin_width_um)
    if temporal_bin_frames > 0:
        df["temporal_bin_start_frame"] = (
            df["frame"] // temporal_bin_frames
        ) * temporal_bin_frames
    else:
        df["temporal_bin_start_frame"] = df["frame"]

    selected, radial_info = select_radial_bins(
        df,
        minimum_radial_bin_um=minimum_radial_bin_um,
        maximum_radial_bin_um=maximum_radial_bin_um,
    )
    # Approximate physical coverage of accepted bins for documentation.
    physical_radius_upper_um = float(maximum_radial_bin_um)
    # Accepted labels are width * k with width*k <= maximum; coverage ~ [0, width*(kmax+1)).
    if radial_info["accepted_radial_bin_labels_um"]:
        physical_radius_upper_um = (
            max(radial_info["accepted_radial_bin_labels_um"]) + float(radial_bin_width_um)
        )
    radial_info["approximate_physical_radius_coverage_um"] = (
        f"0 <= radius < {physical_radius_upper_um:g}"
    )

    per_particle = selected.groupby("particle", as_index=False).agg(
        n_valid_steps=("angular_velocity_rad_s", "size"),
        mean_angular_velocity_rad_s=("angular_velocity_rad_s", "mean"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        mean_angular_velocity_deg_min=("angular_velocity_deg_min", "mean"),
        mean_radius_um=("radius_um", "mean"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_radial = selected.groupby("radial_bin_um", as_index=False).agg(
        n_observations=("angular_velocity_rad_s", "size"),
        n_trajectories=("particle", "nunique"),
        median_angular_velocity_deg_s=("angular_velocity_deg_s", "median"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        median_tangential_velocity_um_s=("tangential_velocity_um_s", "median"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_time = selected.groupby(
        ["temporal_bin_start_frame", "radial_bin_um"], as_index=False
    ).agg(
        n_observations=("angular_velocity_deg_s", "size"),
        mean_angular_velocity_deg_s=("angular_velocity_deg_s", "mean"),
        median_angular_velocity_deg_s=("angular_velocity_deg_s", "median"),
        mean_tangential_velocity_um_s=("tangential_velocity_um_s", "mean"),
    )
    per_time["time_s"] = per_time["temporal_bin_start_frame"] / float(frame_rate_hz)

    summary_stats = particle_angular_velocity_summary(
        per_particle, reported_aggregate="median"
    )
    summary = {
        "analysis_mode": "paper_reproduction",
        "statistical_unit": "trajectories (particle-averaged velocities)",
        "notes": (
            "For each particle, angular velocity was averaged over the selected "
            "frames. The reported value is the magnitude of the median of these "
            "particle-level time averages. Error bars use the standard deviation "
            "across particle values after capping below the 5th and above the "
            "95th percentile. The statistical unit is particles in one movie, "
            "not independent experimental repeats."
        ),
        "center_x_um": float(center_x_um),
        "center_y_um": float(center_y_um),
        "frame_rate_hz": float(frame_rate_hz),
        "radial_bin_width_um": float(radial_bin_width_um),
        "minimum_radial_bin_um": float(minimum_radial_bin_um),
        "maximum_radial_bin_um": float(maximum_radial_bin_um),
        "minimum_track_observations": int(minimum_track_observations),
        "first_angular_difference": "filled_with_zero",
        "timing_model": "historical_adjacent_frame (omega = dtheta * frame_rate)",
        "n_observations_total": int(len(df)),
        "n_observations_after_radial_selection": int(len(selected)),
        "n_observations_valid_velocity": int(len(selected)),
        "n_trajectories": int(df["particle"].nunique()),
        "n_trajectories_after_radial_selection": int(selected["particle"].nunique())
        if len(selected)
        else 0,
        "radial_selection": radial_info,
        "particle_summary": summary_stats,
        "paper_style": summary_stats,
    }

    return {
        "observations": df,
        "observations_selected": selected,
        "per_particle": per_particle,
        "per_radial_bin": per_radial,
        "per_time_bin": per_time,
        "summary": summary,
    }


# Explicit aliases for the two public calculation paths.
paper_reproduction = compute_paper_reproduction_angular_velocity
modern_analysis = compute_rotational_dynamics
