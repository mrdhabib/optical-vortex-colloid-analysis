"""Structural analysis: hexatic order, orientation, and Voronoi area fraction.

All neighbor geometry is computed in physical (micrometer) coordinates so that
anisotropic pixel calibration does not distort bond angles or cell areas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, Voronoi
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, box


class StructureError(ValueError):
    """Raised for invalid structural analysis inputs."""


def orientation_from_psi6(psi6: np.ndarray | complex) -> np.ndarray:
    """Scientific hexatic orientation in [0, 60) degrees (no presentation offset)."""
    values = np.asarray(psi6, dtype=np.complex128)
    orientation = np.degrees(np.angle(values)) / 6.0
    return np.mod(orientation, 60.0)


def display_orientation(
    orientation_deg: np.ndarray,
    display_angle_offset_deg: float = 0.0,
) -> np.ndarray:
    """Presentation-only offset. Does not change scientific orientation."""
    return np.mod(
        np.asarray(orientation_deg, dtype=float) + display_angle_offset_deg, 60.0
    )


def delaunay_neighbors(tri: Delaunay, index: int) -> np.ndarray:
    start, stop = tri.vertex_neighbor_vertices[0][index : index + 2]
    neighbors = tri.vertex_neighbor_vertices[1][start:stop]
    return neighbors[neighbors != index]


def neighbor_shells(tri: Delaunay, index: int, n_shells: int) -> set[int]:
    if n_shells < 1:
        return set()
    collected: set[int] = set()
    frontier = {index}
    for _ in range(n_shells):
        next_frontier: set[int] = set()
        for node in frontier:
            for neigh in delaunay_neighbors(tri, node):
                if neigh == index or neigh in collected:
                    continue
                next_frontier.add(int(neigh))
        collected.update(next_frontier)
        frontier = next_frontier
    return collected


def compute_psi6_delaunay(
    positions_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Delaunay]:
    """Per-particle psi6 = mean(exp(6j * theta_ij)) using Delaunay neighbors in µm."""
    positions_um = np.asarray(positions_um, dtype=float)
    if positions_um.ndim != 2 or positions_um.shape[1] != 2:
        raise StructureError(
            f"positions must have shape (N, 2), got {positions_um.shape}"
        )
    if len(positions_um) < 3:
        raise StructureError("At least 3 particles are required for Delaunay psi6")

    tri = Delaunay(positions_um)
    psi6 = np.zeros(len(positions_um), dtype=np.complex128)
    neighbor_count = np.zeros(len(positions_um), dtype=int)

    for i, point in enumerate(positions_um):
        neighbors = delaunay_neighbors(tri, i)
        neighbor_count[i] = len(neighbors)
        if len(neighbors) == 0:
            psi6[i] = 0j
            continue
        deltas = positions_um[neighbors] - point
        angles = np.arctan2(deltas[:, 1], deltas[:, 0])
        psi6[i] = np.mean(np.exp(6j * angles))

    return psi6, neighbor_count, tri


def smooth_complex_field(
    values: np.ndarray,
    tri: Delaunay,
    *,
    n_shells: int,
    include_central: bool = True,
) -> np.ndarray:
    """Average a complex field over neighbor shells (separate from raw psi6)."""
    values = np.asarray(values)
    if n_shells <= 0:
        return values.copy()
    out = np.empty_like(values, dtype=np.complex128)
    for i in range(len(values)):
        members = neighbor_shells(tri, i, n_shells)
        if include_central:
            members = set(members)
            members.add(i)
        if not members:
            out[i] = values[i]
            continue
        idxs = np.fromiter(members, dtype=int)
        out[i] = np.nanmean(values[idxs])
    return out


def smooth_scalar_field(
    values: np.ndarray,
    tri: Delaunay,
    *,
    n_shells: int,
    include_central: bool = True,
) -> np.ndarray:
    """Average a real scalar field over Delaunay neighbour shells.

    NaN values are ignored via nanmean. If no finite neighbours remain, the
    output is NaN (raw values are never modified by the caller).
    """
    values = np.asarray(values, dtype=float)
    if n_shells <= 0:
        return values.copy()
    out = np.full(len(values), np.nan, dtype=float)
    for i in range(len(values)):
        members = neighbor_shells(tri, i, n_shells)
        if include_central:
            members = set(members)
            members.add(i)
        if not members:
            out[i] = values[i]
            continue
        idxs = np.fromiter(members, dtype=int)
        out[i] = np.nanmean(values[idxs])
    return out


def mark_boundary_particles(
    positions_um: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    boundary_margin_um: float = 0.0,
) -> np.ndarray:
    """Flag particles within ``boundary_margin_um`` of the physical image boundary."""
    positions_um = np.asarray(positions_um, dtype=float)
    height, width = image_shape
    width_um = float(width) * float(pixel_size_x_um)
    height_um = float(height) * float(pixel_size_y_um)
    margin = float(boundary_margin_um)
    x = positions_um[:, 0]
    y = positions_um[:, 1]
    return (
        (x < margin) | (y < margin) | (x > width_um - margin) | (y > height_um - margin)
    )


def _finite_voronoi_regions(
    vor: Voronoi,
    *,
    radius: float | None = None,
) -> tuple[list[list[int]], np.ndarray]:
    """Reconstruct finite polygons for every region of a 2D Voronoi diagram."""
    if vor.points.shape[1] != 2:
        raise StructureError("Voronoi reconstruction requires two-dimensional points")

    new_regions: list[list[int]] = []
    new_vertices = vor.vertices.tolist()
    center = vor.points.mean(axis=0)
    if radius is None:
        radius = float(np.ptp(vor.points, axis=0).max() * 2.0)

    ridges: dict[int, list[tuple[int, int, int]]] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
        ridges.setdefault(int(p1), []).append((int(p2), int(v1), int(v2)))
        ridges.setdefault(int(p2), []).append((int(p1), int(v1), int(v2)))

    for point_index, region_index in enumerate(vor.point_region):
        region = vor.regions[region_index]
        if region and all(vertex >= 0 for vertex in region):
            new_regions.append(list(region))
            continue

        rebuilt = [vertex for vertex in region if vertex >= 0]
        for other_point, vertex_1, vertex_2 in ridges.get(point_index, []):
            if vertex_2 < 0:
                vertex_1, vertex_2 = vertex_2, vertex_1
            if vertex_1 >= 0:
                continue

            tangent = vor.points[other_point] - vor.points[point_index]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = vor.points[[point_index, other_point]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            far_point = vor.vertices[vertex_2] + direction * radius
            rebuilt.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        vertices = np.asarray([new_vertices[vertex] for vertex in rebuilt])
        polygon_center = vertices.mean(axis=0)
        angles = np.arctan2(
            vertices[:, 1] - polygon_center[1], vertices[:, 0] - polygon_center[0]
        )
        new_regions.append(np.asarray(rebuilt)[np.argsort(angles)].tolist())

    return new_regions, np.asarray(new_vertices, dtype=float)


def voronoi_cell_polygons_um(
    positions_um: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> tuple[list[np.ndarray | None], np.ndarray, np.ndarray]:
    """Voronoi polygons and areas clipped to the physical image boundary."""
    positions_um = np.asarray(positions_um, dtype=float)
    height, width = image_shape
    if len(positions_um) < 3:
        areas = np.full(len(positions_um), np.nan)
        return (
            [None] * len(positions_um),
            areas,
            np.zeros(len(positions_um), dtype=bool),
        )

    width_um = float(width) * float(pixel_size_x_um)
    height_um = float(height) * float(pixel_size_y_um)
    vor = Voronoi(positions_um)
    regions, finite_vertices = _finite_voronoi_regions(
        vor,
        radius=4.0 * max(width_um, height_um),
    )
    image_poly = box(0.0, 0.0, width_um, height_um)
    polygons: list[np.ndarray | None] = [None] * len(positions_um)
    areas = np.full(len(positions_um), np.nan, dtype=float)
    valid = np.zeros(len(positions_um), dtype=bool)

    for i, region in enumerate(regions):
        region_vertices = finite_vertices[region]
        if len(region_vertices) < 3:
            continue
        try:
            poly = Polygon(region_vertices)
            if not poly.is_valid:
                poly = poly.buffer(0)
            clipped = poly.intersection(image_poly)
            if clipped.is_empty:
                continue
            if isinstance(clipped, MultiPolygon):
                clipped = max(clipped.geoms, key=lambda geometry: geometry.area)
            if not isinstance(clipped, Polygon):
                continue
            area = float(clipped.area)
            if area > 0 and np.isfinite(area):
                polygons[i] = np.asarray(clipped.exterior.coords[:-1], dtype=float)
                areas[i] = area
                valid[i] = True
        except (GEOSException, TypeError, ValueError):
            continue

    return polygons, areas, valid


def voronoi_cell_areas_um2(
    positions_um: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Voronoi areas in µm², clipped to the physical image boundary."""
    _, areas, valid = voronoi_cell_polygons_um(
        positions_um,
        image_shape,
        pixel_size_x_um=pixel_size_x_um,
        pixel_size_y_um=pixel_size_y_um,
    )
    return areas, valid


def local_area_fraction(
    voronoi_area_um2: np.ndarray,
    particle_diameter_um: float,
) -> np.ndarray:
    """particle cross-section / clipped Voronoi area. Invalid -> NaN."""
    if particle_diameter_um <= 0:
        raise StructureError("particle_diameter_um must be positive")
    particle_area = np.pi * (particle_diameter_um / 2.0) ** 2
    areas = np.asarray(voronoi_area_um2, dtype=float)
    frac = np.full(areas.shape, np.nan, dtype=float)
    ok = np.isfinite(areas) & (areas > 0)
    frac[ok] = particle_area / areas[ok]
    return frac


def analyze_structure(
    positions_px: np.ndarray,
    image_shape: tuple[int, int],
    *,
    pixel_size_x_um: float,
    pixel_size_y_um: float,
    particle_diameter_um: float,
    smoothing_shells: int = 0,
    include_central_particle_in_smoothing: bool = True,
    include_central_in_psi6_smoothing: bool | None = None,
    include_central_in_area_fraction_smoothing: bool | None = None,
    boundary_margin_um: float = 0.0,
    display_angle_offset_deg: float = 0.0,
) -> pd.DataFrame:
    """Compute raw psi6, orientation, Voronoi areas, and local area fraction.

    Pixel coordinates are converted to micrometers before Delaunay, bond-angle,
    and Voronoi calculations so anisotropic calibration is handled correctly.

    Raw ``local_area_fraction``, ``psi6_*``, and ``orientation_deg`` are always
    preserved. When ``smoothing_shells > 0``, smoothed fields are written to
    separate columns and never overwrite the raw values.
    """
    if pixel_size_x_um <= 0 or pixel_size_y_um <= 0:
        raise StructureError("pixel sizes must be positive")

    positions_px = np.asarray(positions_px, dtype=float)
    if positions_px.ndim != 2 or positions_px.shape[1] != 2:
        raise StructureError(
            f"positions_px must have shape (N, 2), got {positions_px.shape}"
        )

    positions_um = np.empty_like(positions_px, dtype=float)
    positions_um[:, 0] = positions_px[:, 0] * float(pixel_size_x_um)
    positions_um[:, 1] = positions_px[:, 1] * float(pixel_size_y_um)

    psi6, neighbor_count, tri = compute_psi6_delaunay(positions_um)
    orientation = orientation_from_psi6(psi6)

    is_boundary = mark_boundary_particles(
        positions_um,
        image_shape,
        pixel_size_x_um=pixel_size_x_um,
        pixel_size_y_um=pixel_size_y_um,
        boundary_margin_um=boundary_margin_um,
    )

    areas_um2, voronoi_is_valid = voronoi_cell_areas_um2(
        positions_um,
        image_shape,
        pixel_size_x_um=pixel_size_x_um,
        pixel_size_y_um=pixel_size_y_um,
    )
    areas_um2 = np.where(voronoi_is_valid, areas_um2, np.nan)
    frac = local_area_fraction(areas_um2, particle_diameter_um)

    df = pd.DataFrame(
        {
            "particle_id": np.arange(len(positions_px), dtype=int),
            "x_px": positions_px[:, 0],
            "y_px": positions_px[:, 1],
            "x_um": positions_um[:, 0],
            "y_um": positions_um[:, 1],
            "psi6_real": np.real(psi6),
            "psi6_imag": np.imag(psi6),
            "psi6_magnitude": np.abs(psi6),
            "orientation_deg": orientation,
            "neighbor_count": neighbor_count,
            "is_boundary": is_boundary,
            "voronoi_area_um2": areas_um2,
            "local_area_fraction": frac,
            "voronoi_is_valid": voronoi_is_valid,
        }
    )

    if abs(display_angle_offset_deg) > 0:
        df["display_orientation_deg"] = display_orientation(
            orientation, display_angle_offset_deg
        )

    if smoothing_shells > 0:
        psi6_central = (
            include_central_particle_in_smoothing
            if include_central_in_psi6_smoothing is None
            else include_central_in_psi6_smoothing
        )
        area_central = (
            include_central_particle_in_smoothing
            if include_central_in_area_fraction_smoothing is None
            else include_central_in_area_fraction_smoothing
        )
        smoothed = smooth_complex_field(
            psi6,
            tri,
            n_shells=smoothing_shells,
            include_central=psi6_central,
        )
        df["psi6_smoothed_real"] = np.real(smoothed)
        df["psi6_smoothed_imag"] = np.imag(smoothed)
        df["psi6_smoothed_magnitude"] = np.abs(smoothed)
        df["orientation_smoothed_deg"] = orientation_from_psi6(smoothed)
        if abs(display_angle_offset_deg) > 0:
            df["display_orientation_smoothed_deg"] = display_orientation(
                df["orientation_smoothed_deg"].to_numpy(),
                display_angle_offset_deg,
            )
        df["local_area_fraction_smoothed"] = smooth_scalar_field(
            frac,
            tri,
            n_shells=smoothing_shells,
            include_central=area_central,
        )

    return df
