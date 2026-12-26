"""Spherical geometry, 3D ECEF projection, polyline resampling, and bounding box helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_MILES: float = 3958.756
METERS_PER_MILE: float = 1609.344


@dataclass(frozen=True, slots=True)
class SampledRoute:
    """Uniformly sampled route coordinates paired with cumulative road mile markers."""

    latitudes: np.ndarray
    longitudes: np.ndarray
    mile_markers: np.ndarray
    total_distance_miles: float


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Exact great-circle distance in statute miles between two WGS-84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_MILES * math.asin(math.sqrt(a))


def haversine_vectorized_miles(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized great-circle distance in statute miles over NumPy arrays."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def latlon_to_ecef_miles(
    latitudes: np.ndarray | Sequence[float],
    longitudes: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Project (lat, lon) points onto 3D Earth-Centered Earth-Fixed sphere coordinates (miles)."""
    lat_rad = np.radians(np.asarray(latitudes, dtype=np.float64))
    lon_rad = np.radians(np.asarray(longitudes, dtype=np.float64))
    cos_lat = np.cos(lat_rad)
    x = EARTH_RADIUS_MILES * cos_lat * np.cos(lon_rad)
    y = EARTH_RADIUS_MILES * cos_lat * np.sin(lon_rad)
    z = EARTH_RADIUS_MILES * np.sin(lat_rad)
    return np.column_stack((x, y, z))


def arc_miles_to_chord_miles(arc_miles: float) -> float:
    """Convert spherical surface arc distance to exact 3D Euclidean chord distance."""
    if not math.isfinite(arc_miles) or arc_miles < 0.0:
        raise ValueError("arc_miles must be a finite non-negative number.")
    max_arc = math.pi * EARTH_RADIUS_MILES
    clamped = min(arc_miles, max_arc)
    return 2.0 * EARTH_RADIUS_MILES * math.sin(clamped / (2.0 * EARTH_RADIUS_MILES))


def chord_miles_to_arc_miles(chord_miles: float) -> float:
    """Convert 3D Euclidean chord distance back to exact spherical surface arc distance."""
    if not math.isfinite(chord_miles) or chord_miles < 0.0:
        raise ValueError("chord_miles must be a finite non-negative number.")
    ratio = min(1.0, chord_miles / (2.0 * EARTH_RADIUS_MILES))
    return 2.0 * EARTH_RADIUS_MILES * math.asin(ratio)


def resample_route_polyline(
    coords: Sequence[tuple[float, float]],
    *,
    step_miles: float = 2.0,
    total_distance_miles: float | None = None,
) -> SampledRoute:
    """Resample a GeoJSON (lon, lat) route polyline at regular intervals with mile markers.

    If ``total_distance_miles`` (e.g. authoritative road distance from OSRM/ORS) is supplied,
    cumulative mile markers are scaled proportionally so start=0.0 and finish=total_distance_miles.
    """
    if len(coords) < 2:
        raise ValueError("Route polyline must contain at least 2 coordinates.")
    if not math.isfinite(step_miles) or step_miles <= 0.0:
        raise ValueError("step_miles must be a finite positive number.")
    if total_distance_miles is not None and (
        not math.isfinite(total_distance_miles) or total_distance_miles < 0.0
    ):
        raise ValueError("total_distance_miles must be a finite non-negative number.")

    arr = np.asarray(coords, dtype=np.float64)
    lons = arr[:, 0]
    lats = arr[:, 1]

    seg_lengths = haversine_vectorized_miles(lats[:-1], lons[:-1], lats[1:], lons[1:])
    cum_dist = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    raw_total = float(cum_dist[-1])

    target_total = raw_total if total_distance_miles is None else float(total_distance_miles)

    if raw_total <= 1e-9 or target_total <= 1e-9:
        return SampledRoute(
            latitudes=np.array([lats[0], lats[-1]], dtype=np.float64),
            longitudes=np.array([lons[0], lons[-1]], dtype=np.float64),
            mile_markers=np.array([0.0, target_total], dtype=np.float64),
            total_distance_miles=target_total,
        )

    scaled_cum = cum_dist * (target_total / raw_total)

    num_steps = max(1, int(math.ceil(target_total / step_miles)))
    sample_miles = np.linspace(0.0, target_total, num_steps + 1, dtype=np.float64)

    sample_lats = np.interp(sample_miles, scaled_cum, lats)
    sample_lons = np.interp(sample_miles, scaled_cum, lons)

    return SampledRoute(
        latitudes=sample_lats,
        longitudes=sample_lons,
        mile_markers=sample_miles,
        total_distance_miles=target_total,
    )


def compute_bounds(coords: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
    """Return GeoJSON bounding box [min_lon, min_lat, max_lon, max_lat]."""
    if not coords:
        raise ValueError("Cannot compute bounds of an empty coordinate sequence.")
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return (min(lons), min(lats), max(lons), max(lats))
