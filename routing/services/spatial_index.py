"""In-memory 3D ECEF cKDTree spatial index for sub-5ms route corridor station lookup."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from asgiref.sync import sync_to_async
from scipy.spatial import cKDTree

from routing.models import FuelStation
from routing.services.geometry import (
    SampledRoute,
    arc_miles_to_chord_miles,
    chord_miles_to_arc_miles,
    latlon_to_ecef_miles,
)

DEFAULT_WIDENING_TIERS_MILES: tuple[float, ...] = (25.0, 50.0)


@dataclass(frozen=True, slots=True)
class IndexedStation:
    """Lightweight immutable snapshot of a FuelStation kept in memory."""

    opis_id: int
    name: str
    address: str
    city: str
    state: str
    rack_id: int
    retail_price: Decimal
    latitude: float
    longitude: float


@dataclass(frozen=True, slots=True)
class CorridorStation:
    """Fuel station matched to a route corridor with projected mile marker and off-route detour."""

    station: IndexedStation
    mile_marker: float
    detour_miles: float
    corridor_tier_miles: float


class StationSpatialIndex:
    """Fast 3D ECEF spatial index over US fuel stations."""

    def __init__(self, stations: Sequence[IndexedStation]) -> None:
        self._stations: tuple[IndexedStation, ...] = tuple(stations)
        if self._stations:
            lats = np.fromiter((s.latitude for s in self._stations), dtype=np.float64)
            lons = np.fromiter((s.longitude for s in self._stations), dtype=np.float64)
            self._ecef: np.ndarray = latlon_to_ecef_miles(lats, lons)
            self._tree: cKDTree | None = cKDTree(self._ecef)
        else:
            self._ecef = np.empty((0, 3), dtype=np.float64)
            self._tree = None

    def __len__(self) -> int:
        return len(self._stations)

    @classmethod
    def from_database(cls) -> StationSpatialIndex:
        """Load all FuelStation records from SQLite into a fresh in-memory index."""
        rows = FuelStation.objects.values_list(
            "opis_id",
            "name",
            "address",
            "city",
            "state",
            "rack_id",
            "retail_price",
            "latitude",
            "longitude",
        )
        stations = [IndexedStation(*row) for row in rows]
        return cls(stations)

    def find_stations_along_route(
        self,
        sampled_route: SampledRoute,
        *,
        corridor_miles: float = 10.0,
    ) -> list[CorridorStation]:
        """Return all stations within ``corridor_miles`` of ``sampled_route``, sorted by mile."""
        _validate_positive_finite(corridor_miles, "corridor_miles")
        if self._tree is None or len(sampled_route.latitudes) == 0:
            return []

        route_ecef = latlon_to_ecef_miles(sampled_route.latitudes, sampled_route.longitudes)
        matched = self._query_subset(
            route_ecef=route_ecef,
            mile_markers=sampled_route.mile_markers,
            sample_indices=range(len(route_ecef)),
            corridor_miles=corridor_miles,
        )
        return _sort_corridor_stations(matched.values())

    def find_corridor_with_adaptive_widening(
        self,
        sampled_route: SampledRoute,
        *,
        corridor_miles: float = 10.0,
        initial_range_miles: float = 25.0,
        max_range_miles: float = 500.0,
        widening_tiers: Sequence[float] = DEFAULT_WIDENING_TIERS_MILES,
    ) -> list[CorridorStation]:
        """Find corridor stations, widening ONLY across uncovered range gaps when needed."""
        _validate_positive_finite(corridor_miles, "corridor_miles")
        _validate_non_negative_finite(initial_range_miles, "initial_range_miles")
        _validate_positive_finite(max_range_miles, "max_range_miles")
        for tier in widening_tiers:
            _validate_positive_finite(tier, "widening_tiers entry")

        if self._tree is None or len(sampled_route.latitudes) == 0:
            return []

        route_ecef = latlon_to_ecef_miles(sampled_route.latitudes, sampled_route.longitudes)
        matched = self._query_subset(
            route_ecef=route_ecef,
            mile_markers=sampled_route.mile_markers,
            sample_indices=range(len(route_ecef)),
            corridor_miles=corridor_miles,
        )

        total_miles = sampled_route.total_distance_miles
        if total_miles <= initial_range_miles:
            return _sort_corridor_stations(matched.values())

        for tier_miles in sorted(t for t in widening_tiers if t > corridor_miles):
            gaps = _find_uncovered_gaps(
                mile_markers=[c.mile_marker for c in matched.values()],
                total_distance_miles=total_miles,
                initial_range_miles=initial_range_miles,
                max_range_miles=max_range_miles,
            )
            if not gaps:
                break

            gap_indices = _sample_indices_in_gaps(sampled_route.mile_markers, gaps)
            if not gap_indices:
                continue

            extra = self._query_subset(
                route_ecef=route_ecef,
                mile_markers=sampled_route.mile_markers,
                sample_indices=gap_indices,
                corridor_miles=tier_miles,
            )
            for station_idx, candidate in extra.items():
                # Never overwrite a tighter base-tier match with a wider-tier match.
                if station_idx not in matched:
                    matched[station_idx] = candidate

        return _sort_corridor_stations(matched.values())

    def _query_subset(
        self,
        *,
        route_ecef: np.ndarray,
        mile_markers: np.ndarray,
        sample_indices: Sequence[int] | range,
        corridor_miles: float,
    ) -> dict[int, CorridorStation]:
        assert self._tree is not None
        idx_array = np.asarray(sample_indices, dtype=np.intp)
        if idx_array.size == 0:
            return {}

        chord_radius = arc_miles_to_chord_miles(corridor_miles)
        subset_ecef = route_ecef[idx_array]
        hits_per_point = self._tree.query_ball_point(subset_ecef, r=chord_radius)

        # Track the minimum Euclidean chord distance & closest route sample per station.
        best_match: dict[int, tuple[float, int]] = {}
        for local_pos, station_indices in enumerate(hits_per_point):
            if not station_indices:
                continue
            route_idx = int(idx_array[local_pos])
            pt = subset_ecef[local_pos]
            st_arr = np.asarray(station_indices, dtype=np.intp)
            diffs = self._ecef[st_arr] - pt
            chords = np.linalg.norm(diffs, axis=1)
            for st_idx, chord in zip(station_indices, chords, strict=True):
                chord_f = float(chord)
                prev = best_match.get(st_idx)
                if prev is None or chord_f < prev[0]:
                    best_match[st_idx] = (chord_f, route_idx)

        results: dict[int, CorridorStation] = {}
        for st_idx, (min_chord, best_route_idx) in best_match.items():
            results[st_idx] = CorridorStation(
                station=self._stations[st_idx],
                mile_marker=float(mile_markers[best_route_idx]),
                detour_miles=chord_miles_to_arc_miles(min_chord),
                corridor_tier_miles=corridor_miles,
            )
        return results


def _find_uncovered_gaps(
    *,
    mile_markers: Sequence[float],
    total_distance_miles: float,
    initial_range_miles: float,
    max_range_miles: float,
) -> list[tuple[float, float]]:
    """Identify mile intervals where station spacing violates start or tank range."""
    if total_distance_miles <= initial_range_miles:
        return []

    if not mile_markers:
        return [(0.0, total_distance_miles)]

    sorted_miles = sorted(mile_markers)
    gaps: list[tuple[float, float]] = []

    if sorted_miles[0] > initial_range_miles:
        gaps.append((0.0, initial_range_miles))

    for prev_m, next_m in zip(sorted_miles[:-1], sorted_miles[1:], strict=True):
        if next_m - prev_m > max_range_miles:
            gaps.append((prev_m, next_m))

    if total_distance_miles - sorted_miles[-1] > max_range_miles:
        gaps.append((sorted_miles[-1], total_distance_miles))

    return gaps


def _sample_indices_in_gaps(
    mile_markers: np.ndarray,
    gaps: Sequence[tuple[float, float]],
) -> list[int]:
    mask = np.zeros(len(mile_markers), dtype=bool)
    for lo, hi in gaps:
        mask |= (mile_markers >= lo) & (mile_markers <= hi)
    return np.flatnonzero(mask).tolist()


def _sort_corridor_stations(items) -> list[CorridorStation]:
    return sorted(
        items,
        key=lambda c: (
            c.mile_marker,
            c.station.retail_price,
            c.detour_miles,
            c.station.opis_id,
        ),
    )


def _validate_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")


def _validate_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number.")


# --- Process-wide lazy singleton ---

_INDEX_LOCK = threading.Lock()
_CACHED_INDEX: StationSpatialIndex | None = None


def get_station_index() -> StationSpatialIndex:
    """Return the process-wide StationSpatialIndex, loading from SQLite once on first use."""
    global _CACHED_INDEX
    if _CACHED_INDEX is not None:
        return _CACHED_INDEX
    with _INDEX_LOCK:
        if _CACHED_INDEX is None:
            _CACHED_INDEX = StationSpatialIndex.from_database()
        return _CACHED_INDEX


async def aget_station_index() -> StationSpatialIndex:
    """Async accessor returning the cached index immediately or loading off the event loop."""
    if _CACHED_INDEX is not None:
        return _CACHED_INDEX
    return await sync_to_async(get_station_index, thread_sensitive=True)()


def reset_station_index() -> None:
    """Invalidate the cached StationSpatialIndex (used after station reloads and in tests)."""
    global _CACHED_INDEX
    with _INDEX_LOCK:
        _CACHED_INDEX = None
