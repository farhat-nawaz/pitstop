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
        chord_radius = arc_miles_to_chord_miles(corridor_miles)
        hits_per_point = self._tree.query_ball_point(route_ecef, r=chord_radius)

        # Track the minimum Euclidean chord distance & closest route sample per station.
        best_match: dict[int, tuple[float, int]] = {}
        for route_idx, station_indices in enumerate(hits_per_point):
            if not station_indices:
                continue
            pt = route_ecef[route_idx]
            st_arr = np.asarray(station_indices, dtype=np.intp)
            chords = np.linalg.norm(self._ecef[st_arr] - pt, axis=1)
            for st_idx, chord in zip(station_indices, chords, strict=True):
                chord_f = float(chord)
                prev = best_match.get(st_idx)
                if prev is None or chord_f < prev[0]:
                    best_match[st_idx] = (chord_f, route_idx)

        results = [
            CorridorStation(
                station=self._stations[st_idx],
                mile_marker=float(sampled_route.mile_markers[best_route_idx]),
                detour_miles=chord_miles_to_arc_miles(min_chord),
            )
            for st_idx, (min_chord, best_route_idx) in best_match.items()
        ]
        return sorted(
            results,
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
