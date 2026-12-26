import math
import time
from decimal import Decimal

import numpy as np
import pytest

from routing.models import FuelStation
from routing.services.geometry import (
    EARTH_RADIUS_MILES,
    haversine_miles,
    resample_route_polyline,
)
from routing.services.spatial_index import (
    IndexedStation,
    StationSpatialIndex,
    aget_station_index,
    get_station_index,
    reset_station_index,
)


def _offset_lat_deg(miles: float) -> float:
    return math.degrees(miles / EARTH_RADIUS_MILES)


def _offset_lon_deg(miles: float, at_lat: float) -> float:
    return math.degrees(miles / (EARTH_RADIUS_MILES * math.cos(math.radians(at_lat))))


def _make_station(
    opis_id: int,
    lat: float,
    lon: float,
    price: str = "3.200",
    name: str | None = None,
) -> IndexedStation:
    return IndexedStation(
        opis_id=opis_id,
        name=name or f"STOP #{opis_id}",
        address="I-40",
        city="TestCity",
        state="TX",
        rack_id=100,
        retail_price=Decimal(price),
        latitude=lat,
        longitude=lon,
    )


def _east_west_route(length_miles: float, *, lat: float = 35.0, step_miles: float = 2.0):
    """Build a synthetic due-east route at ``lat`` of exact ``length_miles``."""
    start_lon = -110.0
    end_lon = start_lon + _offset_lon_deg(length_miles, lat)
    return resample_route_polyline(
        [(start_lon, lat), (end_lon, lat)],
        step_miles=step_miles,
        total_distance_miles=length_miles,
    )


def _point_along_route(
    mile: float, *, detour_north_miles: float = 0.0, lat: float = 35.0
) -> tuple[float, float]:
    start_lon = -110.0
    return (
        lat + _offset_lat_deg(detour_north_miles),
        start_lon + _offset_lon_deg(mile, lat),
    )


@pytest.fixture(autouse=True)
def _reset_singleton() -> None:
    reset_station_index()
    yield
    reset_station_index()


def test_empty_index_handles_queries_gracefully() -> None:
    index = StationSpatialIndex([])
    assert len(index) == 0
    route = _east_west_route(100.0)
    assert index.find_stations_along_route(route, corridor_miles=10.0) == []


@pytest.mark.parametrize("bad_corridor", [0.0, -5.0, float("nan"), float("inf")])
def test_invalid_corridor_miles_raises_value_error(bad_corridor: float) -> None:
    index = StationSpatialIndex([])
    route = _east_west_route(100.0)
    with pytest.raises(ValueError, match="corridor_miles"):
        index.find_stations_along_route(route, corridor_miles=bad_corridor)


def test_strict_corridor_boundary_deduplication_and_nearest_projection() -> None:
    route = _east_west_route(100.0, step_miles=1.0)
    lat_on, lon_on = _point_along_route(40.0, detour_north_miles=0.0)
    lat_in, lon_in = _point_along_route(50.0, detour_north_miles=9.5)
    lat_out, lon_out = _point_along_route(60.0, detour_north_miles=10.5)
    lat_far, lon_far = _point_along_route(70.0, detour_north_miles=30.0)

    index = StationSpatialIndex(
        [
            _make_station(1, lat_on, lon_on, price="3.10"),
            _make_station(2, lat_in, lon_in, price="3.00"),
            _make_station(3, lat_out, lon_out, price="2.50"),
            _make_station(4, lat_far, lon_far, price="1.99"),
        ]
    )

    hits = index.find_stations_along_route(route, corridor_miles=10.0)
    # Stations 3 (10.5 mi) and 4 (30 mi) are strictly excluded; Stations 1 and 2 appear ONCE each.
    assert [h.station.opis_id for h in hits] == [1, 2]

    assert hits[0].mile_marker == pytest.approx(40.0, abs=1.0)
    assert hits[0].detour_miles == pytest.approx(0.0, abs=0.5)

    assert hits[1].mile_marker == pytest.approx(50.0, abs=1.0)
    expected_detour = haversine_miles(lat_in, lon_in, 35.0, lon_in)
    assert hits[1].detour_miles == pytest.approx(expected_detour, abs=0.5)


def test_deterministic_sorting_by_mile_price_detour_and_opis_id() -> None:
    route = _east_west_route(100.0, step_miles=2.0)
    lat, lon = _point_along_route(20.0, detour_north_miles=0.0)
    lat_far, lon_far = _point_along_route(20.0, detour_north_miles=3.0)

    index = StationSpatialIndex(
        [
            _make_station(50, lat, lon, price="3.10"),
            _make_station(10, lat, lon, price="3.10"),
            _make_station(30, lat, lon, price="2.90"),
            _make_station(20, lat_far, lon_far, price="3.10"),
        ]
    )

    hits = index.find_stations_along_route(route, corridor_miles=10.0)
    # All project to mile 20: cheapest (30) first, then price 3.10 ordered by detour then opis_id
    assert [h.station.opis_id for h in hits] == [30, 10, 50, 20]


@pytest.mark.django_db(transaction=True)
async def test_database_load_and_async_singleton_lifecycle() -> None:
    await FuelStation.objects.acreate(
        opis_id=101,
        name="AUSTIN STOP",
        address="I-35",
        city="Austin",
        state="TX",
        rack_id=1,
        retail_price=Decimal("3.05000000"),
        latitude=30.2672,
        longitude=-97.7431,
    )

    idx1 = await aget_station_index()
    assert len(idx1) == 1

    # Second call returns exact same cached singleton instance
    idx2 = await aget_station_index()
    assert idx2 is idx1

    # Add a new station -> reset -> reloads cleanly
    await FuelStation.objects.acreate(
        opis_id=102,
        name="DALLAS STOP",
        address="I-35",
        city="Dallas",
        state="TX",
        rack_id=1,
        retail_price=Decimal("2.99000000"),
        latitude=32.7767,
        longitude=-96.7970,
    )
    reset_station_index()
    idx3 = await aget_station_index()
    assert idx3 is not idx1
    assert len(idx3) == 2


@pytest.mark.django_db
def test_sync_get_station_index_caches_and_resets() -> None:
    FuelStation.objects.create(
        opis_id=201,
        name="SYNC STOP",
        address="I-10",
        city="Houston",
        state="TX",
        rack_id=1,
        retail_price=Decimal("3.10000000"),
        latitude=29.7604,
        longitude=-95.3698,
    )
    idx1 = get_station_index()
    idx2 = get_station_index()
    assert idx1 is idx2
    assert len(idx1) == 1


def test_coast_to_coast_query_performance_with_6626_stations() -> None:
    rng = np.random.default_rng(42)
    lats = rng.uniform(25.0, 48.0, size=6626)
    lons = rng.uniform(-124.0, -68.0, size=6626)
    stations = [
        _make_station(i + 1, float(lats[i]), float(lons[i]), price="3.25")
        for i in range(6626)
    ]
    index = StationSpatialIndex(stations)

    # 2,800-mile route resampled every 2 miles -> 1,401 sample points
    route = resample_route_polyline(
        [(-74.0060, 40.7128), (-90.1994, 38.6270), (-118.2437, 34.0522)],
        step_miles=2.0,
        total_distance_miles=2800.0,
    )

    t0 = time.perf_counter()
    hits = index.find_stations_along_route(route, corridor_miles=10.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(hits) > 0
    assert elapsed_ms < 50.0, f"Corridor query took {elapsed_ms:.2f} ms (expected < 50 ms)"
