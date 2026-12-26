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


def test_empty_index_handles_all_queries_gracefully() -> None:
    index = StationSpatialIndex([])
    assert len(index) == 0
    route = _east_west_route(100.0)
    assert index.find_stations_along_route(route, corridor_miles=10.0) == []
    assert index.find_corridor_with_adaptive_widening(route, corridor_miles=10.0) == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"corridor_miles": 0.0}, "corridor_miles"),
        ({"corridor_miles": -5.0}, "corridor_miles"),
        ({"corridor_miles": float("nan")}, "corridor_miles"),
        ({"corridor_miles": float("inf")}, "corridor_miles"),
        ({"initial_range_miles": -1.0}, "initial_range_miles"),
        ({"max_range_miles": 0.0}, "max_range_miles"),
        ({"widening_tiers": (25.0, -10.0)}, "widening_tiers"),
    ],
)
def test_invalid_query_parameters_raise_value_error(kwargs: dict, match: str) -> None:
    index = StationSpatialIndex([])
    route = _east_west_route(100.0)
    with pytest.raises(ValueError, match=match):
        index.find_corridor_with_adaptive_widening(route, **kwargs)


def test_corridor_boundary_deduplication_and_nearest_projection() -> None:
    route = _east_west_route(100.0, step_miles=1.0)
    lat_on, lon_on = _point_along_route(40.0, detour_north_miles=0.0)
    lat_in, lon_in = _point_along_route(50.0, detour_north_miles=9.5)
    lat_out, lon_out = _point_along_route(60.0, detour_north_miles=10.5)

    index = StationSpatialIndex(
        [
            _make_station(1, lat_on, lon_on, price="3.10"),
            _make_station(2, lat_in, lon_in, price="3.00"),
            _make_station(3, lat_out, lon_out, price="2.50"),
        ]
    )

    hits = index.find_stations_along_route(route, corridor_miles=10.0)
    # Station 3 (10.5 mi off-route) excluded; Stations 1 and 2 appear ONCE each.
    assert [h.station.opis_id for h in hits] == [1, 2]

    assert hits[0].mile_marker == pytest.approx(40.0, abs=1.0)
    assert hits[0].detour_miles == pytest.approx(0.0, abs=0.5)
    assert hits[0].corridor_tier_miles == 10.0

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


def test_adaptive_widening_does_not_widen_when_base_corridor_is_covered() -> None:
    route = _east_west_route(200.0, step_miles=2.0)
    s1_lat, s1_lon = _point_along_route(10.0, detour_north_miles=1.0)
    s2_lat, s2_lon = _point_along_route(150.0, detour_north_miles=1.0)
    # Very cheap station 20 miles off-route should NOT be pulled in because base corridor suffices
    far_lat, far_lon = _point_along_route(80.0, detour_north_miles=20.0)

    index = StationSpatialIndex(
        [
            _make_station(1, s1_lat, s1_lon, price="3.50"),
            _make_station(2, s2_lat, s2_lon, price="3.50"),
            _make_station(3, far_lat, far_lon, price="2.00"),
        ]
    )

    hits = index.find_corridor_with_adaptive_widening(
        route,
        corridor_miles=10.0,
        initial_range_miles=25.0,
        max_range_miles=500.0,
        widening_tiers=(25.0, 50.0),
    )
    assert [h.station.opis_id for h in hits] == [1, 2]
    assert all(h.corridor_tier_miles == 10.0 for h in hits)


def test_adaptive_widening_skips_short_trips_within_initial_5_percent_range() -> None:
    route = _east_west_route(20.0, step_miles=2.0)
    far_lat, far_lon = _point_along_route(10.0, detour_north_miles=20.0)
    index = StationSpatialIndex([_make_station(1, far_lat, far_lon)])

    # Trip <= 25 mi finishes on initial 5% fuel -> no widening triggered
    hits = index.find_corridor_with_adaptive_widening(
        route, corridor_miles=10.0, initial_range_miles=25.0
    )
    assert hits == []


def test_adaptive_widening_bridges_start_gap_only() -> None:
    route = _east_west_route(200.0, step_miles=2.0)
    # No station in 10 mi corridor within first 25 mi, but one exists 18 mi off-route at mile 12.
    start_lat, start_lon = _point_along_route(12.0, detour_north_miles=18.0)
    mid_lat, mid_lon = _point_along_route(100.0, detour_north_miles=1.0)
    # Another 18 mi off-route station at mile 120 (covered segment) must NOT be pulled in!
    ignored_lat, ignored_lon = _point_along_route(120.0, detour_north_miles=18.0)

    index = StationSpatialIndex(
        [
            _make_station(1, start_lat, start_lon, price="3.30"),
            _make_station(2, mid_lat, mid_lon, price="3.10"),
            _make_station(3, ignored_lat, ignored_lon, price="2.10"),
        ]
    )

    hits = index.find_corridor_with_adaptive_widening(
        route, corridor_miles=10.0, initial_range_miles=25.0, max_range_miles=500.0
    )
    assert [h.station.opis_id for h in hits] == [1, 2]
    assert hits[0].corridor_tier_miles == 25.0
    assert hits[1].corridor_tier_miles == 10.0


def test_adaptive_widening_bridges_interior_and_end_gaps_progressively() -> None:
    route = _east_west_route(1100.0, step_miles=5.0)
    s_start = _make_station(1, *_point_along_route(10.0, detour_north_miles=1.0))
    # Interior gap 10 -> 580 (570 mi > 500): bridged at tier 25 by station at mile 300 (20 mi away)
    s_mid_bridge = _make_station(2, *_point_along_route(300.0, detour_north_miles=20.0))
    s_mid = _make_station(3, *_point_along_route(580.0, detour_north_miles=1.0))
    # End gap 580 -> 1100 (520 mi > 500): bridged at tier 50 by station at mile 850 (38 mi away)
    s_end_bridge = _make_station(4, *_point_along_route(850.0, detour_north_miles=38.0))

    index = StationSpatialIndex([s_start, s_mid_bridge, s_mid, s_end_bridge])

    hits = index.find_corridor_with_adaptive_widening(
        route,
        corridor_miles=10.0,
        initial_range_miles=25.0,
        max_range_miles=500.0,
        widening_tiers=(25.0, 50.0),
    )
    assert [h.station.opis_id for h in hits] == [1, 2, 3, 4]
    assert [h.corridor_tier_miles for h in hits] == [10.0, 25.0, 10.0, 50.0]


def test_adaptive_widening_handles_unbridgeable_desert_gracefully() -> None:
    route = _east_west_route(1000.0, step_miles=5.0)
    # Only one station at mile 10; nowhere near mile 500..1000 even at 50 mi corridor
    s_only = _make_station(1, *_point_along_route(10.0, detour_north_miles=1.0))
    index = StationSpatialIndex([s_only])

    hits = index.find_corridor_with_adaptive_widening(
        route, corridor_miles=10.0, initial_range_miles=25.0, max_range_miles=500.0
    )
    assert [h.station.opis_id for h in hits] == [1]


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
    hits = index.find_corridor_with_adaptive_widening(route, corridor_miles=10.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(hits) > 0
    # Must be comfortably sub-50ms (typically ~2-5ms)
    assert elapsed_ms < 50.0, f"Corridor query took {elapsed_ms:.2f} ms (expected < 50 ms)"
