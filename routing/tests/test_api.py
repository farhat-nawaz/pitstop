import json
import math
from decimal import Decimal

import httpx
import pytest
from django.core.cache import cache
from django.test import AsyncClient
from ninja.testing import TestAsyncClient

from routing import api as api_module
from routing.models import FuelStation, USPlace
from routing.services.geometry import EARTH_RADIUS_MILES, METERS_PER_MILE
from routing.services.route_planner import RoutePlanner
from routing.services.spatial_index import reset_station_index


def _offset_lon(miles: float, lat: float = 35.0) -> float:
    return math.degrees(miles / (EARTH_RADIUS_MILES * math.cos(math.radians(lat))))


@pytest.fixture(autouse=True)
def _clean_state() -> None:
    cache.clear()
    reset_station_index()
    yield
    cache.clear()
    reset_station_index()


def _make_osrm_response(coords: list[list[float]], miles: float, minutes: float) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "code": "Ok",
            "routes": [
                {
                    "distance": miles * METERS_PER_MILE,
                    "duration": minutes * 60.0,
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            ],
        },
    )


async def _seed_corridor_db() -> tuple[list[list[float]], float]:
    """Seed a synthetic 1,200-mile east-west US corridor with cities and 6 fuel stations."""
    lat = 35.0
    start_lon = -105.0
    total_miles = 1200.0
    end_lon = start_lon + _offset_lon(total_miles, lat)

    await USPlace.objects.acreate(
        name="Startville",
        state="NM",
        place_type=USPlace.PlaceType.CITY,
        latitude=lat,
        longitude=start_lon,
    )
    await USPlace.objects.acreate(
        name="Regionaltown",
        state="NM",
        place_type=USPlace.PlaceType.CITY,
        latitude=lat,
        longitude=start_lon + _offset_lon(300.0, lat),
    )
    await USPlace.objects.acreate(
        name="Endburg",
        state="TN",
        place_type=USPlace.PlaceType.CITY,
        latitude=lat,
        longitude=end_lon,
    )
    await USPlace.objects.acreate(
        name="Honolulu",
        state="HI",
        place_type=USPlace.PlaceType.CITY,
        latitude=21.3069,
        longitude=-157.8583,
    )

    station_specs = [
        (1, "START EXPENSIVE", 150.0, "3.800", "NM"),
        (2, "START CHEAP", 350.0, "2.900", "OK"),
        (3, "MID CHEAP", 460.0, "2.750", "OK"),
        (4, "MID EAST", 880.0, "3.100", "AR"),
        (5, "NEAR FINISH", 1120.0, "3.400", "TN"),
    ]
    for opis_id, name, mile, price, state in station_specs:
        await FuelStation.objects.acreate(
            opis_id=opis_id,
            name=name,
            address=f"I-40 EXIT {int(mile)}",
            city=f"Town{opis_id}",
            state=state,
            rack_id=100,
            retail_price=Decimal(price),
            latitude=lat,
            longitude=start_lon + _offset_lon(mile, lat),
        )

    coords = [
        [start_lon + _offset_lon(m, lat), lat] for m in range(0, int(total_miles) + 1, 20)
    ]
    return coords, total_miles


def _patch_planner(
    monkeypatch: pytest.MonkeyPatch,
    http_client: httpx.AsyncClient,
    *,
    max_osrm_retries: int = 0,
) -> None:
    def _factory() -> RoutePlanner:
        return RoutePlanner(http_client=http_client, max_osrm_retries=max_osrm_retries)

    monkeypatch.setattr(api_module, "get_route_planner", _factory)


@pytest.mark.django_db(transaction=True)
async def test_post_route_end_to_end_multi_stop_geojson_and_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coords, total_miles = await _seed_corridor_db()
    osrm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal osrm_calls
        osrm_calls += 1
        return _make_osrm_response(coords, miles=total_miles, minutes=1080.0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)

        resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Endburg, TN"},
        )
        assert resp.status_code == 200
        body = resp.json()

        # Verify summary invariants & 1-call budget
        summary = body["summary"]
        assert summary["vehicle_max_range_miles"] == 500.0
        assert summary["vehicle_mpg"] == 10.0
        assert summary["initial_fuel_percent"] == 100.0
        assert summary["initial_fuel_gallons"] == 50.0
        assert summary["total_gallons_consumed"] == pytest.approx(120.0)
        assert summary["total_gallons_purchased"] == pytest.approx(70.0, abs=0.05)
        assert summary["external_api_calls"] == 1
        assert summary["cached"] is False
        assert osrm_calls == 1

        # Verify multi-stop plan & exact penny reconciliation
        stops = body["fuel_stops"]
        assert len(stops) >= 2
        # Coasts past expensive OPIS 1 (mile 150) and OPIS 2 (mile 350) to cheap OPIS 3 (mile 460)
        assert stops[0]["opis_id"] == 3
        assert stops[0]["mile_marker"] <= 500.0
        summed_en_route = sum((Decimal(s["cost"]) for s in stops), Decimal("0.00"))
        assert Decimal(summary["en_route_fuel_cost"]) == summed_en_route
        assert Decimal(summary["total_fuel_cost"]) == (
            Decimal(summary["initial_fuel_cost"]) + summed_en_route
        )

        # Verify GeoJSON map payload and bounds (no legacy encoded_polyline / map_preview_url)
        route = body["route"]
        assert route["total_distance_miles"] == pytest.approx(1200.0)
        assert len(route["bounds"]) == 4
        assert "encoded_polyline" not in route
        assert "map_preview_url" not in route

        geojson = route["geojson"]
        assert geojson["type"] == "FeatureCollection"
        kinds = [f["properties"]["kind"] for f in geojson["features"]]
        assert kinds[0] == "route"
        assert kinds[1] == "start"
        assert kinds[2] == "finish"
        assert kinds[3:] == ["fuel_stop"] * len(stops)

        # Second identical request hits response cache -> 0 external calls!
        resp2 = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Endburg, TN"},
        )
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["summary"]["cached"] is True
        assert body2["summary"]["external_api_calls"] == 0
        assert body2["summary"]["total_fuel_cost"] == summary["total_fuel_cost"]
        assert osrm_calls == 1


@pytest.mark.django_db(transaction=True)
async def test_get_route_and_coordinate_object_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    coords, total_miles = await _seed_corridor_db()

    def handler(request: httpx.Request) -> httpx.Response:
        return _make_osrm_response(coords, miles=total_miles, minutes=1080.0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)

        # GET query-parameter endpoint
        get_resp = await client.get(
            "/v1/route/?start=Startville,%20NM&finish=Endburg,%20TN&corridor_miles=10"
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["summary"]["total_stops"] >= 2

        # POST with {lat, lon} matching the same coordinates hits RoutePlanner cache (0 calls!)
        start_lon, start_lat = coords[0]
        end_lon, end_lat = coords[-1]
        coord_resp = await client.post(
            "/v1/route/",
            json={
                "start": {"lat": start_lat, "lon": start_lon},
                "finish": {"lat": end_lat, "lon": end_lon},
            },
        )
        assert coord_resp.status_code == 200
        assert coord_resp.json()["summary"]["cached"] is True
        assert coord_resp.json()["summary"]["external_api_calls"] == 0

        # Cold POST with {lat, lon} after cache clear makes exactly 1 OSRM call
        cache.clear()
        cold_coord_resp = await client.post(
            "/v1/route/",
            json={
                "start": {"lat": start_lat, "lon": start_lon},
                "finish": {"lat": end_lat, "lon": end_lon},
            },
        )
        assert cold_coord_resp.status_code == 200
        assert cold_coord_resp.json()["summary"]["external_api_calls"] == 1


@pytest.mark.django_db(transaction=True)
async def test_sub_500_mile_trip_and_zero_distance_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_corridor_db()
    osrm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal osrm_calls
        osrm_calls += 1
        return _make_osrm_response(
            [[-105.0, 35.0], [-105.0 + _offset_lon(300.0, 35.0), 35.0]],
            miles=300.0,
            minutes=270.0,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)

        # 300-mile trip completes on full 500 mi tank -> 0 stops, 30 gal priced at first station
        short_resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Regionaltown, NM"},
        )
        assert short_resp.status_code == 200
        short_body = short_resp.json()
        assert short_body["fuel_stops"] == []
        assert short_body["summary"]["total_stops"] == 0
        assert short_body["summary"]["total_gallons_consumed"] == pytest.approx(30.0)
        assert short_body["summary"]["total_gallons_purchased"] == 0.0
        assert short_body["summary"]["en_route_fuel_cost"] == "0.00"
        # First corridor station along [0, 300] is OPIS 1 at mile 150 ($3.800/gal * 30 = $114.00)
        assert short_body["summary"]["initial_fuel_cost"] == "114.00"
        assert short_body["summary"]["total_fuel_cost"] == "114.00"
        assert short_body["summary"]["average_price_per_gallon"] == "3.800"
        assert osrm_calls == 1

        # Identical start & finish short-circuits with 0 OSRM calls
        zero_resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Startville, NM"},
        )
        assert zero_resp.status_code == 200
        zero_body = zero_resp.json()
        assert zero_body["route"]["total_distance_miles"] == 0.0
        assert zero_body["fuel_stops"] == []
        assert zero_body["summary"]["total_fuel_cost"] == "0.00"
        assert zero_body["summary"]["external_api_calls"] == 0
        assert osrm_calls == 1


@pytest.mark.django_db(transaction=True)
async def test_street_addresses_use_concurrent_photon_and_cap_osrm_retries_at_3_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coords, total_miles = await _seed_corridor_db()
    start_lon, start_lat = coords[0]
    end_lon, end_lat = coords[-1]
    osrm_attempts = 0

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if "photon" in str(request.url):
            q = request.url.params.get("q", "")
            lon, lat = (start_lon, start_lat) if "100 Start" in q else (end_lon, end_lat)
            return httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "geometry": {"type": "Point", "coordinates": [lon, lat]},
                            "properties": {"countrycode": "US", "name": q},
                        }
                    ]
                },
            )
        return _make_osrm_response(coords, miles=total_miles, minutes=1080.0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as http_client:
        _patch_planner(monkeypatch, http_client, max_osrm_retries=1)
        client = TestAsyncClient(api_module.api)

        resp = await client.post(
            "/v1/route/",
            json={"start": "100 Start Rd, Startville", "finish": "200 End Ave, Endburg"},
        )
        assert resp.status_code == 200
        assert resp.json()["summary"]["external_api_calls"] == 3

    # When 2 fresh Photon lookups occur and OSRM returns 503, retries must be capped at 0
    # so total external calls never exceed 3 (2 Photon + 1 OSRM = 3, never 4).
    cache.clear()

    def flaky_osrm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal osrm_attempts
        if "photon" in str(request.url):
            q = request.url.params.get("q", "")
            lon, lat = (start_lon, start_lat) if "300 Start" in q else (end_lon, end_lat)
            return httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "geometry": {"type": "Point", "coordinates": [lon, lat]},
                            "properties": {"countrycode": "US", "name": q},
                        }
                    ]
                },
            )
        osrm_attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_osrm_handler)) as http_client:
        _patch_planner(monkeypatch, http_client, max_osrm_retries=1)
        client = TestAsyncClient(api_module.api)

        resp = await client.post(
            "/v1/route/",
            json={"start": "300 Start Rd, Startville", "finish": "400 End Ave, Endburg"},
        )
        assert resp.status_code == 502
        assert osrm_attempts == 1


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ({"start": "Toronto, ON", "finish": "Endburg, TN"}, "non_us_location"),
        ({"start": "Startville, NM", "finish": "London, UK"}, "non_us_location"),
        (
            {"start": {"lat": 51.5074, "lon": -0.1278}, "finish": "Endburg, TN"},
            "non_us_location",
        ),
        (
            {"start": {"lat": 43.6532, "lon": -79.3832}, "finish": "Endburg, TN"},
            "non_us_location",
        ),
        (
            {"start": {"lat": 32.5149, "lon": -117.0382}, "finish": "Endburg, TN"},
            "non_us_location",
        ),
        ({"start": "", "finish": "Endburg, TN"}, "invalid_location"),
        ({"start": "00000", "finish": "Endburg, TN"}, "invalid_location"),
    ],
)
async def test_api_returns_400_for_invalid_or_non_us_locations_with_zero_osrm_calls(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
    expected_code: str,
) -> None:
    await _seed_corridor_db()
    http_called = False

    def fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_called
        http_called = True
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)
        resp = await client.post("/v1/route/", json=payload)

    assert resp.status_code == 400
    assert resp.json()["error"] == expected_code
    assert http_called is False


@pytest.mark.django_db(transaction=True)
async def test_api_returns_422_for_unroutable_and_insufficient_fuel_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_corridor_db()

    # 1. OSRM NoRoute -> 422 unroutable
    def no_route_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": "NoRoute"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(no_route_handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)
        resp = await client.post(
            "/v1/route/",
            json={"start": "Honolulu, HI", "finish": "Endburg, TN"},
        )
        assert resp.status_code == 422
        assert resp.json()["error"] == "unroutable"

    # 2. Empty station database on a 600-mile trip -> 422 insufficient_fuel_coverage
    await FuelStation.objects.all().adelete()
    reset_station_index()

    def desert_handler(request: httpx.Request) -> httpx.Response:
        return _make_osrm_response(
            [[-105.0, 35.0], [-95.0, 35.0]],
            miles=600.0,
            minutes=540.0,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(desert_handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)
        resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Endburg, TN"},
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "insufficient_fuel_coverage"
        assert body["details"]["initial_range_miles"] == 500.0


@pytest.mark.django_db(transaction=True)
async def test_api_returns_502_on_upstream_failure_and_does_not_cache_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coords, total_miles = await _seed_corridor_db()
    calls = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("OSRM timeout")
        return _make_osrm_response(coords, miles=total_miles, minutes=1080.0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)) as http_client:
        _patch_planner(monkeypatch, http_client)
        client = TestAsyncClient(api_module.api)

        err_resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Endburg, TN"},
        )
        assert err_resp.status_code == 502
        assert err_resp.json()["error"] == "upstream_service_error"

        # Subsequent retry succeeds because 502 error was never cached
        ok_resp = await client.post(
            "/v1/route/",
            json={"start": "Startville, NM", "finish": "Endburg, TN"},
        )
        assert ok_resp.status_code == 200
        assert calls == 2


@pytest.mark.django_db(transaction=True)
async def test_api_validation_errors_and_openapi_contract() -> None:
    client = AsyncClient()

    # Missing required fields -> Pydantic 422
    bad_post = await client.post(
        "/api/v1/route/",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert bad_post.status_code == 422

    # Invalid corridor_miles on GET -> 400
    bad_get = await client.get(
        "/api/v1/route/?start=Austin,%20TX&finish=Dallas,%20TX&corridor_miles=0"
    )
    assert bad_get.status_code == 400

    # OpenAPI schema documents both GET and POST on /api/v1/route/ with all status codes
    schema_resp = await client.get("/api/openapi.json")
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    assert "/api/v1/route/" in paths
    for method in ("get", "post"):
        responses = paths["/api/v1/route/"][method]["responses"]
        for status in ("200", "400", "422", "502"):
            assert status in responses
