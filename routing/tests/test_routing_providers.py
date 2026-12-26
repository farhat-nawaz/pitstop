import json

import httpx
import pytest
from django.core.cache import cache

from routing.exceptions import UnroutableError, UpstreamServiceError
from routing.services.geometry import METERS_PER_MILE
from routing.services.routing_providers import (
    CachedRoutingProvider,
    OpenRouteServiceProvider,
    OSRMRoutingProvider,
    RouteResult,
    get_routing_provider,
)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    cache.clear()


def _mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _osrm_ok_payload(distance_m: float = 314_500.0, duration_s: float = 10_800.0) -> dict:
    return {
        "code": "Ok",
        "routes": [
            {
                "distance": distance_m,
                "duration": duration_s,
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-97.7431, 30.2672], [-97.1467, 31.5493], [-96.7970, 32.7767]],
                },
            }
        ],
    }


def _ors_ok_payload(distance_m: float = 314_500.0, duration_s: float = 10_800.0) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "summary": {"distance": distance_m, "duration": duration_s},
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-97.7431, 30.2672], [-96.7970, 32.7767]],
                },
            }
        ],
    }


# --- OSRMRoutingProvider tests ---


async def test_osrm_happy_path_url_order_and_unit_conversion() -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json=_osrm_ok_payload(distance_m=160_934.4, duration_s=5400.0))

    async with _mock_client(handler) as client:
        provider = OSRMRoutingProvider(base_url="https://osrm.test", http_client=client)
        result = await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)

    assert len(captured_urls) == 1
    # Verify OSRM expects lon,lat order
    assert "/route/v1/driving/-97.743100,30.267200;-96.797000,32.776700" in captured_urls[0]
    assert result.total_distance_miles == pytest.approx(100.0)
    assert result.estimated_duration_minutes == pytest.approx(90.0)
    assert len(result.coordinates) == 3
    assert result.provider == "osrm"
    assert result.external_calls == 1


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (200, "NoRoute"),
        (200, "NoSegment"),
        (400, "NoRoute"),
        (400, "NoSegment"),
    ],
)
async def test_osrm_unroutable_codes_raise_unroutable_without_retrying(
    status_code: int, code: str
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"code": code, "message": "Impossible route"})

    async with _mock_client(handler) as client:
        provider = OSRMRoutingProvider(http_client=client, max_retries=2)
        with pytest.raises(UnroutableError):
            await provider.get_route(21.3069, -157.8583, 34.0522, -118.2437)

    assert calls == 1


async def test_osrm_retries_transient_503_and_counts_external_calls() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json=_osrm_ok_payload())

    async with _mock_client(handler) as client:
        provider = OSRMRoutingProvider(http_client=client, max_retries=1)
        result = await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)

    assert calls == 2
    assert result.external_calls == 2


async def test_osrm_exhausted_retries_raises_upstream_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout")

    async with _mock_client(handler) as client:
        provider = OSRMRoutingProvider(http_client=client, max_retries=1)
        with pytest.raises(UpstreamServiceError, match="timed out"):
            await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)

    assert calls == 2


@pytest.mark.parametrize(
    "scenario",
    [
        "http_429",
        "http_500",
        "http_400_non_json",
        "invalid_json",
        "non_dict_json",
        "unexpected_code",
        "empty_routes",
        "bad_geometry",
        "single_coord",
        "non_numeric_coord",
        "negative_distance",
        "bool_duration",
    ],
)
async def test_osrm_malformed_and_error_responses_raise_upstream_error(scenario: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "http_429":
            return httpx.Response(429, text="Rate limited")
        if scenario == "http_500":
            return httpx.Response(500, text="Boom")
        if scenario == "http_400_non_json":
            return httpx.Response(400, text="Bad request")
        if scenario == "invalid_json":
            return httpx.Response(200, content=b"{bad")
        if scenario == "non_dict_json":
            return httpx.Response(200, content=json.dumps([1, 2, 3]).encode())
        if scenario == "unexpected_code":
            return httpx.Response(200, json={"code": "InvalidQuery"})
        if scenario == "empty_routes":
            return httpx.Response(200, json={"code": "Ok", "routes": []})
        if scenario == "bad_geometry":
            return httpx.Response(
                200, json={"code": "Ok", "routes": [{"distance": 100, "duration": 10}]}
            )
        if scenario == "single_coord":
            return httpx.Response(
                200,
                json={
                    "code": "Ok",
                    "routes": [
                        {
                            "distance": 100,
                            "duration": 10,
                            "geometry": {"coordinates": [[-97.7, 30.2]]},
                        }
                    ],
                },
            )
        if scenario == "non_numeric_coord":
            return httpx.Response(
                200,
                json={
                    "code": "Ok",
                    "routes": [
                        {
                            "distance": 100,
                            "duration": 10,
                            "geometry": {"coordinates": [["bad", 30.2], [-96.8, 32.7]]},
                        }
                    ],
                },
            )
        if scenario == "negative_distance":
            return httpx.Response(200, json=_osrm_ok_payload(distance_m=-10.0))
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [
                    {
                        "distance": 1000,
                        "duration": True,
                        "geometry": {"coordinates": [[-97.7, 30.2], [-96.8, 32.7]]},
                    }
                ],
            },
        )

    async with _mock_client(handler) as client:
        provider = OSRMRoutingProvider(http_client=client, max_retries=0)
        with pytest.raises(UpstreamServiceError):
            await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)


# --- OpenRouteServiceProvider tests ---


async def test_ors_requires_api_key_without_network_call() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=_ors_ok_payload())

    async with _mock_client(handler) as client:
        provider = OpenRouteServiceProvider(api_key="", http_client=client)
        with pytest.raises(UpstreamServiceError, match="ORS_API_KEY"):
            await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)
    assert called is False


async def test_ors_happy_path_sends_auth_and_geojson_coords() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        captured_body.update(json.loads(request.content.decode()))
        return httpx.Response(
            200, json=_ors_ok_payload(distance_m=50 * METERS_PER_MILE, duration_s=3600.0)
        )

    async with _mock_client(handler) as client:
        provider = OpenRouteServiceProvider(api_key="test-key-123", http_client=client)
        result = await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)

    assert captured_headers.get("authorization") == "test-key-123"
    assert captured_body["coordinates"] == [[-97.7431, 30.2672], [-96.7970, 32.7767]]
    assert result.total_distance_miles == pytest.approx(50.0)
    assert result.estimated_duration_minutes == pytest.approx(60.0)
    assert result.provider == "ors"
    assert result.external_calls == 1


@pytest.mark.parametrize("ors_code", [2009, 2010])
async def test_ors_unroutable_error_codes_raise_unroutable(ors_code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": {"code": ors_code, "message": "Route could not be found"}}
        )

    async with _mock_client(handler) as client:
        provider = OpenRouteServiceProvider(api_key="test-key", http_client=client)
        with pytest.raises(UnroutableError):
            await provider.get_route(21.3069, -157.8583, 34.0522, -118.2437)


@pytest.mark.parametrize("scenario", ["timeout", "http_401", "http_500", "invalid_json", "empty"])
async def test_ors_upstream_failures_raise_upstream_error(scenario: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "timeout":
            raise httpx.ReadTimeout("timed out")
        if scenario == "http_401":
            return httpx.Response(401, json={"error": "Unauthorized"})
        if scenario == "http_500":
            return httpx.Response(500, text="Server Error")
        if scenario == "invalid_json":
            return httpx.Response(200, content=b"not-json")
        return httpx.Response(200, json={"features": []})

    async with _mock_client(handler) as client:
        provider = OpenRouteServiceProvider(api_key="test-key", http_client=client)
        with pytest.raises(UpstreamServiceError):
            await provider.get_route(30.2672, -97.7431, 32.7767, -96.7970)


# --- CachedRoutingProvider & Factory tests ---


async def test_cached_provider_caches_hits_and_short_circuits_zero_distance() -> None:
    calls = 0

    class CountingProvider:
        provider_name = "osrm"

        async def get_route(
            self, start_lat: float, start_lon: float, finish_lat: float, finish_lon: float
        ) -> RouteResult:
            nonlocal calls
            calls += 1
            return RouteResult(
                coordinates=((start_lon, start_lat), (finish_lon, finish_lat)),
                total_distance_miles=195.0,
                estimated_duration_minutes=180.0,
                provider="osrm",
                external_calls=1,
            )

    cached = CachedRoutingProvider(CountingProvider())

    # Identical coordinates short-circuit with 0 calls
    zero = await cached.get_route(30.2672, -97.7431, 30.2672, -97.7431)
    assert zero.total_distance_miles == 0.0
    assert zero.external_calls == 0
    assert calls == 0

    # Cold call invokes inner provider once
    first = await cached.get_route(30.2672, -97.7431, 32.7767, -96.7970)
    assert first.external_calls == 1
    assert calls == 1

    # Repeat call hits cache -> 0 external calls
    second = await cached.get_route(30.2672, -97.7431, 32.7767, -96.7970)
    assert second.external_calls == 0
    assert second.total_distance_miles == pytest.approx(195.0)
    assert calls == 1

    # Reversed direction uses a distinct cache key
    reverse = await cached.get_route(32.7767, -96.7970, 30.2672, -97.7431)
    assert reverse.external_calls == 1
    assert calls == 2


async def test_cached_provider_never_caches_errors() -> None:
    calls = 0

    class FlakyProvider:
        provider_name = "osrm"

        async def get_route(
            self, start_lat: float, start_lon: float, finish_lat: float, finish_lon: float
        ) -> RouteResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise UpstreamServiceError("transient")
            return RouteResult(
                coordinates=((start_lon, start_lat), (finish_lon, finish_lat)),
                total_distance_miles=50.0,
                estimated_duration_minutes=45.0,
                provider="osrm",
                external_calls=1,
            )

    cached = CachedRoutingProvider(FlakyProvider())
    with pytest.raises(UpstreamServiceError):
        await cached.get_route(30.2672, -97.7431, 32.7767, -96.7970)

    # Second call succeeds because the prior error was not cached
    ok = await cached.get_route(30.2672, -97.7431, 32.7767, -96.7970)
    assert ok.total_distance_miles == 50.0
    assert calls == 2


def test_get_routing_provider_factory() -> None:
    p_osrm = get_routing_provider(provider_name="osrm", use_cache=True)
    assert isinstance(p_osrm, CachedRoutingProvider)
    assert p_osrm.provider_name == "osrm"

    p_osrm_raw = get_routing_provider(provider_name="osrm", use_cache=False)
    assert isinstance(p_osrm_raw, OSRMRoutingProvider)

    p_ors = get_routing_provider(provider_name="ors", use_cache=False)
    assert isinstance(p_ors, OpenRouteServiceProvider)

    with pytest.raises(ValueError, match="Unsupported routing provider"):
        get_routing_provider(provider_name="google")
