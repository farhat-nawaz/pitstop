import json

import httpx
import pytest

from routing.exceptions import UnroutableError, UpstreamServiceError
from routing.services.routing_providers import (
    aclose_shared_http_client,
    fetch_osrm_route,
    get_shared_http_client,
)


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


async def test_osrm_happy_path_url_order_and_unit_conversion() -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(200, json=_osrm_ok_payload(distance_m=160_934.4, duration_s=5400.0))

    async with _mock_client(handler) as client:
        result = await fetch_osrm_route(
            30.2672,
            -97.7431,
            32.7767,
            -96.7970,
            base_url="https://osrm.test",
            http_client=client,
        )

    assert len(captured_urls) == 1
    assert "/route/v1/driving/-97.743100,30.267200;-96.797000,32.776700" in captured_urls[0]
    assert result.total_distance_miles == pytest.approx(100.0)
    assert result.estimated_duration_minutes == pytest.approx(90.0)
    assert len(result.coordinates) == 3
    assert result.provider == "osrm"
    assert result.external_calls == 1


async def test_osrm_short_circuits_identical_coordinates_with_zero_calls() -> None:
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    async with _mock_client(fail_if_called) as client:
        result = await fetch_osrm_route(30.2672, -97.7431, 30.2672, -97.7431, http_client=client)

    assert called is False
    assert result.total_distance_miles == 0.0
    assert result.estimated_duration_minutes == 0.0
    assert result.external_calls == 0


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
        with pytest.raises(UnroutableError):
            await fetch_osrm_route(
                21.3069, -157.8583, 34.0522, -118.2437, http_client=client, max_retries=2
            )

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
        result = await fetch_osrm_route(
            30.2672, -97.7431, 32.7767, -96.7970, http_client=client, max_retries=1
        )

    assert calls == 2
    assert result.external_calls == 2


async def test_osrm_exhausted_retries_raises_upstream_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout")

    async with _mock_client(handler) as client:
        with pytest.raises(UpstreamServiceError, match="timed out"):
            await fetch_osrm_route(
                30.2672, -97.7431, 32.7767, -96.7970, http_client=client, max_retries=1
            )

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
        with pytest.raises(UpstreamServiceError):
            await fetch_osrm_route(
                30.2672, -97.7431, 32.7767, -96.7970, http_client=client, max_retries=0
            )


async def test_shared_http_client_reuses_instance_and_closes_cleanly() -> None:
    c1 = get_shared_http_client()
    c2 = get_shared_http_client()
    assert c1 is c2
    assert not c1.is_closed

    await aclose_shared_http_client()
    assert c1.is_closed

    c3 = get_shared_http_client()
    assert c3 is not c1
    await aclose_shared_http_client()
