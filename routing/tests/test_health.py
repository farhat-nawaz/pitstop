from django.test import AsyncClient
from ninja.testing import TestAsyncClient

from routing.api import api


async def test_health_endpoint_via_ninja_async_client() -> None:
    client = TestAsyncClient(api)
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "routing_provider": "osrm",
        "vehicle_max_range_miles": 500.0,
        "vehicle_mpg": 10.0,
        "initial_fuel_percent": 5.0,
    }


async def test_health_and_openapi_via_django_async_client() -> None:
    client = AsyncClient()

    health_resp = await client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    openapi_resp = await client.get("/api/openapi.json")
    assert openapi_resp.status_code == 200
    schema = openapi_resp.json()
    assert schema["info"]["title"] == "USA Fuel-Optimal Route Planner API"
    assert "/api/health" in schema["paths"]
