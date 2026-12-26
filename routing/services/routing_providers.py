"""Async OSRM driving route client with a shared persistent httpx.AsyncClient."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import httpx
from django.conf import settings

from routing.exceptions import UnroutableError, UpstreamServiceError
from routing.services.geometry import METERS_PER_MILE

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({502, 503, 504})
_OSRM_UNROUTABLE_CODES: frozenset[str] = frozenset({"NoRoute", "NoSegment"})

# Persistent keep-alive HTTP client per running asyncio event loop.
# Under Uvicorn ASGI this shares a single TLS connection pool across all requests,
# while remaining safe across per-test event loops in pytest-asyncio.
_LOOP_HTTP_CLIENTS: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    WeakKeyDictionary()
)


def get_shared_http_client() -> httpx.AsyncClient:
    """Return a persistent keep-alive httpx.AsyncClient bound to the current event loop."""
    loop = asyncio.get_running_loop()
    client = _LOOP_HTTP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=settings.HTTP_TIMEOUT_SECONDS,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        _LOOP_HTTP_CLIENTS[loop] = client
    return client


async def aclose_shared_http_client() -> None:
    """Close and remove the shared httpx.AsyncClient for the current event loop, if any."""
    loop = asyncio.get_running_loop()
    client = _LOOP_HTTP_CLIENTS.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


@dataclass(frozen=True, slots=True)
class RouteResult:
    """Normalized driving route output from OSRM."""

    coordinates: tuple[tuple[float, float], ...]  # GeoJSON (lon, lat) vertices
    total_distance_miles: float
    estimated_duration_minutes: float
    provider: str = "osrm"
    external_calls: int = 1


def _parse_linestring_coords(raw_coords: Any) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw_coords, list) or len(raw_coords) < 2:
        raise UpstreamServiceError("OSRM returned an invalid or empty route geometry.")
    parsed: list[tuple[float, float]] = []
    for item in raw_coords:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise UpstreamServiceError("OSRM returned a malformed coordinate vertex.")
        try:
            lon = float(item[0])
            lat = float(item[1])
        except (TypeError, ValueError) as exc:
            raise UpstreamServiceError("OSRM returned non-numeric route coordinates.") from exc
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise UpstreamServiceError("OSRM returned non-finite route coordinates.")
        parsed.append((lon, lat))
    return tuple(parsed)


def _validate_non_negative_metric(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool):
        raise UpstreamServiceError(f"OSRM returned invalid {field_name}.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise UpstreamServiceError(f"OSRM returned non-numeric {field_name}.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise UpstreamServiceError(f"OSRM returned invalid {field_name}: {value}.")
    return value


async def fetch_osrm_route(
    start_lat: float,
    start_lon: float,
    finish_lat: float,
    finish_lon: float,
    *,
    base_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float | None = None,
    max_retries: int = 1,
) -> RouteResult:
    """Fetch a driving route from OSRM with short-circuit zero-distance handling."""
    if abs(start_lat - finish_lat) < 1e-6 and abs(start_lon - finish_lon) < 1e-6:
        return RouteResult(
            coordinates=((start_lon, start_lat), (finish_lon, finish_lat)),
            total_distance_miles=0.0,
            estimated_duration_minutes=0.0,
            provider="osrm",
            external_calls=0,
        )

    resolved_base = (base_url or settings.OSRM_BASE_URL).rstrip("/")
    url = (
        f"{resolved_base}/route/v1/driving/"
        f"{start_lon:.6f},{start_lat:.6f};{finish_lon:.6f},{finish_lat:.6f}"
    )
    params = {"overview": "full", "geometries": "geojson", "steps": "false"}
    client = http_client if http_client is not None else get_shared_http_client()
    timeout = timeout_seconds if timeout_seconds is not None else settings.HTTP_TIMEOUT_SECONDS
    retries = max(0, max_retries)

    payload: dict[str, Any] | None = None
    attempts = 0
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        attempts = attempt + 1
        try:
            response = await client.get(url, params=params, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt < retries:
                continue
            raise UpstreamServiceError(
                "OSRM routing service timed out or could not be reached."
            ) from exc

        if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt < retries:
            continue

        # OSRM returns HTTP 400 with JSON {"code": "NoRoute"} for unroutable pairs.
        if response.status_code == 400:
            try:
                error_body = response.json()
            except ValueError:
                error_body = None
            if isinstance(error_body, dict) and error_body.get("code") in _OSRM_UNROUTABLE_CODES:
                payload = error_body
                break

        if response.status_code >= 400:
            raise UpstreamServiceError(
                f"OSRM routing service returned HTTP {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamServiceError("OSRM routing service returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise UpstreamServiceError("OSRM routing service returned non-object JSON.")
        payload = data
        break

    if payload is None:
        raise UpstreamServiceError("OSRM routing service failed after retries.") from last_error

    code = payload.get("code")
    if code in _OSRM_UNROUTABLE_CODES:
        raise UnroutableError(
            "No drivable route found between the specified US locations.",
            details={"provider": "osrm", "osrm_code": code},
        )
    if code != "Ok":
        raise UpstreamServiceError(
            f"OSRM returned unexpected status code: '{code}'.",
            details={"provider": "osrm", "osrm_code": code},
        )

    routes = payload.get("routes")
    if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict):
        raise UpstreamServiceError("OSRM returned no valid route entries for status 'Ok'.")

    primary = routes[0]
    distance_m = _validate_non_negative_metric(primary.get("distance"), "distance")
    duration_s = _validate_non_negative_metric(primary.get("duration"), "duration")
    coords = _parse_linestring_coords((primary.get("geometry") or {}).get("coordinates"))

    return RouteResult(
        coordinates=coords,
        total_distance_miles=distance_m / METERS_PER_MILE,
        estimated_duration_minutes=duration_s / 60.0,
        provider="osrm",
        external_calls=attempts,
    )
