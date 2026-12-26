"""Async pluggable routing providers (OSRM default, OpenRouteService optional) with caching."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from django.conf import settings
from django.core.cache import cache

from routing.exceptions import UnroutableError, UpstreamServiceError
from routing.services.geometry import METERS_PER_MILE

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({502, 503, 504})
_ORS_UNROUTABLE_CODES: frozenset[int] = frozenset({2009, 2010})
_OSRM_UNROUTABLE_CODES: frozenset[str] = frozenset({"NoRoute", "NoSegment"})


@dataclass(frozen=True, slots=True)
class RouteResult:
    """Normalized driving route output independent of upstream routing provider."""

    coordinates: tuple[tuple[float, float], ...]  # GeoJSON (lon, lat) vertices
    total_distance_miles: float
    estimated_duration_minutes: float
    provider: str
    external_calls: int = 1


class RoutingProvider(Protocol):
    """Protocol implemented by all async routing backends."""

    provider_name: str

    async def get_route(
        self,
        start_lat: float,
        start_lon: float,
        finish_lat: float,
        finish_lon: float,
    ) -> RouteResult: ...


def _parse_linestring_coords(
    raw_coords: Any, provider_label: str
) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw_coords, list) or len(raw_coords) < 2:
        raise UpstreamServiceError(
            f"{provider_label} returned an invalid or empty route geometry."
        )
    parsed: list[tuple[float, float]] = []
    for item in raw_coords:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise UpstreamServiceError(f"{provider_label} returned a malformed coordinate vertex.")
        try:
            lon = float(item[0])
            lat = float(item[1])
        except (TypeError, ValueError) as exc:
            raise UpstreamServiceError(
                f"{provider_label} returned non-numeric route coordinates."
            ) from exc
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise UpstreamServiceError(f"{provider_label} returned non-finite route coordinates.")
        parsed.append((lon, lat))
    return tuple(parsed)


def _validate_non_negative_metric(raw: Any, field_name: str, provider_label: str) -> float:
    if isinstance(raw, bool):
        raise UpstreamServiceError(f"{provider_label} returned invalid {field_name}.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise UpstreamServiceError(f"{provider_label} returned non-numeric {field_name}.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise UpstreamServiceError(f"{provider_label} returned invalid {field_name}: {value}.")
    return value


class OSRMRoutingProvider:
    """Async OSRM driving route provider (zero-key default, 1 HTTP call per route)."""

    provider_name = "osrm"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 1,
    ) -> None:
        self._base_url = (base_url or settings.OSRM_BASE_URL).rstrip("/")
        self._http_client = http_client
        self._timeout = timeout_seconds or settings.HTTP_TIMEOUT_SECONDS
        self._max_retries = max(0, max_retries)

    async def get_route(
        self,
        start_lat: float,
        start_lon: float,
        finish_lat: float,
        finish_lon: float,
    ) -> RouteResult:
        url = (
            f"{self._base_url}/route/v1/driving/"
            f"{start_lon:.6f},{start_lat:.6f};{finish_lon:.6f},{finish_lat:.6f}"
        )
        params = {
            "overview": "full",
            "geometries": "geojson",
            "steps": "false",
        }

        payload, attempts = await self._request_json(url, params)
        code = payload.get("code")
        if code in _OSRM_UNROUTABLE_CODES:
            raise UnroutableError(
                "No drivable route found between the specified US locations.",
                details={"provider": self.provider_name, "osrm_code": code},
            )
        if code != "Ok":
            raise UpstreamServiceError(
                f"OSRM returned unexpected status code: '{code}'.",
                details={"provider": self.provider_name, "osrm_code": code},
            )

        routes = payload.get("routes")
        if not isinstance(routes, list) or not routes:
            raise UpstreamServiceError("OSRM returned no routes for status 'Ok'.")

        primary = routes[0]
        if not isinstance(primary, dict):
            raise UpstreamServiceError("OSRM returned malformed route entry.")

        distance_m = _validate_non_negative_metric(primary.get("distance"), "distance", "OSRM")
        duration_s = _validate_non_negative_metric(primary.get("duration"), "duration", "OSRM")
        geometry = primary.get("geometry") or {}
        coords = _parse_linestring_coords(geometry.get("coordinates"), "OSRM")

        return RouteResult(
            coordinates=coords,
            total_distance_miles=distance_m / METERS_PER_MILE,
            estimated_duration_minutes=duration_s / 60.0,
            provider=self.provider_name,
            external_calls=attempts,
        )

    async def _request_json(self, url: str, params: dict[str, str]) -> tuple[dict[str, Any], int]:
        attempts = 0
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            attempts = attempt + 1
            try:
                if self._http_client is not None:
                    response = await self._http_client.get(
                        url, params=params, timeout=self._timeout
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout) as client:
                        response = await client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    continue
                raise UpstreamServiceError(
                    "OSRM routing service timed out or could not be reached."
                ) from exc

            if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt < self._max_retries:
                continue

            # OSRM returns HTTP 400 with JSON {"code": "NoRoute"} for unroutable pairs.
            if response.status_code == 400:
                try:
                    error_body = response.json()
                except ValueError:
                    error_body = None
                if (
                    isinstance(error_body, dict)
                    and error_body.get("code") in _OSRM_UNROUTABLE_CODES
                ):
                    return error_body, attempts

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
            return data, attempts

        raise UpstreamServiceError(
            "OSRM routing service failed after retries."
        ) from last_error


class OpenRouteServiceProvider:
    """Async OpenRouteService driving route provider (requires ORS_API_KEY)."""

    provider_name = "ors"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else settings.ORS_API_KEY).strip()
        self._base_url = (base_url or settings.ORS_BASE_URL).rstrip("/")
        self._http_client = http_client
        self._timeout = timeout_seconds or settings.HTTP_TIMEOUT_SECONDS

    async def get_route(
        self,
        start_lat: float,
        start_lon: float,
        finish_lat: float,
        finish_lon: float,
    ) -> RouteResult:
        if not self._api_key:
            raise UpstreamServiceError(
                "OpenRouteService API key (ORS_API_KEY) is not configured."
            )

        url = f"{self._base_url}/v2/directions/driving-car/geojson"
        headers = {
            "Authorization": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/geo+json",
        }
        body = {"coordinates": [[start_lon, start_lat], [finish_lon, finish_lat]]}

        try:
            if self._http_client is not None:
                response = await self._http_client.post(
                    url, headers=headers, json=body, timeout=self._timeout
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(url, headers=headers, json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise UpstreamServiceError(
                "OpenRouteService timed out or could not be reached."
            ) from exc

        if response.status_code >= 400:
            try:
                err_data = response.json()
            except ValueError:
                err_data = None
            err_code = (
                (err_data.get("error") or {}).get("code")
                if isinstance(err_data, dict) and isinstance(err_data.get("error"), dict)
                else None
            )
            if err_code in _ORS_UNROUTABLE_CODES:
                raise UnroutableError(
                    "No drivable route found between the specified US locations.",
                    details={"provider": self.provider_name, "ors_code": err_code},
                )
            raise UpstreamServiceError(
                f"OpenRouteService returned HTTP {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamServiceError("OpenRouteService returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise UpstreamServiceError("OpenRouteService returned non-object JSON.")

        features = data.get("features")
        if not isinstance(features, list) or not features:
            raise UpstreamServiceError("OpenRouteService returned no route features.")

        feature = features[0]
        if not isinstance(feature, dict):
            raise UpstreamServiceError("OpenRouteService returned malformed route feature.")

        summary = (feature.get("properties") or {}).get("summary") or {}
        distance_m = _validate_non_negative_metric(
            summary.get("distance"), "distance", "OpenRouteService"
        )
        duration_s = _validate_non_negative_metric(
            summary.get("duration"), "duration", "OpenRouteService"
        )
        coords = _parse_linestring_coords(
            (feature.get("geometry") or {}).get("coordinates"),
            "OpenRouteService",
        )

        return RouteResult(
            coordinates=coords,
            total_distance_miles=distance_m / METERS_PER_MILE,
            estimated_duration_minutes=duration_s / 60.0,
            provider=self.provider_name,
            external_calls=1,
        )


def _route_cache_key(
    provider_name: str,
    start_lat: float,
    start_lon: float,
    finish_lat: float,
    finish_lon: float,
) -> str:
    raw = (
        f"{provider_name}:{start_lat:.5f},{start_lon:.5f}->"
        f"{finish_lat:.5f},{finish_lon:.5f}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"route:v1:{digest}"


class CachedRoutingProvider:
    """Async caching & zero-distance decorator around any RoutingProvider."""

    def __init__(
        self,
        inner: RoutingProvider,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._inner = inner
        self.provider_name = inner.provider_name
        self._ttl = ttl_seconds if ttl_seconds is not None else settings.ROUTE_CACHE_TTL_SECONDS

    async def get_route(
        self,
        start_lat: float,
        start_lon: float,
        finish_lat: float,
        finish_lon: float,
    ) -> RouteResult:
        # Short-circuit identical coordinates with 0 external HTTP calls.
        if abs(start_lat - finish_lat) < 1e-6 and abs(start_lon - finish_lon) < 1e-6:
            return RouteResult(
                coordinates=((start_lon, start_lat), (finish_lon, finish_lat)),
                total_distance_miles=0.0,
                estimated_duration_minutes=0.0,
                provider=self.provider_name,
                external_calls=0,
            )

        key = _route_cache_key(self.provider_name, start_lat, start_lon, finish_lat, finish_lon)
        cached = await cache.aget(key)
        if cached is not None:
            return RouteResult(
                coordinates=tuple(tuple(pt) for pt in cached["coordinates"]),
                total_distance_miles=cached["total_distance_miles"],
                estimated_duration_minutes=cached["estimated_duration_minutes"],
                provider=cached["provider"],
                external_calls=0,
            )

        result = await self._inner.get_route(start_lat, start_lon, finish_lat, finish_lon)
        await cache.aset(
            key,
            {
                "coordinates": list(result.coordinates),
                "total_distance_miles": result.total_distance_miles,
                "estimated_duration_minutes": result.estimated_duration_minutes,
                "provider": result.provider,
            },
            timeout=self._ttl,
        )
        return result


def get_routing_provider(
    *,
    provider_name: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    use_cache: bool = True,
) -> RoutingProvider:
    """Instantiate the configured async routing provider."""
    selected = (provider_name or settings.ROUTING_PROVIDER).strip().lower()
    if selected == "osrm":
        provider: RoutingProvider = OSRMRoutingProvider(http_client=http_client)
    elif selected in {"ors", "openrouteservice"}:
        provider = OpenRouteServiceProvider(http_client=http_client)
    else:
        raise ValueError(f"Unsupported routing provider: '{selected}'. Expected 'osrm' or 'ors'.")

    return CachedRoutingProvider(provider) if use_cache else provider
