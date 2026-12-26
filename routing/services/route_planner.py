"""Async route-planning orchestrator wiring geocoding, routing, spatial lookup, and optimizer."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any

from django.conf import settings
from django.core.cache import cache

from routing.services.fuel_optimizer import FuelPlan, optimize_fuel_stops
from routing.services.geocoding import LocationResolver, ResolvedLocation
from routing.services.geojson_builder import build_map_preview_url, build_route_geojson
from routing.services.geometry import (
    compute_bounds,
    encode_polyline,
    resample_route_polyline,
)
from routing.services.routing_providers import RouteResult, RoutingProvider, get_routing_provider
from routing.services.spatial_index import StationSpatialIndex, aget_station_index


def _normalize_input_for_cache(raw: str | Mapping[str, Any]) -> Any:
    if isinstance(raw, Mapping):
        lat = raw.get("lat", raw.get("latitude"))
        lon = raw.get("lon", raw.get("longitude"))
        return {"lat": lat, "lon": lon}
    if isinstance(raw, str):
        return raw.strip().lower()
    return raw


def _plan_cache_key(
    start: str | Mapping[str, Any],
    finish: str | Mapping[str, Any],
    corridor_miles: float,
    provider_name: str,
) -> str:
    canonical = json.dumps(
        {
            "start": _normalize_input_for_cache(start),
            "finish": _normalize_input_for_cache(finish),
            "corridor_miles": round(corridor_miles, 2),
            "provider": provider_name,
            "range": settings.VEHICLE_MAX_RANGE_MILES,
            "mpg": settings.VEHICLE_MPG,
            "init": settings.VEHICLE_INITIAL_FUEL_FRACTION,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"route_plan:v1:{digest}"


def _serialize_plan(
    *,
    start: ResolvedLocation,
    finish: ResolvedLocation,
    route: RouteResult,
    fuel_plan: FuelPlan,
    external_api_calls: int,
    compute_time_ms: float,
    cached: bool,
) -> dict[str, Any]:
    geojson = build_route_geojson(
        start=start,
        finish=finish,
        route=route,
        fuel_stops=fuel_plan.stops,
    )
    map_preview_url = build_map_preview_url(
        start=start,
        finish=finish,
        route=route,
        fuel_stops=fuel_plan.stops,
    )
    bounds = list(compute_bounds(route.coordinates))
    encoded = encode_polyline(route.coordinates)

    stops_payload = [
        {
            "sequence": stop.sequence,
            "opis_id": stop.station.opis_id,
            "name": stop.station.name,
            "address": stop.station.address,
            "city": stop.station.city,
            "state": stop.station.state,
            "latitude": round(stop.station.latitude, 6),
            "longitude": round(stop.station.longitude, 6),
            "mile_marker": stop.mile_marker,
            "distance_from_route_miles": stop.distance_from_route_miles,
            "price_per_gallon": f"{stop.price_per_gallon:.3f}",
            "gallons_purchased": round(stop.gallons_purchased, 2),
            "cost": f"{stop.cost:.2f}",
            "fuel_on_arrival_miles": stop.fuel_on_arrival_miles,
            "fuel_after_refuel_miles": stop.fuel_after_refuel_miles,
        }
        for stop in fuel_plan.stops
    ]

    return {
        "route": {
            "start": {
                "query": start.query,
                "label": start.label,
                "latitude": round(start.latitude, 6),
                "longitude": round(start.longitude, 6),
            },
            "finish": {
                "query": finish.query,
                "label": finish.label,
                "latitude": round(finish.latitude, 6),
                "longitude": round(finish.longitude, 6),
            },
            "total_distance_miles": round(route.total_distance_miles, 2),
            "estimated_duration_minutes": round(route.estimated_duration_minutes, 1),
            "bounds": [round(b, 6) for b in bounds],
            "encoded_polyline": encoded,
            "map_preview_url": map_preview_url,
            "geojson": geojson,
        },
        "fuel_stops": stops_payload,
        "summary": {
            "vehicle_max_range_miles": fuel_plan.vehicle_max_range_miles,
            "vehicle_mpg": fuel_plan.vehicle_mpg,
            "initial_fuel_percent": fuel_plan.initial_fuel_percent,
            "initial_fuel_gallons": fuel_plan.initial_fuel_gallons,
            "total_stops": len(stops_payload),
            "total_gallons_consumed": round(fuel_plan.total_gallons_consumed, 2),
            "total_gallons_purchased": round(fuel_plan.total_gallons_purchased, 2),
            "total_fuel_cost": f"{fuel_plan.total_fuel_cost:.2f}",
            "average_price_per_gallon": (
                f"{fuel_plan.average_price_per_gallon:.3f}"
                if fuel_plan.average_price_per_gallon is not None
                else None
            ),
            "external_api_calls": external_api_calls,
            "compute_time_ms": round(compute_time_ms, 2),
            "cached": cached,
        },
    }


class RoutePlanner:
    """Async end-to-end fuel-optimal USA route planner."""

    def __init__(
        self,
        *,
        resolver: LocationResolver | None = None,
        routing_provider: RoutingProvider | None = None,
        station_index: StationSpatialIndex | None = None,
        use_response_cache: bool = True,
    ) -> None:
        self._resolver = resolver or LocationResolver()
        self._routing_provider = routing_provider or get_routing_provider()
        self._station_index = station_index
        self._use_response_cache = use_response_cache

    async def plan_route(
        self,
        *,
        start: str | Mapping[str, Any],
        finish: str | Mapping[str, Any],
        corridor_miles: float | None = None,
    ) -> dict[str, Any]:
        corridor = (
            float(corridor_miles)
            if corridor_miles is not None
            else float(settings.DEFAULT_CORRIDOR_MILES)
        )
        cache_key = _plan_cache_key(
            start, finish, corridor, self._routing_provider.provider_name
        )

        if self._use_response_cache:
            t_cache = time.perf_counter()
            cached_payload = await cache.aget(cache_key)
            if cached_payload is not None:
                return {
                    **cached_payload,
                    "summary": {
                        **cached_payload["summary"],
                        "external_api_calls": 0,
                        "compute_time_ms": round((time.perf_counter() - t_cache) * 1000.0, 2),
                        "cached": True,
                    },
                }

        # 1. Resolve start & finish concurrently (0 HTTP calls for local USPlace / ZIP / coords).
        start_loc, finish_loc = await self._resolver.resolve_pair(start, finish)

        # 2. Fetch driving route asynchronously (1 HTTP call on cache miss, 0 on cache hit).
        route_result = await self._routing_provider.get_route(
            start_loc.latitude,
            start_loc.longitude,
            finish_loc.latitude,
            finish_loc.longitude,
        )

        # 3. Spatial corridor lookup + exact optimal refueling computation.
        t_compute = time.perf_counter()
        index = self._station_index or await aget_station_index()
        max_range = float(settings.VEHICLE_MAX_RANGE_MILES)
        mpg = float(settings.VEHICLE_MPG)
        init_frac = float(settings.VEHICLE_INITIAL_FUEL_FRACTION)
        initial_range = max_range * init_frac

        sampled = resample_route_polyline(
            route_result.coordinates,
            step_miles=2.0,
            total_distance_miles=route_result.total_distance_miles,
        )
        candidates = index.find_corridor_with_adaptive_widening(
            sampled,
            corridor_miles=corridor,
            initial_range_miles=initial_range,
            max_range_miles=max_range,
        )
        fuel_plan = optimize_fuel_stops(
            candidates,
            total_distance_miles=route_result.total_distance_miles,
            max_range_miles=max_range,
            mpg=mpg,
            initial_fuel_fraction=init_frac,
        )
        compute_ms = (time.perf_counter() - t_compute) * 1000.0

        total_external_calls = (
            start_loc.external_calls + finish_loc.external_calls + route_result.external_calls
        )
        payload = _serialize_plan(
            start=start_loc,
            finish=finish_loc,
            route=route_result,
            fuel_plan=fuel_plan,
            external_api_calls=total_external_calls,
            compute_time_ms=compute_ms,
            cached=False,
        )

        if self._use_response_cache:
            await cache.aset(cache_key, payload, timeout=settings.ROUTE_CACHE_TTL_SECONDS)

        return payload
