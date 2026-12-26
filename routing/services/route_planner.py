"""Async route-planning orchestrator for geocoding, OSRM routing, spatial lookup, and refueling."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any

import httpx
from django.conf import settings
from django.core.cache import cache

from routing.services.fuel_optimizer import FuelPlan, optimize_fuel_stops
from routing.services.geocoding import LocationResolver, ResolvedLocation
from routing.services.geojson_builder import build_route_geojson
from routing.services.geometry import compute_bounds, resample_route_polyline
from routing.services.routing_providers import RouteResult, fetch_osrm_route
from routing.services.spatial_index import StationSpatialIndex, aget_station_index


def _plan_cache_key(
    start_lat: float,
    start_lon: float,
    finish_lat: float,
    finish_lon: float,
    corridor_miles: float,
) -> str:
    canonical = json.dumps(
        {
            "start": [round(start_lat, 5), round(start_lon, 5)],
            "finish": [round(finish_lat, 5), round(finish_lon, 5)],
            "corridor_miles": round(corridor_miles, 2),
            "range": settings.VEHICLE_MAX_RANGE_MILES,
            "mpg": settings.VEHICLE_MPG,
            "init": settings.VEHICLE_INITIAL_FUEL_FRACTION,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"route_plan:v2:{digest}"


def _serialize_plan(
    *,
    start: ResolvedLocation,
    finish: ResolvedLocation,
    route: RouteResult,
    fuel_plan: FuelPlan,
    external_api_calls: int,
    t_compute_start: float,
    cached: bool,
) -> dict[str, Any]:
    geojson = build_route_geojson(
        start=start,
        finish=finish,
        route=route,
        fuel_stops=fuel_plan.stops,
    )
    bounds = list(compute_bounds(route.coordinates))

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

    compute_time_ms = (time.perf_counter() - t_compute_start) * 1000.0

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
            "initial_fuel_cost": f"{fuel_plan.initial_fuel_cost:.2f}",
            "en_route_fuel_cost": f"{fuel_plan.en_route_fuel_cost:.2f}",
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
    """Async end-to-end fuel-optimal USA route planner backed by OSRM and a single cache layer."""

    def __init__(
        self,
        *,
        resolver: LocationResolver | None = None,
        http_client: httpx.AsyncClient | None = None,
        station_index: StationSpatialIndex | None = None,
        use_response_cache: bool = True,
        max_osrm_retries: int = 1,
    ) -> None:
        self._http_client = http_client
        self._resolver = resolver or LocationResolver(http_client=http_client)
        self._station_index = station_index
        self._use_response_cache = use_response_cache
        self._max_osrm_retries = max(0, max_osrm_retries)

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

        # 1. Resolve start & finish concurrently (0 HTTP calls for local USPlace / ZIP / coords).
        start_loc, finish_loc = await self._resolver.resolve_pair(start, finish)
        geocode_calls = start_loc.external_calls + finish_loc.external_calls

        cache_key = _plan_cache_key(
            start_loc.latitude,
            start_loc.longitude,
            finish_loc.latitude,
            finish_loc.longitude,
            corridor,
        )

        if self._use_response_cache:
            t_cache = time.perf_counter()
            cached_payload = await cache.aget(cache_key)
            if cached_payload is not None:
                return {
                    **cached_payload,
                    "route": {
                        **cached_payload["route"],
                        "start": {
                            "query": start_loc.query,
                            "label": start_loc.label,
                            "latitude": round(start_loc.latitude, 6),
                            "longitude": round(start_loc.longitude, 6),
                        },
                        "finish": {
                            "query": finish_loc.query,
                            "label": finish_loc.label,
                            "latitude": round(finish_loc.latitude, 6),
                            "longitude": round(finish_loc.longitude, 6),
                        },
                    },
                    "summary": {
                        **cached_payload["summary"],
                        "external_api_calls": geocode_calls,
                        "compute_time_ms": round((time.perf_counter() - t_cache) * 1000.0, 2),
                        "cached": True,
                    },
                }

        # 2. Fetch driving route from OSRM (cap retries at 0 if geocoding already used 2 calls
        #    so worst-case external HTTP calls never exceed 3).
        max_retries = 0 if geocode_calls >= 2 else self._max_osrm_retries
        route_result = await fetch_osrm_route(
            start_loc.latitude,
            start_loc.longitude,
            finish_loc.latitude,
            finish_loc.longitude,
            http_client=self._http_client,
            max_retries=max_retries,
        )

        # 3. Strict corridor spatial lookup + exact optimal refueling + GeoJSON serialization.
        t_compute = time.perf_counter()
        index = self._station_index or await aget_station_index()
        max_range = float(settings.VEHICLE_MAX_RANGE_MILES)
        mpg = float(settings.VEHICLE_MPG)
        init_frac = float(settings.VEHICLE_INITIAL_FUEL_FRACTION)

        sampled = resample_route_polyline(
            route_result.coordinates,
            step_miles=2.0,
            total_distance_miles=route_result.total_distance_miles,
        )
        candidates = index.find_stations_along_route(sampled, corridor_miles=corridor)
        fuel_plan = optimize_fuel_stops(
            candidates,
            total_distance_miles=route_result.total_distance_miles,
            max_range_miles=max_range,
            mpg=mpg,
            initial_fuel_fraction=init_frac,
        )

        total_external_calls = geocode_calls + route_result.external_calls
        payload = _serialize_plan(
            start=start_loc,
            finish=finish_loc,
            route=route_result,
            fuel_plan=fuel_plan,
            external_api_calls=total_external_calls,
            t_compute_start=t_compute,
            cached=False,
        )

        if self._use_response_cache:
            await cache.aset(cache_key, payload, timeout=settings.ROUTE_CACHE_TTL_SECONDS)

        return payload
