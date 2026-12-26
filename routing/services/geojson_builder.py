"""RFC 7946 GeoJSON FeatureCollection and stateless geojson.io map preview URL builders."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from routing.services.fuel_optimizer import FuelStopPlan
from routing.services.geocoding import ResolvedLocation
from routing.services.geometry import simplify_polyline
from routing.services.routing_providers import RouteResult

GEOJSON_IO_PREFIX = "https://geojson.io/#data=data:application/json,"


def _stop_feature(stop: FuelStopPlan) -> dict[str, Any]:
    return {
        "type": "Feature",
        "properties": {
            "kind": "fuel_stop",
            "sequence": stop.sequence,
            "opis_id": stop.station.opis_id,
            "name": stop.station.name,
            "address": stop.station.address,
            "city": stop.station.city,
            "state": stop.station.state,
            "mile_marker": stop.mile_marker,
            "distance_from_route_miles": stop.distance_from_route_miles,
            "price_per_gallon": f"{stop.price_per_gallon:.3f}",
            "gallons_purchased": round(stop.gallons_purchased, 2),
            "cost": f"{stop.cost:.2f}",
            "marker-color": "#f59e0b",
            "marker-symbol": "fuel",
        },
        "geometry": {
            "type": "Point",
            "coordinates": [round(stop.station.longitude, 6), round(stop.station.latitude, 6)],
        },
    }


def build_route_geojson(
    *,
    start: ResolvedLocation,
    finish: ResolvedLocation,
    route: RouteResult,
    fuel_stops: Sequence[FuelStopPlan],
) -> dict[str, Any]:
    """Construct an RFC 7946 GeoJSON FeatureCollection for the route and optimal fuel stops."""
    features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "properties": {
                "kind": "route",
                "distance_miles": round(route.total_distance_miles, 2),
                "duration_minutes": round(route.estimated_duration_minutes, 1),
                "stroke": "#2563eb",
                "stroke-width": 4,
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [[round(lon, 6), round(lat, 6)] for lon, lat in route.coordinates],
            },
        },
        {
            "type": "Feature",
            "properties": {
                "kind": "start",
                "label": start.label,
                "marker-color": "#16a34a",
                "marker-symbol": "s",
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(start.longitude, 6), round(start.latitude, 6)],
            },
        },
        {
            "type": "Feature",
            "properties": {
                "kind": "finish",
                "label": finish.label,
                "marker-color": "#dc2626",
                "marker-symbol": "f",
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(finish.longitude, 6), round(finish.latitude, 6)],
            },
        },
    ]

    for stop in fuel_stops:
        features.append(_stop_feature(stop))

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def build_map_preview_url(
    *,
    start: ResolvedLocation,
    finish: ResolvedLocation,
    route: RouteResult,
    fuel_stops: Sequence[FuelStopPlan],
    max_route_points: int = 80,
) -> str:
    """Build a compact, stateless geojson.io URL requiring 0 backend calls and 0 HTML."""
    simplified = simplify_polyline(route.coordinates, max_points=max_route_points)
    compact_features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "properties": {"kind": "route", "stroke": "#2563eb", "stroke-width": 4},
            "geometry": {
                "type": "LineString",
                "coordinates": [[round(lon, 4), round(lat, 4)] for lon, lat in simplified],
            },
        },
        {
            "type": "Feature",
            "properties": {"kind": "start", "label": start.label, "marker-color": "#16a34a"},
            "geometry": {
                "type": "Point",
                "coordinates": [round(start.longitude, 4), round(start.latitude, 4)],
            },
        },
        {
            "type": "Feature",
            "properties": {"kind": "finish", "label": finish.label, "marker-color": "#dc2626"},
            "geometry": {
                "type": "Point",
                "coordinates": [round(finish.longitude, 4), round(finish.latitude, 4)],
            },
        },
    ]
    for stop in fuel_stops:
        compact_features.append(
            {
                "type": "Feature",
                "properties": {
                    "stop": stop.sequence,
                    "name": stop.station.name,
                    "price": f"${stop.price_per_gallon:.3f}/gal",
                    "cost": f"${stop.cost:.2f}",
                    "marker-color": "#f59e0b",
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        round(stop.station.longitude, 4),
                        round(stop.station.latitude, 4),
                    ],
                },
            }
        )

    compact_json = json.dumps(
        {"type": "FeatureCollection", "features": compact_features},
        separators=(",", ":"),
    )
    return GEOJSON_IO_PREFIX + quote(compact_json, safe="")
