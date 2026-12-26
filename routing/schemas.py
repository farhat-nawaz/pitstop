"""Pydantic v2 / Django Ninja request, response, and error schemas."""

from __future__ import annotations

from typing import Any

from ninja import Schema
from pydantic import Field


class CoordinateInput(Schema):
    lat: float = Field(..., ge=-90.0, le=90.0, description="WGS-84 latitude in degrees.")
    lon: float = Field(..., ge=-180.0, le=180.0, description="WGS-84 longitude in degrees.")


class RoutePlanRequest(Schema):
    start: str | CoordinateInput = Field(
        ...,
        description="US start location ('City, ST', 5-digit ZIP, street address, or {lat, lon}).",
        examples=["Austin, TX"],
    )
    finish: str | CoordinateInput = Field(
        ...,
        description="US finish location ('City, ST', 5-digit ZIP, street address, or {lat, lon}).",
        examples=["New York, NY"],
    )
    corridor_miles: float = Field(
        default=10.0,
        gt=0.0,
        le=100.0,
        description="Strict off-route station search corridor radius in miles (default 10.0).",
    )


class LocationSchema(Schema):
    query: str
    label: str
    latitude: float
    longitude: float


class GeoJSONFeatureSchema(Schema):
    type: str = "Feature"
    properties: dict[str, Any]
    geometry: dict[str, Any]


class GeoJSONFeatureCollectionSchema(Schema):
    type: str = "FeatureCollection"
    features: list[GeoJSONFeatureSchema]


class RouteMapSchema(Schema):
    start: LocationSchema
    finish: LocationSchema
    total_distance_miles: float
    estimated_duration_minutes: float
    bounds: list[float]
    geojson: GeoJSONFeatureCollectionSchema


class FuelStopSchema(Schema):
    sequence: int
    opis_id: int
    name: str
    address: str
    city: str
    state: str
    latitude: float
    longitude: float
    mile_marker: float
    distance_from_route_miles: float
    price_per_gallon: str
    gallons_purchased: float
    cost: str
    fuel_on_arrival_miles: float
    fuel_after_refuel_miles: float


class RouteSummarySchema(Schema):
    vehicle_max_range_miles: float
    vehicle_mpg: float
    initial_fuel_percent: float
    initial_fuel_gallons: float
    total_stops: int
    total_gallons_consumed: float
    total_gallons_purchased: float
    initial_fuel_cost: str
    en_route_fuel_cost: str
    total_fuel_cost: str
    average_price_per_gallon: str | None
    external_api_calls: int
    compute_time_ms: float
    cached: bool


class RoutePlanResponse(Schema):
    route: RouteMapSchema
    fuel_stops: list[FuelStopSchema]
    summary: RouteSummarySchema


class ErrorResponse(Schema):
    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
