"""Async Django Ninja API endpoints and domain exception handlers."""

from __future__ import annotations

from typing import Any

from django.conf import settings
from django.http import HttpRequest, HttpResponse
from ninja import NinjaAPI, Query, Schema

from routing.exceptions import RoutingError
from routing.schemas import (
    CoordinateInput,
    ErrorResponse,
    RoutePlanRequest,
    RoutePlanResponse,
)
from routing.services.route_planner import RoutePlanner

api = NinjaAPI(
    title="USA Fuel-Optimal Route Planner API",
    version="1.0.0",
    description=(
        "Async pure-JSON API for computing USA driving routes with cost-optimal fuel stops "
        "(500-mile max range, 10 MPG, 5% initial fuel invariant)."
    ),
)


class HealthResponse(Schema):
    status: str
    routing_provider: str
    vehicle_max_range_miles: float
    vehicle_mpg: float
    initial_fuel_percent: float


class RouteQueryParams(Schema):
    start: str
    finish: str
    corridor_miles: float = 10.0


def get_route_planner() -> RoutePlanner:
    """Factory hook for RoutePlanner (cleanly overrideable in tests)."""
    return RoutePlanner()


@api.exception_handler(RoutingError)
def handle_routing_error(request: HttpRequest, exc: RoutingError) -> HttpResponse:
    """Map domain RoutingError subclasses cleanly to 400 / 422 / 502 JSON responses."""
    return api.create_response(
        request,
        ErrorResponse(
            error=exc.error_code,
            message=exc.message,
            details=exc.details,
        ).model_dump(),
        status=exc.status_code,
    )


@api.get("/health", response=HealthResponse, tags=["System"])
async def health_check(request: HttpRequest) -> HealthResponse:
    """Async liveness check exposing active vehicle invariants and routing provider."""
    return HealthResponse(
        status="ok",
        routing_provider=settings.ROUTING_PROVIDER,
        vehicle_max_range_miles=settings.VEHICLE_MAX_RANGE_MILES,
        vehicle_mpg=settings.VEHICLE_MPG,
        initial_fuel_percent=settings.VEHICLE_INITIAL_FUEL_FRACTION * 100.0,
    )


def _unwrap_location(value: str | CoordinateInput) -> str | dict[str, float]:
    if isinstance(value, CoordinateInput):
        return {"lat": value.lat, "lon": value.lon}
    return value


@api.post(
    "/v1/route/",
    response={
        200: RoutePlanResponse,
        400: ErrorResponse,
        422: ErrorResponse,
        502: ErrorResponse,
    },
    tags=["Routing"],
)
async def plan_route_post(
    request: HttpRequest,
    payload: RoutePlanRequest,
) -> dict[str, Any]:
    """Compute a USA driving route with cost-optimal fuel stops and GeoJSON map payload."""
    planner = get_route_planner()
    return await planner.plan_route(
        start=_unwrap_location(payload.start),
        finish=_unwrap_location(payload.finish),
        corridor_miles=payload.corridor_miles,
    )


@api.get(
    "/v1/route/",
    response={
        200: RoutePlanResponse,
        400: ErrorResponse,
        422: ErrorResponse,
        502: ErrorResponse,
    },
    tags=["Routing"],
)
async def plan_route_get(
    request: HttpRequest,
    params: Query[RouteQueryParams],
) -> dict[str, Any]:
    """Query-parameter variant of route planning for convenient GET/curl usage."""
    if not (0.0 < params.corridor_miles <= 100.0):
        raise RoutingError(
            "corridor_miles must be greater than 0 and at most 100.",
            details={"corridor_miles": params.corridor_miles},
        )
    planner = get_route_planner()
    return await planner.plan_route(
        start=params.start,
        finish=params.finish,
        corridor_miles=params.corridor_miles,
    )
