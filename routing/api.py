"""Async Django Ninja API definition."""

from django.conf import settings
from django.http import HttpRequest
from ninja import NinjaAPI, Schema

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
