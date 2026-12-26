"""Domain exception hierarchy mapped to clean HTTP status codes at the API boundary."""


class RoutingError(Exception):
    """Base exception for all route-planning domain errors."""

    status_code: int = 400
    error_code: str = "routing_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidLocationError(RoutingError):
    """Raised when a start or finish input is empty, malformed, or cannot be resolved."""

    status_code = 400
    error_code = "invalid_location"


class NonUSLocationError(InvalidLocationError):
    """Raised when a resolved or provided location lies outside the United States."""

    status_code = 400
    error_code = "non_us_location"


class UnroutableError(RoutingError):
    """Raised when two valid US locations have no drivable route (e.g., island to mainland)."""

    status_code = 422
    error_code = "unroutable"


class InsufficientFuelCoverageError(RoutingError):
    """Raised when no valid fuel stop sequence satisfies vehicle range or initial fuel bounds."""

    status_code = 422
    error_code = "insufficient_fuel_coverage"


class UpstreamServiceError(RoutingError):
    """Raised when an external routing or geocoding provider times out or fails."""

    status_code = 502
    error_code = "upstream_service_error"
