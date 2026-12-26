"""Async local-first USA location resolver with cached Photon fallback."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from django.conf import settings
from django.core.cache import cache

from routing.constants import normalize_place_name, normalize_state
from routing.exceptions import InvalidLocationError, NonUSLocationError, UpstreamServiceError
from routing.models import USPlace
from routing.services.routing_providers import get_shared_http_client

# Offline US border polygons (lat, lon) covering CONUS, Alaska (west & east of 180°), and Hawaii.
# Tightly follows US international borders so nearby foreign cities (Toronto, Montreal, Ottawa,
# Vancouver, Victoria, Windsor, Tijuana, Mexicali, Juarez, Monterrey, Nassau, Havana) are rejected.
_CONUS_POLYGON: tuple[tuple[float, float], ...] = (
    # Northwest Washington (Strait of Juan de Fuca south of Victoria, BC)
    (48.39, -124.85),
    (48.35, -123.35),
    (48.46, -123.22),
    (48.78, -123.25),
    (49.00, -123.15),
    # 49th parallel across WA, ID, MT, ND, MN to Lake of the Woods
    (49.00, -95.15),
    (49.39, -95.15),
    (49.39, -94.75),
    (48.95, -94.60),
    (48.64, -93.30),
    (48.10, -90.80),
    (48.02, -89.49),
    (48.30, -88.35),
    (47.50, -85.80),
    (46.52, -84.35),
    (46.12, -83.85),
    (46.02, -83.40),
    (44.20, -82.40),
    (43.00, -82.40),
    (42.63, -82.48),
    (42.33, -82.92),
    (42.322, -83.045),
    (42.10, -83.12),
    (41.68, -82.65),
    (42.88, -78.92),
    (43.095, -79.065),
    (43.28, -79.06),
    (43.38, -78.50),
    (43.62, -76.80),
    (44.16, -76.38),
    (44.74, -75.50),
    (44.92, -75.18),
    (45.00, -74.75),
    (45.01, -71.50),
    (45.32, -71.08),
    (46.60, -70.00),
    (47.46, -69.23),
    (47.38, -68.10),
    (47.20, -67.78),
    (45.65, -67.40),
    (45.22, -67.18),
    (44.84, -66.90),
    # Atlantic Coast & Florida (excluding Bahamas & Cuba)
    (41.50, -69.50),
    (39.00, -73.80),
    (35.20, -75.30),
    (30.50, -81.00),
    (27.00, -79.80),
    (25.10, -79.90),
    (24.45, -80.80),
    (24.45, -82.05),
    (25.20, -82.20),
    (28.50, -83.50),
    (29.80, -85.50),
    (28.80, -89.00),
    (28.80, -95.00),
    (25.85, -97.10),
    # US-Mexico border (Rio Grande -> NM -> AZ -> CA)
    (25.86, -97.45),
    (25.89, -97.50),
    (26.07, -98.28),
    (26.36, -98.88),
    (26.40, -99.10),
    (26.55, -99.16),
    (27.02, -99.45),
    (27.35, -99.51),
    (27.49, -99.51),
    (28.70, -100.51),
    (29.36, -100.95),
    (29.75, -101.60),
    (28.95, -103.15),
    (29.38, -104.22),
    (29.55, -104.40),
    (31.73, -106.45),
    (31.78, -106.54),
    (31.78, -108.21),
    (31.33, -108.21),
    (31.33, -111.08),
    (32.49, -114.81),
    (32.68, -114.78),
    (32.65, -115.45),
    (32.53, -117.13),
    # Pacific Coast back to Washington
    (33.40, -118.60),
    (34.50, -120.80),
    (37.80, -123.10),
    (40.45, -124.55),
    (42.85, -124.65),
    (46.25, -124.30),
)

_ALASKA_POLYGON: tuple[tuple[float, float], ...] = (
    (71.55, -156.50),
    (70.50, -141.00),
    (60.30, -141.00),
    (59.80, -139.00),
    (59.52, -135.20),
    (58.50, -133.60),
    (56.00, -129.95),
    (55.85, -130.00),
    (54.65, -130.60),
    (54.55, -134.50),
    (58.50, -140.00),
    (56.00, -153.50),
    (51.15, -166.00),
    (51.15, -179.99),
    (53.50, -179.99),
    (60.50, -173.50),
    (64.00, -172.00),
    (66.00, -168.95),
    (68.50, -167.00),
    (70.50, -163.50),
)

_ALASKA_EAST_ALEUTIANS_POLYGON: tuple[tuple[float, float], ...] = (
    (51.50, 172.30),
    (51.50, 180.00),
    (53.50, 180.00),
    (53.50, 172.30),
)

_HAWAII_POLYGON: tuple[tuple[float, float], ...] = (
    (22.35, -160.35),
    (22.35, -159.20),
    (21.75, -157.50),
    (21.05, -155.80),
    (19.65, -154.75),
    (19.25, -154.85),
    (18.85, -155.40),
    (18.85, -156.20),
    (20.50, -157.50),
    (21.20, -158.40),
    (21.70, -160.35),
)

_US_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    _CONUS_POLYGON,
    _ALASKA_POLYGON,
    _ALASKA_EAST_ALEUTIANS_POLYGON,
    _HAWAII_POLYGON,
)

# Precomputed (lat_min, lat_max, lon_min, lon_max) per polygon for fast bbox rejection.
_US_POLYGON_BBOXES: tuple[tuple[float, float, float, float], ...] = tuple(
    (
        min(lat for lat, _ in poly),
        max(lat for lat, _ in poly),
        min(lon for _, lon in poly),
        max(lon for _, lon in poly),
    )
    for poly in _US_POLYGONS
)

_CANADIAN_PROVINCE_CODES: frozenset[str] = frozenset(
    {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT"}
)

_NON_US_COUNTRY_NAMES: frozenset[str] = frozenset(
    {
        "canada",
        "mexico",
        "uk",
        "united kingdom",
        "england",
        "scotland",
        "france",
        "germany",
        "spain",
        "italy",
        "australia",
        "japan",
        "china",
        "india",
        "brazil",
        "ontario",
        "quebec",
        "alberta",
        "british columbia",
        "manitoba",
        "saskatchewan",
        "nova scotia",
    }
)

_US_COUNTRY_SUFFIX_RE = re.compile(
    r",?\s*(?:united states of america|united states|u\.s\.a\.|usa|u\.s\.|us)\s*$",
    re.IGNORECASE,
)
_ZIP_RE = re.compile(r"^(\d{5})(?:-\d{4})?$")
_COORD_PAIR_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_GEOCODE_CACHE_TTL_SECONDS = 86400


@dataclass(frozen=True, slots=True)
class ResolvedLocation:
    query: str
    label: str
    latitude: float
    longitude: float
    source: str
    external_calls: int = 0


def _point_in_polygon(
    latitude: float,
    longitude: float,
    polygon: tuple[tuple[float, float], ...],
) -> bool:
    """Ray-casting point-in-polygon check over (lat, lon) vertices."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((yi > latitude) != (yj > latitude)) and (
            longitude < (xj - xi) * (latitude - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def is_within_us_bounds(latitude: float, longitude: float) -> bool:
    """Return True if coordinates are finite and fall inside the US border polygons."""
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return False
    for (lat_min, lat_max, lon_min, lon_max), polygon in zip(
        _US_POLYGON_BBOXES, _US_POLYGONS, strict=True
    ):
        if (
            lat_min <= latitude <= lat_max
            and lon_min <= longitude <= lon_max
            and _point_in_polygon(latitude, longitude, polygon)
        ):
            return True
    return False


def _validate_us_coordinates(latitude: float, longitude: float, query: str) -> None:
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        raise InvalidLocationError(f"Non-finite coordinates provided for '{query}'.")
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise InvalidLocationError(
            f"Coordinates ({latitude}, {longitude}) are outside valid WGS-84 range."
        )
    if not is_within_us_bounds(latitude, longitude):
        raise NonUSLocationError(
            f"Location '{query}' ({latitude:.4f}, {longitude:.4f}) is outside the United States."
        )


def _geocode_cache_key(normalized_query: str) -> str:
    digest = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()[:24]
    return f"geocode:v1:{digest}"


def _format_photon_label(props: dict[str, Any], fallback: str) -> str:
    parts: list[str] = []
    for key in ("name", "city", "state"):
        val = str(props.get(key) or "").strip()
        if val and val not in parts:
            parts.append(val)
    return ", ".join(parts) if parts else fallback


class LocationResolver:
    """Async US location resolver prioritizing zero-HTTP-call local lookups."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        photon_base_url: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._http_client = http_client
        self._photon_base_url = (photon_base_url or settings.PHOTON_BASE_URL).rstrip("/")
        self._timeout = timeout_seconds or settings.HTTP_TIMEOUT_SECONDS

    async def resolve_pair(
        self,
        start: str | Mapping[str, Any],
        finish: str | Mapping[str, Any],
    ) -> tuple[ResolvedLocation, ResolvedLocation]:
        """Resolve start and finish concurrently using asyncio.gather."""
        start_loc, finish_loc = await asyncio.gather(
            self.resolve(start),
            self.resolve(finish),
        )
        return start_loc, finish_loc

    async def resolve(self, raw_input: str | Mapping[str, Any]) -> ResolvedLocation:
        """Resolve a location string or {lat, lon} mapping to a validated US coordinate."""
        if isinstance(raw_input, Mapping):
            return self._resolve_mapping(raw_input)

        if not isinstance(raw_input, str):
            raise InvalidLocationError("Location must be a string or a {lat, lon} object.")

        query = raw_input.strip()
        if not query:
            raise InvalidLocationError("Location cannot be empty.")

        # 1. Raw coordinate string: "30.2672, -97.7431"
        coord_match = _COORD_PAIR_RE.match(query)
        if coord_match:
            lat = float(coord_match.group(1))
            lon = float(coord_match.group(2))
            _validate_us_coordinates(lat, lon, query)
            return ResolvedLocation(
                query=query,
                label=f"{lat:.4f}, {lon:.4f}",
                latitude=lat,
                longitude=lon,
                source="coordinates",
                external_calls=0,
            )

        # 2. Explicit 5-digit US ZIP code (or ZIP+4)
        zip_match = _ZIP_RE.match(query)
        if zip_match:
            zip5 = zip_match.group(1)
            place = await USPlace.objects.filter(postal_code=zip5).afirst()
            if place is None:
                raise InvalidLocationError(f"Unknown US ZIP code: '{query}'.")
            return ResolvedLocation(
                query=query,
                label=f"{place.name}, {place.state} {place.postal_code}",
                latitude=place.latitude,
                longitude=place.longitude,
                source="us_place_zip",
                external_calls=0,
            )

        # 3. Local "City, ST" / "City, State" / explicit foreign country rejection
        local_result = await self._try_resolve_local_city_state(query)
        if local_result is not None:
            return local_result

        # 4. Cached Photon HTTP fallback (for full street addresses or landmarks)
        return await self._resolve_via_photon(query)

    def _resolve_mapping(self, data: Mapping[str, Any]) -> ResolvedLocation:
        lat_raw = data.get("lat", data.get("latitude"))
        lon_raw = data.get("lon", data.get("longitude"))
        if lat_raw is None or lon_raw is None:
            raise InvalidLocationError("Coordinate object must include 'lat' and 'lon' fields.")
        if isinstance(lat_raw, bool) or isinstance(lon_raw, bool):
            raise InvalidLocationError("Coordinate 'lat' and 'lon' must be numeric.")
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except (TypeError, ValueError) as exc:
            raise InvalidLocationError("Coordinate 'lat' and 'lon' must be numeric.") from exc

        query = f"{lat}, {lon}"
        _validate_us_coordinates(lat, lon, query)
        return ResolvedLocation(
            query=query,
            label=f"{lat:.4f}, {lon:.4f}",
            latitude=lat,
            longitude=lon,
            source="coordinates",
            external_calls=0,
        )

    async def _try_resolve_local_city_state(self, query: str) -> ResolvedLocation | None:
        parts = [p.strip() for p in query.split(",") if p.strip()]
        if len(parts) >= 2:
            last_token = parts[-1].lower()
            if last_token in _NON_US_COUNTRY_NAMES or parts[-1].upper() in _CANADIAN_PROVINCE_CODES:
                raise NonUSLocationError(
                    f"Location '{query}' appears to be outside the United States."
                )

        stripped = _US_COUNTRY_SUFFIX_RE.sub("", query).strip().rstrip(",").strip()
        city_state_parts = [p.strip() for p in stripped.split(",") if p.strip()]
        if len(city_state_parts) != 2:
            return None

        city_raw, state_raw = city_state_parts
        if (
            state_raw.upper() in _CANADIAN_PROVINCE_CODES
            or state_raw.lower() in _NON_US_COUNTRY_NAMES
        ):
            raise NonUSLocationError(
                f"Location '{query}' appears to be outside the United States."
            )

        state_code = normalize_state(state_raw)
        if state_code is None:
            return None

        # Skip local city lookup when the first segment looks like a numbered street address.
        if re.match(r"^\d+\s+", city_raw):
            return None

        norm_city = normalize_place_name(city_raw)
        if not norm_city:
            return None

        place = await self._lookup_us_place(norm_city, state_code)
        if place is None:
            return None

        return ResolvedLocation(
            query=query,
            label=f"{place.name}, {place.state}",
            latitude=place.latitude,
            longitude=place.longitude,
            source="us_place_city",
            external_calls=0,
        )

    async def _lookup_us_place(self, norm_city: str, state_code: str) -> USPlace | None:
        # Prefer city centroids over ZIP centroids for identical city/state names.
        for place_type in (USPlace.PlaceType.CITY, USPlace.PlaceType.ZIP):
            found = await USPlace.objects.filter(
                normalized_name=norm_city,
                state=state_code,
                place_type=place_type,
            ).afirst()
            if found is not None:
                return found

        compact = norm_city.replace(" ", "")
        for place_type in (USPlace.PlaceType.CITY, USPlace.PlaceType.ZIP):
            found = await USPlace.objects.filter(
                compact_name=compact,
                state=state_code,
                place_type=place_type,
            ).afirst()
            if found is not None:
                return found

        return None

    async def _resolve_via_photon(self, query: str) -> ResolvedLocation:
        cache_key = _geocode_cache_key(query.lower())
        cached = await cache.aget(cache_key)
        if cached is not None:
            return ResolvedLocation(
                query=query,
                label=cached["label"],
                latitude=cached["latitude"],
                longitude=cached["longitude"],
                source="photon_cache",
                external_calls=0,
            )

        payload = await self._fetch_photon(query)
        features = payload.get("features")
        if not isinstance(features, list):
            raise UpstreamServiceError("Geocoding service returned malformed response payload.")
        if not features:
            raise InvalidLocationError(f"Could not resolve location: '{query}'.")

        top_feature = features[0]
        if not isinstance(top_feature, dict):
            raise UpstreamServiceError("Geocoding service returned malformed feature entry.")
        top_props = top_feature.get("properties") or {}
        if str(top_props.get("countrycode") or "").strip().upper() != "US":
            raise NonUSLocationError(f"Location '{query}' is outside the United States.")
        us_feature = top_feature

        coords = (us_feature.get("geometry") or {}).get("coordinates")
        if not isinstance(coords, list) or len(coords) < 2:
            raise UpstreamServiceError("Geocoding service returned malformed coordinates.")

        try:
            lon = float(coords[0])
            lat = float(coords[1])
        except (TypeError, ValueError) as exc:
            raise UpstreamServiceError(
                "Geocoding service returned non-numeric coordinates."
            ) from exc

        _validate_us_coordinates(lat, lon, query)
        label = _format_photon_label(us_feature.get("properties") or {}, fallback=query)

        await cache.aset(
            cache_key,
            {"label": label, "latitude": lat, "longitude": lon},
            timeout=_GEOCODE_CACHE_TTL_SECONDS,
        )

        return ResolvedLocation(
            query=query,
            label=label,
            latitude=lat,
            longitude=lon,
            source="photon",
            external_calls=1,
        )

    async def _fetch_photon(self, query: str) -> dict[str, Any]:
        url = f"{self._photon_base_url}/api"
        params = {"q": query, "limit": 5}
        client = self._http_client if self._http_client is not None else get_shared_http_client()
        try:
            response = await client.get(url, params=params, timeout=self._timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise UpstreamServiceError(
                f"Geocoding service timed out while resolving '{query}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamServiceError(
                f"Geocoding service error while resolving '{query}'."
            ) from exc
        except ValueError as exc:
            raise UpstreamServiceError("Geocoding service returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise UpstreamServiceError("Geocoding service returned unexpected payload type.")
        return data
