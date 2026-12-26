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

# Tight bounding boxes for Contiguous US (CONUS), Alaska, and Hawaii.
_US_REGION_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (24.3963, 49.3844, -124.8489, -66.8854),  # Contiguous 48 states + DC
    (51.2000, 71.5388, -179.1506, -129.9795),  # Alaska
    (18.9100, 22.2356, -160.2471, -154.8068),  # Hawaii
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


def is_within_us_bounds(latitude: float, longitude: float) -> bool:
    """Return True if coordinates are finite and fall inside CONUS, Alaska, or Hawaii."""
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return False
    return any(
        lat_min <= latitude <= lat_max and lon_min <= longitude <= lon_max
        for lat_min, lat_max, lon_min, lon_max in _US_REGION_BOXES
    )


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

        us_feature: dict[str, Any] | None = None
        for feature in features:
            props = feature.get("properties") or {}
            country = str(props.get("countrycode") or "").strip().upper()
            if country == "US":
                us_feature = feature
                break

        if us_feature is None:
            raise NonUSLocationError(f"Location '{query}' is outside the United States.")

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
        try:
            if self._http_client is not None:
                response = await self._http_client.get(url, params=params, timeout=self._timeout)
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.get(url, params=params)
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
