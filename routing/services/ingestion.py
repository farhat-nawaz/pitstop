"""Offline ingestion, cleaning, USA filtering, deduplication, and geocoding of fuel CSVs."""

from __future__ import annotations

import csv
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from django.db import transaction

from routing.constants import normalize_place_name, normalize_state
from routing.models import FuelStation, USPlace
from routing.services.spatial_index import reset_station_index

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "OPIS Truckstop ID",
        "Truckstop Name",
        "Address",
        "City",
        "State",
        "Rack ID",
        "Retail Price",
    }
)

GEOCODED_CSV_HEADER: list[str] = [
    "OPIS Truckstop ID",
    "Truckstop Name",
    "Address",
    "City",
    "State",
    "Rack ID",
    "Retail Price",
    "Latitude",
    "Longitude",
    "Geocode Source",
]

MAX_REASONABLE_PRICE = Decimal("50.00")
US_LAT_MIN, US_LAT_MAX = 18.0, 72.0
US_LON_MIN, US_LON_MAX = -180.0, -65.0
BATCH_SIZE = 2000

_MULTI_SPACE_RE = re.compile(r"\s+")

FallbackGeocoder = Callable[[str, str], tuple[float, float] | None]


@dataclass(frozen=True, slots=True)
class CleanedStationRow:
    opis_id: int
    name: str
    address: str
    city: str
    state: str
    rack_id: int
    retail_price: Decimal
    latitude: float | None = None
    longitude: float | None = None
    geocode_source: str | None = None


@dataclass(frozen=True, slots=True)
class GeocodedStationRow:
    opis_id: int
    name: str
    address: str
    city: str
    state: str
    rack_id: int
    retail_price: Decimal
    latitude: float
    longitude: float
    geocode_source: str


@dataclass(slots=True)
class IngestionReport:
    total_rows: int = 0
    loaded: int = 0
    duplicates_merged: int = 0
    skipped_non_us: int = 0
    skipped_invalid: int = 0
    skipped_ungeocoded: int = 0
    geocoded_local: int = 0
    geocoded_fallback: int = 0
    geocoded_csv: int = 0


def _collapse_spaces(value: str | None) -> str:
    if not value:
        return ""
    return _MULTI_SPACE_RE.sub(" ", value.strip())


def is_valid_us_coordinate(latitude: float, longitude: float) -> bool:
    """Return True if coordinates are finite and fall within US geographic bounds."""
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return False
    return US_LAT_MIN <= latitude <= US_LAT_MAX and US_LON_MIN <= longitude <= US_LON_MAX


def _parse_positive_int(raw: str | None) -> int | None:
    text = _collapse_spaces(raw)
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 0 else None


def _parse_retail_price(raw: str | None) -> Decimal | None:
    text = _collapse_spaces(raw)
    if not text:
        return None
    try:
        price = Decimal(text)
    except InvalidOperation:
        return None
    if not price.is_finite() or price <= Decimal("0") or price > MAX_REASONABLE_PRICE:
        return None
    return price


def _parse_optional_coords(
    lat_raw: str | None,
    lon_raw: str | None,
) -> tuple[float | None, float | None, bool]:
    """Parse optional CSV coordinates.

    Returns (lat, lon, is_valid). If both cells are blank, returns (None, None, True).
    """
    lat_text = _collapse_spaces(lat_raw)
    lon_text = _collapse_spaces(lon_raw)
    if not lat_text and not lon_text:
        return None, None, True
    if not lat_text or not lon_text:
        return None, None, False
    try:
        lat = float(lat_text)
        lon = float(lon_text)
    except ValueError:
        return None, None, False
    if not is_valid_us_coordinate(lat, lon):
        return None, None, False
    return lat, lon, True


def _is_better_duplicate(candidate: CleanedStationRow, existing: CleanedStationRow) -> bool:
    """Choose the strictly cheaper price; break ties deterministically by fuller name."""
    if candidate.retail_price != existing.retail_price:
        return candidate.retail_price < existing.retail_price
    if len(candidate.name) != len(existing.name):
        return len(candidate.name) > len(existing.name)
    return candidate.name < existing.name


def parse_and_clean_fuel_csv(csv_path: Path) -> tuple[list[CleanedStationRow], IngestionReport]:
    """Read, validate, USA-filter, and OPIS-deduplicate a fuel-prices CSV."""
    report = IngestionReport()
    deduped: dict[int, CleanedStationRow] = {}

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fieldnames
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ValueError(f"CSV is missing required columns: {missing_str}")

        has_coord_columns = "Latitude" in fieldnames and "Longitude" in fieldnames

        for row in reader:
            report.total_rows += 1

            state = normalize_state(_collapse_spaces(row.get("State")))
            if state is None:
                report.skipped_non_us += 1
                continue

            opis_id = _parse_positive_int(row.get("OPIS Truckstop ID"))
            rack_id = _parse_positive_int(row.get("Rack ID"))
            retail_price = _parse_retail_price(row.get("Retail Price"))
            name = _collapse_spaces(row.get("Truckstop Name"))
            address = _collapse_spaces(row.get("Address"))
            city = _collapse_spaces(row.get("City"))

            if opis_id is None or rack_id is None or retail_price is None or not name or not city:
                report.skipped_invalid += 1
                continue

            lat: float | None = None
            lon: float | None = None
            source: str | None = None
            if has_coord_columns:
                lat, lon, coords_valid = _parse_optional_coords(
                    row.get("Latitude"), row.get("Longitude")
                )
                if not coords_valid:
                    report.skipped_invalid += 1
                    continue
                if lat is not None and lon is not None:
                    raw_source = _collapse_spaces(row.get("Geocode Source"))
                    valid_sources = set(FuelStation.GeocodeSource.values)
                    source = (
                        raw_source
                        if raw_source in valid_sources
                        else FuelStation.GeocodeSource.CSV
                    )

            cleaned = CleanedStationRow(
                opis_id=opis_id,
                name=name,
                address=address,
                city=city,
                state=state,
                rack_id=rack_id,
                retail_price=retail_price,
                latitude=lat,
                longitude=lon,
                geocode_source=source,
            )

            existing = deduped.get(opis_id)
            if existing is None:
                deduped[opis_id] = cleaned
            else:
                report.duplicates_merged += 1
                if _is_better_duplicate(cleaned, existing):
                    deduped[opis_id] = cleaned

    stations = [deduped[key] for key in sorted(deduped)]
    return stations, report


def build_us_place_lookup() -> tuple[
    dict[tuple[str, str], tuple[float, float]],
    dict[tuple[str, str], tuple[float, float]],
]:
    """Load USPlace records into exact and spaceless in-memory lookup dicts.

    City centroids take precedence over ZIP centroids when both exist.
    """
    exact: dict[tuple[str, str], tuple[float, float]] = {}
    compact: dict[tuple[str, str], tuple[float, float]] = {}

    rows = USPlace.objects.values_list(
        "normalized_name",
        "compact_name",
        "state",
        "place_type",
        "latitude",
        "longitude",
    )
    # Process city rows first so they win over zip rows on identical keys.
    zip_rows: list[tuple[str, str, str, float, float]] = []
    for norm, comp, state, place_type, lat, lon in rows:
        if place_type == USPlace.PlaceType.CITY:
            exact.setdefault((norm, state), (lat, lon))
            compact.setdefault((comp, state), (lat, lon))
        else:
            zip_rows.append((norm, comp, state, lat, lon))

    for norm, comp, state, lat, lon in zip_rows:
        exact.setdefault((norm, state), (lat, lon))
        compact.setdefault((comp, state), (lat, lon))

    return exact, compact


def geocode_stations(
    stations: list[CleanedStationRow],
    report: IngestionReport,
    *,
    exact_lookup: dict[tuple[str, str], tuple[float, float]],
    compact_lookup: dict[tuple[str, str], tuple[float, float]],
    fallback_geocoder: FallbackGeocoder | None = None,
) -> list[GeocodedStationRow]:
    """Attach coordinates to cleaned stations via CSV coords, USPlace lookup, or fallback."""
    geocoded: list[GeocodedStationRow] = []
    fallback_cache: dict[tuple[str, str], tuple[float, float] | None] = {}

    for station in stations:
        if station.latitude is not None and station.longitude is not None:
            geocoded.append(
                GeocodedStationRow(
                    opis_id=station.opis_id,
                    name=station.name,
                    address=station.address,
                    city=station.city,
                    state=station.state,
                    rack_id=station.rack_id,
                    retail_price=station.retail_price,
                    latitude=station.latitude,
                    longitude=station.longitude,
                    geocode_source=station.geocode_source or FuelStation.GeocodeSource.CSV,
                )
            )
            report.geocoded_csv += 1
            continue

        norm_city = normalize_place_name(station.city)
        coords = exact_lookup.get((norm_city, station.state))
        if coords is None:
            coords = compact_lookup.get((norm_city.replace(" ", ""), station.state))

        if coords is not None:
            geocoded.append(
                GeocodedStationRow(
                    opis_id=station.opis_id,
                    name=station.name,
                    address=station.address,
                    city=station.city,
                    state=station.state,
                    rack_id=station.rack_id,
                    retail_price=station.retail_price,
                    latitude=coords[0],
                    longitude=coords[1],
                    geocode_source=FuelStation.GeocodeSource.US_PLACE,
                )
            )
            report.geocoded_local += 1
            continue

        if fallback_geocoder is not None:
            cache_key = (norm_city, station.state)
            if cache_key not in fallback_cache:
                try:
                    fallback_coords = fallback_geocoder(station.city, station.state)
                except Exception:
                    logger.warning(
                        "Fallback geocoder raised for %s, %s",
                        station.city,
                        station.state,
                        exc_info=True,
                    )
                    fallback_coords = None
                if fallback_coords is not None and not is_valid_us_coordinate(*fallback_coords):
                    logger.warning(
                        "Rejecting out-of-US fallback coordinates %s for %s, %s",
                        fallback_coords,
                        station.city,
                        station.state,
                    )
                    fallback_coords = None
                fallback_cache[cache_key] = fallback_coords

            fb = fallback_cache[cache_key]
            if fb is not None:
                geocoded.append(
                    GeocodedStationRow(
                        opis_id=station.opis_id,
                        name=station.name,
                        address=station.address,
                        city=station.city,
                        state=station.state,
                        rack_id=station.rack_id,
                        retail_price=station.retail_price,
                        latitude=fb[0],
                        longitude=fb[1],
                        geocode_source=FuelStation.GeocodeSource.PHOTON,
                    )
                )
                report.geocoded_fallback += 1
                continue

        report.skipped_ungeocoded += 1
        logger.warning(
            "Unable to geocode station OPIS=%s (%s, %s)",
            station.opis_id,
            station.city,
            station.state,
        )

    return geocoded


def persist_fuel_stations(stations: list[GeocodedStationRow]) -> int:
    """Atomically replace all FuelStation records with the geocoded dataset."""
    objects = [
        FuelStation(
            opis_id=s.opis_id,
            name=s.name,
            address=s.address,
            city=s.city,
            state=s.state,
            rack_id=s.rack_id,
            retail_price=s.retail_price,
            latitude=s.latitude,
            longitude=s.longitude,
            geocode_source=s.geocode_source,
        )
        for s in stations
    ]
    with transaction.atomic():
        FuelStation.objects.all().delete()
        FuelStation.objects.bulk_create(objects, batch_size=BATCH_SIZE)
    reset_station_index()
    return len(objects)


def export_geocoded_csv(stations: list[GeocodedStationRow], output_path: Path) -> None:
    """Write pre-geocoded stations to a reusable CSV for instant reloads."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(GEOCODED_CSV_HEADER)
        for s in stations:
            writer.writerow(
                [
                    s.opis_id,
                    s.name,
                    s.address,
                    s.city,
                    s.state,
                    s.rack_id,
                    f"{s.retail_price:.8f}",
                    f"{s.latitude:.6f}",
                    f"{s.longitude:.6f}",
                    s.geocode_source,
                ]
            )
