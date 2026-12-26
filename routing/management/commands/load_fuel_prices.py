"""Management command to clean, geocode, and load US fuel stations into FuelStation."""

from __future__ import annotations

from pathlib import Path

import httpx
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser

from routing.models import USPlace
from routing.services.ingestion import (
    FallbackGeocoder,
    build_us_place_lookup,
    export_geocoded_csv,
    geocode_stations,
    parse_and_clean_fuel_csv,
    persist_fuel_stations,
)

DEFAULT_RAW_CSV = Path(settings.BASE_DIR) / "data" / "fuel-prices-for-be-assessment.csv"
DEFAULT_GEOCODED_CSV = Path(settings.BASE_DIR) / "data" / "fuel-prices-geocoded.csv"


def _make_photon_fallback() -> FallbackGeocoder:
    base_url = settings.PHOTON_BASE_URL
    timeout = settings.HTTP_TIMEOUT_SECONDS

    def _lookup(city: str, state: str) -> tuple[float, float] | None:
        resp = httpx.get(
            f"{base_url}/api",
            params={"q": f"{city}, {state}, USA", "limit": 1},
            timeout=timeout,
        )
        resp.raise_for_status()
        features = resp.json().get("features") or []
        if not features:
            return None
        props = features[0].get("properties") or {}
        if props.get("countrycode", "").upper() != "US":
            return None
        lon, lat = features[0]["geometry"]["coordinates"]
        return float(lat), float(lon)

    return _lookup


class Command(BaseCommand):
    help = "Clean, filter (USA-only), deduplicate, geocode, and load fuel stations into SQLite."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument(
            "--csv",
            type=str,
            default=None,
            help="Path to the input CSV file (default: data/fuel-prices-for-be-assessment.csv).",
        )
        parser.add_argument(
            "--from-geocoded",
            action="store_true",
            help="Load directly from data/fuel-prices-geocoded.csv (fast path).",
        )
        parser.add_argument(
            "--export-geocoded",
            type=str,
            default=None,
            help="Optional path to write the pre-geocoded CSV artifact after ingestion.",
        )
        parser.add_argument(
            "--allow-network-fallback",
            action="store_true",
            help="Allow Photon HTTP fallback for any city not matched in local USPlace.",
        )

    def handle(self, *args, **options) -> None:
        if options["csv"]:
            csv_path = Path(options["csv"])
        elif options["from_geocoded"] or not DEFAULT_RAW_CSV.is_file():
            csv_path = DEFAULT_GEOCODED_CSV
        else:
            csv_path = DEFAULT_RAW_CSV

        if not csv_path.is_file():
            raise CommandError(f"Fuel prices CSV file not found: {csv_path}")

        try:
            cleaned, report = parse_and_clean_fuel_csv(csv_path)
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        needs_local_geocoding = any(s.latitude is None or s.longitude is None for s in cleaned)
        if needs_local_geocoding:
            if not USPlace.objects.exists():
                raise CommandError(
                    "USPlace table is empty. Run 'python manage.py load_us_places' first, "
                    "or load a pre-geocoded CSV with '--from-geocoded'."
                )
            exact_lookup, compact_lookup = build_us_place_lookup()
        else:
            exact_lookup, compact_lookup = {}, {}

        fallback = _make_photon_fallback() if options["allow_network_fallback"] else None
        geocoded = geocode_stations(
            cleaned,
            report,
            exact_lookup=exact_lookup,
            compact_lookup=compact_lookup,
            fallback_geocoder=fallback,
        )

        report.loaded = persist_fuel_stations(geocoded)

        if options["export_geocoded"]:
            export_path = Path(options["export_geocoded"])
            export_geocoded_csv(geocoded, export_path)
            self.stdout.write(f"Exported pre-geocoded CSV to {export_path}")

        self.stdout.write(
            self.style.SUCCESS(
                f"Loaded {report.loaded} US fuel stations from {csv_path.name} "
                f"(rows={report.total_rows}, duplicates_merged={report.duplicates_merged}, "
                f"skipped_non_us={report.skipped_non_us}, "
                f"skipped_invalid={report.skipped_invalid}, "
                f"skipped_ungeocoded={report.skipped_ungeocoded}, "
                f"local={report.geocoded_local}, csv={report.geocoded_csv}, "
                f"fallback={report.geocoded_fallback})."
            )
        )
