"""Management command to load bundled US cities and ZIP codes into USPlace."""

import csv
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError, CommandParser
from django.db import transaction

from routing.constants import US_STATE_CODES, normalize_place_name
from routing.models import USPlace

DEFAULT_CSV_PATH = Path(settings.BASE_DIR) / "data" / "us-places.csv"
BATCH_SIZE = 2000


class Command(BaseCommand):
    help = "Load bundled US cities and ZIP codes from CSV into the USPlace lookup table."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument(
            "--csv",
            type=str,
            default=str(DEFAULT_CSV_PATH),
            help="Path to the US places CSV file (default: data/us-places.csv).",
        )

    def handle(self, *args, **options) -> None:
        csv_path = Path(options["csv"])
        if not csv_path.is_file():
            raise CommandError(f"US places CSV file not found: {csv_path}")

        records: list[USPlace] = []
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                state = row["state"].strip().upper()
                if state not in US_STATE_CODES:
                    continue
                name = row["name"].strip()
                norm = normalize_place_name(name)
                if not norm:
                    continue
                records.append(
                    USPlace(
                        name=name,
                        normalized_name=norm,
                        compact_name=norm.replace(" ", ""),
                        state=state,
                        postal_code=row.get("postal_code", "").strip(),
                        place_type=row.get("place_type", USPlace.PlaceType.CITY).strip(),
                        latitude=float(row["latitude"]),
                        longitude=float(row["longitude"]),
                    )
                )

        with transaction.atomic():
            USPlace.objects.all().delete()
            USPlace.objects.bulk_create(records, batch_size=BATCH_SIZE)

        city_count = sum(1 for r in records if r.place_type == USPlace.PlaceType.CITY)
        zip_count = len(records) - city_count
        self.stdout.write(
            self.style.SUCCESS(
                f"Loaded {len(records)} US places ({city_count} cities, {zip_count} ZIP codes) "
                f"from {csv_path.name}."
            )
        )
