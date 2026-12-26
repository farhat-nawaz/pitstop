from decimal import Decimal
from pathlib import Path

import pytest
from django.core.management import call_command
from django.db import IntegrityError

from routing.constants import normalize_place_name, normalize_state
from routing.models import FuelStation, USPlace


def test_normalize_state_handles_codes_names_and_non_us() -> None:
    assert normalize_state("tx") == "TX"
    assert normalize_state("  Texas ") == "TX"
    assert normalize_state("New York") == "NY"
    assert normalize_state("Washington, D.C.") == "DC"
    assert normalize_state("ON") is None
    assert normalize_state("Ontario") is None
    assert normalize_state("") is None


def test_normalize_place_name_expands_abbreviations() -> None:
    assert normalize_place_name("St. Louis") == "saint louis"
    assert normalize_place_name("Ft. Worth") == "fort worth"
    assert normalize_place_name("Mt. Jackson") == "mount jackson"
    assert normalize_place_name("O'Fallon") == "ofallon"
    assert normalize_place_name("  New Castle   ") == "new castle"


@pytest.mark.django_db
def test_load_us_places_command_is_idempotent_and_filters_non_us(tmp_path: Path) -> None:
    sample_csv = tmp_path / "places.csv"
    sample_csv.write_text(
        "name,state,postal_code,place_type,latitude,longitude\n"
        "Austin,TX,,city,30.2672,-97.7431\n"
        "DeForest,WI,,city,43.2481,-89.3429\n"
        "Austin,TX,78701,zip,30.2713,-97.7426\n"
        "Toronto,ON,,city,43.6532,-79.3832\n",
        encoding="utf-8",
    )

    call_command("load_us_places", csv=str(sample_csv))
    assert USPlace.objects.count() == 3

    # Re-running replaces cleanly rather than duplicating rows.
    call_command("load_us_places", csv=str(sample_csv))
    assert USPlace.objects.count() == 3

    # Compact name enables spaceless lookup ("De Forest" -> "deforest").
    deforest = USPlace.objects.get(compact_name="deforest", state="WI")
    assert deforest.name == "DeForest"
    assert deforest.latitude == pytest.approx(43.2481)

    zip_entry = USPlace.objects.get(postal_code="78701")
    assert zip_entry.place_type == USPlace.PlaceType.ZIP


@pytest.mark.django_db(transaction=True)
async def test_us_place_async_orm_lookup() -> None:
    await USPlace.objects.acreate(
        name="Mount Jackson",
        state="VA",
        place_type=USPlace.PlaceType.CITY,
        latitude=38.7457,
        longitude=-78.6425,
    )

    found = await USPlace.objects.filter(
        normalized_name=normalize_place_name("Mt. Jackson"),
        state="VA",
    ).afirst()
    assert found is not None
    assert found.name == "Mount Jackson"
    assert found.compact_name == "mountjackson"


@pytest.mark.django_db
def test_fuel_station_preserves_decimal_precision_and_opis_uniqueness() -> None:
    station = FuelStation.objects.create(
        opis_id=7,
        name="WOODSHED OF BIG CABIN",
        address="I-44, EXIT 283 & US-69",
        city="Big Cabin",
        state="OK",
        rack_id=307,
        retail_price=Decimal("3.00733333"),
        latitude=36.5401,
        longitude=-95.2225,
    )
    station.refresh_from_db()
    assert station.retail_price == Decimal("3.00733333")

    with pytest.raises(IntegrityError):
        FuelStation.objects.create(
            opis_id=7,
            name="DUPLICATE",
            address="I-44",
            city="Big Cabin",
            state="OK",
            rack_id=307,
            retail_price=Decimal("3.10000000"),
            latitude=36.5401,
            longitude=-95.2225,
        )
