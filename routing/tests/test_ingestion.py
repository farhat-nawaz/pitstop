from decimal import Decimal
from pathlib import Path

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from routing.management.commands import load_fuel_prices as load_fuel_prices_cmd
from routing.models import FuelStation, USPlace
from routing.services.ingestion import (
    GeocodedStationRow,
    build_us_place_lookup,
    export_geocoded_csv,
    geocode_stations,
    is_valid_us_coordinate,
    parse_and_clean_fuel_csv,
    persist_fuel_stations,
)
from routing.services.spatial_index import get_station_index, reset_station_index

HEADER = "OPIS Truckstop ID,Truckstop Name,Address,City,State,Rack ID,Retail Price\n"
GEOCODED_HEADER = (
    "OPIS Truckstop ID,Truckstop Name,Address,City,State,Rack ID,"
    "Retail Price,Latitude,Longitude,Geocode Source\n"
)


def _write_csv(tmp_path: Path, name: str, content: str, *, encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    path.write_text(content, encoding=encoding)
    return path


def test_parse_missing_required_columns_raises_value_error(tmp_path: Path) -> None:
    bad_csv = _write_csv(tmp_path, "bad.csv", "OPIS Truckstop ID,City,State\n1,Austin,TX\n")
    with pytest.raises(ValueError, match="missing required columns"):
        parse_and_clean_fuel_csv(bad_csv)


def test_parse_empty_csv_with_valid_header_returns_zero_rows(tmp_path: Path) -> None:
    empty_csv = _write_csv(tmp_path, "empty.csv", HEADER)
    stations, report = parse_and_clean_fuel_csv(empty_csv)
    assert stations == []
    assert report.total_rows == 0
    assert report.skipped_invalid == 0
    assert report.skipped_non_us == 0


def test_parse_cleans_whitespace_bom_crlf_and_full_state_names(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path,
        "dirty.csv",
        HEADER
        + '44,  CIRCLE K #2612042  ,"I-35,  EXIT 271",Jarrell        ,Texas,595,3.00733333\r\n',
        encoding="utf-8-sig",
    )
    stations, report = parse_and_clean_fuel_csv(csv_path)
    assert len(stations) == 1
    row = stations[0]
    assert row.opis_id == 44
    assert row.name == "CIRCLE K #2612042"
    assert row.address == "I-35, EXIT 271"
    assert row.city == "Jarrell"
    assert row.state == "TX"
    assert row.retail_price == Decimal("3.00733333")
    assert report.total_rows == 1


def test_parse_filters_out_canadian_provinces_and_unknown_states(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path,
        "mixed_countries.csv",
        HEADER
        + '1,US STOP,I-35,Austin,TX,100,3.199\n'
        + '2,CAN ON,HWY 401,Toronto,ON,200,3.499\n'
        + '3,CAN AB,HWY 2,Calgary,AB,201,3.299\n'
        + '4,CAN BC,HWY 1,Vancouver,BC,202,3.999\n'
        + '5,CAN YT,HWY 1,Whitehorse,YT,203,4.199\n'
        + '6,UNKNOWN,HWY 1,Nowhere,ZZ,204,3.199\n'
        + '7,BLANK STATE,HWY 1,Nowhere,,205,3.199\n',
    )
    stations, report = parse_and_clean_fuel_csv(csv_path)
    assert [s.opis_id for s in stations] == [1]
    assert report.total_rows == 7
    assert report.skipped_non_us == 6
    assert report.skipped_invalid == 0


@pytest.mark.parametrize(
    "bad_row",
    [
        "abc,BAD OPIS,I-10,Austin,TX,100,3.199\n",
        "-5,NEG OPIS,I-10,Austin,TX,100,3.199\n",
        "10,BAD RACK,I-10,Austin,TX,xyz,3.199\n",
        "11,NEG RACK,I-10,Austin,TX,-1,3.199\n",
        "12,,I-10,Austin,TX,100,3.199\n",
        "13,NO CITY,I-10,   ,TX,100,3.199\n",
        "14,ZERO PRICE,I-10,Austin,TX,100,0\n",
        "15,NEG PRICE,I-10,Austin,TX,100,-2.50\n",
        "16,NAN PRICE,I-10,Austin,TX,100,NaN\n",
        "17,INF PRICE,I-10,Austin,TX,100,Infinity\n",
        "18,TEXT PRICE,I-10,Austin,TX,100,free\n",
        "19,ABSURD PRICE,I-10,Austin,TX,100,99.99\n",
        "20,EMPTY PRICE,I-10,Austin,TX,100,\n",
    ],
)
def test_parse_rejects_invalid_rows(tmp_path: Path, bad_row: str) -> None:
    csv_path = _write_csv(tmp_path, "invalid.csv", HEADER + bad_row)
    stations, report = parse_and_clean_fuel_csv(csv_path)
    assert stations == []
    assert report.skipped_invalid == 1


@pytest.mark.parametrize(
    "lat_lon",
    [
        "30.2672,",  # missing lon
        ",-97.7431",  # missing lat
        "abc,-97.7431",  # non-numeric
        "NaN,-97.7431",  # NaN
        "inf,-97.7431",  # Inf
        "95.0,-97.7431",  # impossible lat
        "0.0,0.0",  # Null Island (outside US)
        "51.5074,-0.1278",  # London (outside US)
    ],
)
def test_parse_rejects_invalid_or_non_us_pregeocoded_coords(tmp_path: Path, lat_lon: str) -> None:
    csv_path = _write_csv(
        tmp_path,
        "bad_coords.csv",
        GEOCODED_HEADER + f"1,STOP,I-35,Austin,TX,100,3.199,{lat_lon},csv\n",
    )
    stations, report = parse_and_clean_fuel_csv(csv_path)
    assert stations == []
    assert report.skipped_invalid == 1


def test_deduplication_keeps_lowest_price_regardless_of_row_order(tmp_path: Path) -> None:
    # Cheaper row second
    csv_a = _write_csv(
        tmp_path,
        "dup_a.csv",
        HEADER
        + '20,PILOT #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.899\n'
        + '20,PILOT TRAVEL CENTER #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.499\n',
    )
    # Cheaper row first
    csv_b = _write_csv(
        tmp_path,
        "dup_b.csv",
        HEADER
        + '20,PILOT TRAVEL CENTER #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.499\n'
        + '20,PILOT #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.899\n',
    )
    for path in (csv_a, csv_b):
        stations, report = parse_and_clean_fuel_csv(path)
        assert len(stations) == 1
        assert stations[0].retail_price == Decimal("3.499")
        assert report.duplicates_merged == 1


def test_deduplication_equal_price_tie_breaks_deterministically(tmp_path: Path) -> None:
    # Reproduces real OPIS 20 tie with variant names in both orders.
    rows = [
        '20,PILOT #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.899\n',
        '20,PILOT TRAVEL CENTER #1243,"I-8, EXIT 119",Gila Bend,AZ,930,3.899\n',
    ]
    for ordered in (rows, list(reversed(rows))):
        csv_path = _write_csv(tmp_path, "tie.csv", HEADER + "".join(ordered))
        stations, report = parse_and_clean_fuel_csv(csv_path)
        assert len(stations) == 1
        assert stations[0].name == "PILOT TRAVEL CENTER #1243"
        assert report.duplicates_merged == 1


def test_is_valid_us_coordinate_boundaries() -> None:
    assert is_valid_us_coordinate(30.2672, -97.7431) is True  # Austin, TX
    assert is_valid_us_coordinate(64.8378, -147.7164) is True  # Fairbanks, AK
    assert is_valid_us_coordinate(21.3069, -157.8583) is True  # Honolulu, HI
    assert is_valid_us_coordinate(0.0, 0.0) is False
    assert is_valid_us_coordinate(float("nan"), -97.0) is False
    assert is_valid_us_coordinate(30.0, float("inf")) is False


@pytest.mark.django_db
def test_geocoding_prefers_city_over_zip_and_matches_compact_and_abbreviations(
    tmp_path: Path,
) -> None:
    USPlace.objects.create(
        name="Austin",
        state="TX",
        postal_code="78701",
        place_type=USPlace.PlaceType.ZIP,
        latitude=30.0000,
        longitude=-97.0000,
    )
    USPlace.objects.create(
        name="Austin",
        state="TX",
        place_type=USPlace.PlaceType.CITY,
        latitude=30.2672,
        longitude=-97.7431,
    )
    USPlace.objects.create(
        name="Mount Jackson",
        state="VA",
        place_type=USPlace.PlaceType.CITY,
        latitude=38.7457,
        longitude=-78.6425,
    )
    USPlace.objects.create(
        name="DeForest",
        state="WI",
        place_type=USPlace.PlaceType.CITY,
        latitude=43.2481,
        longitude=-89.3429,
    )

    csv_path = _write_csv(
        tmp_path,
        "geo.csv",
        HEADER
        + "1,STOP A,I-35,Austin,TX,100,3.10\n"
        + "2,STOP B,I-81,Mt. Jackson,VA,101,2.90\n"
        + "3,STOP C,I-90,De Forest,WI,102,3.20\n",
    )
    cleaned, report = parse_and_clean_fuel_csv(csv_path)
    exact, compact = build_us_place_lookup()
    geocoded = geocode_stations(cleaned, report, exact_lookup=exact, compact_lookup=compact)

    assert len(geocoded) == 3
    by_id = {g.opis_id: g for g in geocoded}
    # City centroid won over ZIP centroid for Austin
    assert by_id[1].latitude == pytest.approx(30.2672)
    assert by_id[1].longitude == pytest.approx(-97.7431)
    assert by_id[2].latitude == pytest.approx(38.7457)
    assert by_id[3].latitude == pytest.approx(43.2481)
    assert report.geocoded_local == 3
    assert report.skipped_ungeocoded == 0


def test_geocoding_fallback_caches_handles_errors_and_rejects_non_us(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path,
        "fallback.csv",
        HEADER
        + "1,STOP 1,HWY 1,Tiny Hamlet,WY,100,3.10\n"
        + "2,STOP 2,HWY 1,Tiny Hamlet,WY,100,3.20\n"
        + "3,STOP 3,HWY 2,Ghost Town,NV,101,3.30\n"
        + "4,STOP 4,HWY 3,Crash Town,MT,102,3.40\n"
        + "5,STOP 5,HWY 4,Bad Coords,ND,103,3.50\n",
    )
    cleaned, report = parse_and_clean_fuel_csv(csv_path)

    calls: list[tuple[str, str]] = []

    def fake_fallback(city: str, state: str) -> tuple[float, float] | None:
        calls.append((city, state))
        if city == "Tiny Hamlet":
            return (42.8500, -106.3252)
        if city == "Crash Town":
            raise RuntimeError("Upstream 503")
        if city == "Bad Coords":
            return (48.8566, 2.3522)  # Paris — must be rejected
        return None

    geocoded = geocode_stations(
        cleaned,
        report,
        exact_lookup={},
        compact_lookup={},
        fallback_geocoder=fake_fallback,
    )

    # Tiny Hamlet resolved once and cached for both OPIS 1 and OPIS 2
    assert [g.opis_id for g in geocoded] == [1, 2]
    assert all(g.geocode_source == FuelStation.GeocodeSource.PHOTON for g in geocoded)
    assert calls.count(("Tiny Hamlet", "WY")) == 1
    assert report.geocoded_fallback == 2
    assert report.skipped_ungeocoded == 3


@pytest.mark.django_db
def test_load_fuel_prices_command_error_paths(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(CommandError, match="not found"):
        call_command("load_fuel_prices", csv=str(tmp_path / "missing.csv"))

    # Missing required columns
    bad_csv = _write_csv(tmp_path, "bad_cols.csv", "A,B,C\n1,2,3\n")
    with pytest.raises(CommandError, match="missing required columns"):
        call_command("load_fuel_prices", csv=str(bad_csv))

    # Empty USPlace table when CSV lacks coordinates
    raw_csv = _write_csv(
        tmp_path,
        "raw.csv",
        HEADER + "1,STOP,I-35,Austin,TX,100,3.199\n",
    )
    with pytest.raises(CommandError, match="USPlace table is empty"):
        call_command("load_fuel_prices", csv=str(raw_csv))


@pytest.mark.django_db
def test_load_fuel_prices_end_to_end_idempotency_and_geocoded_roundtrip(tmp_path: Path) -> None:
    USPlace.objects.create(
        name="Austin",
        state="TX",
        place_type=USPlace.PlaceType.CITY,
        latitude=30.2672,
        longitude=-97.7431,
    )
    raw_csv = _write_csv(
        tmp_path,
        "raw.csv",
        HEADER
        + "10,EXPENSIVE STOP,I-35,Austin,TX,100,3.599\n"
        + "10,CHEAPER STOP,I-35,Austin,TX,100,3.099\n"
        + "11,CANADIAN STOP,HWY 1,Toronto,ON,200,3.999\n",
    )
    exported_csv = tmp_path / "exported.csv"

    call_command("load_fuel_prices", csv=str(raw_csv), export_geocoded=str(exported_csv))
    assert FuelStation.objects.count() == 1
    station = FuelStation.objects.get(opis_id=10)
    assert station.name == "CHEAPER STOP"
    assert station.retail_price == Decimal("3.09900000")
    assert station.latitude == pytest.approx(30.2672)
    assert exported_csv.is_file()

    # Re-running is idempotent
    call_command("load_fuel_prices", csv=str(raw_csv))
    assert FuelStation.objects.count() == 1

    # Round-trip from pre-geocoded CSV works even when USPlace is empty!
    USPlace.objects.all().delete()
    FuelStation.objects.all().delete()
    call_command("load_fuel_prices", csv=str(exported_csv))
    assert FuelStation.objects.count() == 1
    reloaded = FuelStation.objects.get(opis_id=10)
    assert reloaded.retail_price == Decimal("3.09900000")
    assert reloaded.latitude == pytest.approx(30.2672)
    assert reloaded.geocode_source == FuelStation.GeocodeSource.US_PLACE


def test_export_geocoded_csv_creates_parent_directories(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "dir" / "out.csv"
    export_geocoded_csv([], nested)
    assert nested.is_file()
    assert nested.read_text(encoding="utf-8").startswith("OPIS Truckstop ID,")


@pytest.mark.django_db
def test_load_fuel_prices_falls_back_to_geocoded_csv_when_raw_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    geocoded_csv = _write_csv(
        tmp_path,
        "fuel-prices-geocoded.csv",
        GEOCODED_HEADER + "42,FALLBACK STOP,I-35,Austin,TX,100,2.999,30.2672,-97.7431,us_place\n",
    )
    monkeypatch.setattr(load_fuel_prices_cmd, "DEFAULT_RAW_CSV", tmp_path / "absent.csv")
    monkeypatch.setattr(load_fuel_prices_cmd, "DEFAULT_GEOCODED_CSV", geocoded_csv)

    call_command("load_fuel_prices")
    assert FuelStation.objects.count() == 1
    assert FuelStation.objects.get(opis_id=42).name == "FALLBACK STOP"


@pytest.mark.django_db
def test_persist_fuel_stations_resets_cached_spatial_index() -> None:
    reset_station_index()
    try:
        idx_before = get_station_index()
        assert len(idx_before) == 0

        persist_fuel_stations(
            [
                GeocodedStationRow(
                    opis_id=999,
                    name="FRESH STOP",
                    address="I-35",
                    city="Austin",
                    state="TX",
                    rack_id=1,
                    retail_price=Decimal("3.050"),
                    latitude=30.2672,
                    longitude=-97.7431,
                    geocode_source=FuelStation.GeocodeSource.US_PLACE,
                )
            ]
        )

        idx_after = get_station_index()
        assert idx_after is not idx_before
        assert len(idx_after) == 1
    finally:
        reset_station_index()
