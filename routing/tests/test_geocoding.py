import asyncio
import json

import httpx
import pytest
from django.core.cache import cache

from routing.exceptions import (
    InvalidLocationError,
    NonUSLocationError,
    UpstreamServiceError,
)
from routing.models import USPlace
from routing.services.geocoding import LocationResolver, is_within_us_bounds


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    cache.clear()


def _mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _photon_feature(
    *,
    lon: float,
    lat: float,
    countrycode: str = "US",
    name: str = "White House",
    city: str = "Washington",
    state: str = "District of Columbia",
) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "countrycode": countrycode,
            "name": name,
            "city": city,
            "state": state,
        },
    }


def test_is_within_us_bounds_conus_alaska_hawaii_and_border_rejections() -> None:
    # US interior and border cities (CONUS, Alaska, Hawaii)
    assert is_within_us_bounds(30.2672, -97.7431) is True  # Austin, TX
    assert is_within_us_bounds(40.7128, -74.0060) is True  # New York, NY
    assert is_within_us_bounds(42.3314, -83.0458) is True  # Detroit, MI
    assert is_within_us_bounds(42.8864, -78.8784) is True  # Buffalo, NY
    assert is_within_us_bounds(32.7157, -117.1611) is True  # San Diego, CA
    assert is_within_us_bounds(31.7619, -106.4850) is True  # El Paso, TX
    assert is_within_us_bounds(24.5551, -81.7800) is True  # Key West, FL
    assert is_within_us_bounds(47.6062, -122.3321) is True  # Seattle, WA
    assert is_within_us_bounds(61.2181, -149.9003) is True  # Anchorage, AK
    assert is_within_us_bounds(58.3019, -134.4197) is True  # Juneau, AK
    assert is_within_us_bounds(21.3069, -157.8583) is True  # Honolulu, HI

    # Border-adjacent Canadian, Mexican, and Caribbean cities must be rejected
    assert is_within_us_bounds(43.6532, -79.3832) is False  # Toronto, ON
    assert is_within_us_bounds(45.5017, -73.5673) is False  # Montreal, QC
    assert is_within_us_bounds(45.4215, -75.6972) is False  # Ottawa, ON
    assert is_within_us_bounds(49.2827, -123.1207) is False  # Vancouver, BC
    assert is_within_us_bounds(48.4284, -123.3656) is False  # Victoria, BC
    assert is_within_us_bounds(42.3149, -83.0364) is False  # Windsor, ON
    assert is_within_us_bounds(32.5149, -117.0382) is False  # Tijuana, MX
    assert is_within_us_bounds(25.6866, -100.3161) is False  # Monterrey, MX
    assert is_within_us_bounds(31.6904, -106.4245) is False  # Ciudad Juarez, MX
    assert is_within_us_bounds(25.0443, -77.3504) is False  # Nassau, Bahamas
    assert is_within_us_bounds(23.1136, -82.3666) is False  # Havana, Cuba

    # Distant / non-finite rejections
    assert is_within_us_bounds(0.0, 0.0) is False  # Null Island
    assert is_within_us_bounds(51.5074, -0.1278) is False  # London
    assert is_within_us_bounds(35.6762, 139.6503) is False  # Tokyo
    assert is_within_us_bounds(19.4326, -99.1332) is False  # Mexico City
    assert is_within_us_bounds(53.5461, -113.4938) is False  # Edmonton, AB
    assert is_within_us_bounds(float("nan"), -97.0) is False
    assert is_within_us_bounds(30.0, float("inf")) is False


async def test_resolve_coordinate_dict_and_string_zero_external_calls() -> None:
    resolver = LocationResolver()

    loc_dict = await resolver.resolve({"lat": 30.2672, "lon": -97.7431})
    assert loc_dict.latitude == pytest.approx(30.2672)
    assert loc_dict.longitude == pytest.approx(-97.7431)
    assert loc_dict.source == "coordinates"
    assert loc_dict.external_calls == 0

    loc_long_keys = await resolver.resolve({"latitude": 40.7128, "longitude": -74.0060})
    assert loc_long_keys.latitude == pytest.approx(40.7128)
    assert loc_long_keys.external_calls == 0

    loc_str = await resolver.resolve("  34.0522 , -118.2437 ")
    assert loc_str.latitude == pytest.approx(34.0522)
    assert loc_str.longitude == pytest.approx(-118.2437)
    assert loc_str.external_calls == 0


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        12345,
        {},
        {"lat": 30.0},
        {"lon": -97.0},
        {"lat": "abc", "lon": -97.0},
        {"lat": True, "lon": -97.0},
        {"lat": float("nan"), "lon": -97.0},
        {"lat": float("inf"), "lon": -97.0},
        {"lat": 95.0, "lon": -97.0},
        {"lat": 30.0, "lon": -200.0},
        "95.0, -97.0",
    ],
)
async def test_resolve_rejects_malformed_inputs(bad_input) -> None:
    resolver = LocationResolver()
    with pytest.raises(InvalidLocationError):
        await resolver.resolve(bad_input)


@pytest.mark.parametrize(
    "non_us_input",
    [
        {"lat": 51.5074, "lon": -0.1278},
        {"lat": 43.6532, "lon": -79.3832},  # Toronto, ON
        {"lat": 32.5149, "lon": -117.0382},  # Tijuana, MX
        {"lat": 25.0443, "lon": -77.3504},  # Nassau, Bahamas
        {"lat": 0.0, "lon": 0.0},
        {"lat": 19.4326, "lon": -99.1332},
        "51.5074, -0.1278",
        "43.6532, -79.3832",
        "Toronto, ON",
        "Calgary, AB",
        "Vancouver, BC, Canada",
        "Paris, France",
        "London, UK",
        "Monterrey, Mexico",
    ],
)
async def test_resolve_rejects_non_us_without_calling_external_api(non_us_input) -> None:
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"features": []})

    async with _mock_client(fail_if_called) as client:
        resolver = LocationResolver(http_client=client)
        with pytest.raises(NonUSLocationError):
            await resolver.resolve(non_us_input)
    assert called is False


@pytest.mark.django_db(transaction=True)
async def test_resolve_zip_and_city_state_locally_with_zero_http_calls() -> None:
    await USPlace.objects.acreate(
        name="Austin",
        state="TX",
        postal_code="78701",
        place_type=USPlace.PlaceType.ZIP,
        latitude=30.2713,
        longitude=-97.7426,
    )
    await USPlace.objects.acreate(
        name="Austin",
        state="TX",
        place_type=USPlace.PlaceType.CITY,
        latitude=30.2672,
        longitude=-97.7431,
    )
    await USPlace.objects.acreate(
        name="Mount Jackson",
        state="VA",
        place_type=USPlace.PlaceType.CITY,
        latitude=38.7457,
        longitude=-78.6425,
    )
    await USPlace.objects.acreate(
        name="DeForest",
        state="WI",
        place_type=USPlace.PlaceType.CITY,
        latitude=43.2481,
        longitude=-89.3429,
    )

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("External geocoder must not be called for local USPlace hits")

    async with _mock_client(fail_if_called) as client:
        resolver = LocationResolver(http_client=client)

        # City centroid preferred over ZIP centroid
        austin = await resolver.resolve("Austin, TX")
        assert austin.latitude == pytest.approx(30.2672)
        assert austin.source == "us_place_city"
        assert austin.external_calls == 0

        # Full state name & USA suffix
        austin_full = await resolver.resolve("Austin, Texas, USA")
        assert austin_full.latitude == pytest.approx(30.2672)
        assert austin_full.external_calls == 0

        # Abbreviation normalization
        mt_jackson = await resolver.resolve("Mt. Jackson, VA")
        assert mt_jackson.latitude == pytest.approx(38.7457)
        assert mt_jackson.external_calls == 0

        # Spaceless compact fallback
        deforest = await resolver.resolve("De Forest, WI")
        assert deforest.latitude == pytest.approx(43.2481)
        assert deforest.external_calls == 0

        # 5-digit ZIP and ZIP+4
        zip5 = await resolver.resolve("78701")
        assert zip5.latitude == pytest.approx(30.2713)
        assert zip5.source == "us_place_zip"
        assert zip5.external_calls == 0

        zip9 = await resolver.resolve("78701-1234")
        assert zip9.latitude == pytest.approx(30.2713)
        assert zip9.external_calls == 0

        # Unknown 5-digit ZIP fails fast with 0 HTTP calls
        with pytest.raises(InvalidLocationError, match="Unknown US ZIP"):
            await resolver.resolve("00000")


@pytest.mark.django_db(transaction=True)
async def test_photon_fallback_resolves_street_address_and_caches_subsequent_calls() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "features": [
                    _photon_feature(
                        lon=-77.0365,
                        lat=38.8977,
                        countrycode="US",
                        name="1600 Pennsylvania Ave NW",
                        city="Washington",
                        state="District of Columbia",
                    )
                ]
            },
        )

    async with _mock_client(handler) as client:
        resolver = LocationResolver(http_client=client)

        first = await resolver.resolve("1600 Pennsylvania Ave NW, Washington, DC")
        assert first.latitude == pytest.approx(38.8977)
        assert first.longitude == pytest.approx(-77.0365)
        assert first.source == "photon"
        assert first.external_calls == 1
        assert call_count == 1

        # Second call hits async cache -> 0 external calls
        second = await resolver.resolve("1600 Pennsylvania Ave NW, Washington, DC")
        assert second.latitude == pytest.approx(38.8977)
        assert second.source == "photon_cache"
        assert second.external_calls == 0
        assert call_count == 1


@pytest.mark.django_db(transaction=True)
async def test_photon_rejects_non_us_top_match_even_when_us_homonym_follows() -> None:
    def mixed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "features": [
                    _photon_feature(
                        lon=-6.2603,
                        lat=53.3498,
                        countrycode="IE",
                        name="Dublin",
                        city="Dublin",
                        state="Leinster",
                    ),
                    _photon_feature(
                        lon=-83.1141,
                        lat=40.0992,
                        countrycode="US",
                        name="Dublin",
                        city="Dublin",
                        state="Ohio",
                    ),
                ]
            },
        )

    async with _mock_client(mixed_handler) as client:
        resolver = LocationResolver(http_client=client)
        with pytest.raises(NonUSLocationError):
            await resolver.resolve("Dublin, Ireland")

    def foreign_only_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "features": [
                    _photon_feature(lon=2.2945, lat=48.8584, countrycode="FR", name="Eiffel Tower")
                ]
            },
        )

    async with _mock_client(foreign_only_handler) as client:
        resolver = LocationResolver(http_client=client)
        with pytest.raises(NonUSLocationError):
            await resolver.resolve("Eiffel Tower")


@pytest.mark.django_db(transaction=True)
async def test_photon_empty_features_raises_invalid_location() -> None:
    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"features": []})

    async with _mock_client(empty_handler) as client:
        resolver = LocationResolver(http_client=client)
        with pytest.raises(InvalidLocationError, match="Could not resolve"):
            await resolver.resolve("Zzz Nonexistent Address 999999")


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize(
    "scenario",
    [
        "timeout",
        "connect_error",
        "http_500",
        "http_429",
        "invalid_json",
        "bad_schema",
        "bad_coords",
    ],
)
async def test_photon_upstream_failures_raise_upstream_service_error(scenario: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "timeout":
            raise httpx.ReadTimeout("timed out")
        if scenario == "connect_error":
            raise httpx.ConnectError("connection refused")
        if scenario == "http_500":
            return httpx.Response(500, text="Internal Server Error")
        if scenario == "http_429":
            return httpx.Response(429, text="Too Many Requests")
        if scenario == "invalid_json":
            return httpx.Response(200, content=b"{not-json")
        if scenario == "bad_schema":
            return httpx.Response(200, content=json.dumps(["not", "a", "dict"]).encode())
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "geometry": {"coordinates": ["bad"]},
                        "properties": {"countrycode": "US"},
                    }
                ]
            },
        )

    async with _mock_client(handler) as client:
        resolver = LocationResolver(http_client=client)
        with pytest.raises(UpstreamServiceError):
            await resolver.resolve(f"123 Main St {scenario}, Somewhere")


@pytest.mark.django_db(transaction=True)
async def test_resolve_pair_runs_photon_requests_concurrently() -> None:
    both_started = asyncio.Event()
    in_flight = 0

    async def concurrent_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight
        in_flight += 1
        if in_flight == 2:
            both_started.set()
        # Wait briefly to prove both coroutines are executing concurrently via asyncio.gather.
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        q = request.url.params.get("q", "")
        if "Alpha" in q:
            feat = _photon_feature(lon=-97.7431, lat=30.2672, name="Alpha St", city="Austin")
        else:
            feat = _photon_feature(lon=-74.0060, lat=40.7128, name="Beta Ave", city="New York")
        return httpx.Response(200, json={"features": [feat]})

    async with _mock_client(concurrent_handler) as client:
        resolver = LocationResolver(http_client=client)
        start, finish = await resolver.resolve_pair("100 Alpha St", "200 Beta Ave")

    assert start.latitude == pytest.approx(30.2672)
    assert finish.latitude == pytest.approx(40.7128)
    assert start.external_calls + finish.external_calls == 2
