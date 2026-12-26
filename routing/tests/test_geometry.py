import math

import numpy as np
import pytest

from routing.services.geometry import (
    EARTH_RADIUS_MILES,
    arc_miles_to_chord_miles,
    chord_miles_to_arc_miles,
    compute_bounds,
    decode_polyline,
    encode_polyline,
    haversine_miles,
    haversine_vectorized_miles,
    latlon_to_ecef_miles,
    resample_route_polyline,
    simplify_polyline,
)


def test_haversine_invariants_and_known_us_distances() -> None:
    # Identity & symmetry
    assert haversine_miles(30.2672, -97.7431, 30.2672, -97.7431) == pytest.approx(0.0, abs=1e-12)
    d_ab = haversine_miles(30.2672, -97.7431, 32.7767, -96.7970)  # Austin <-> Dallas
    d_ba = haversine_miles(32.7767, -96.7970, 30.2672, -97.7431)
    assert d_ab == pytest.approx(d_ba, rel=1e-12)
    assert 180.0 < d_ab < 186.0

    # Cross-country NYC <-> LA (~2445 mi great circle)
    nyc_la = haversine_miles(40.7128, -74.0060, 34.0522, -118.2437)
    assert 2435.0 < nyc_la < 2460.0

    # Dateline crossing (179.9E to 179.9W on equator ~ 13.8 mi)
    dateline = haversine_miles(0.0, 179.9, 0.0, -179.9)
    assert 13.0 < dateline < 14.5

    # Antipodal points == pi * R
    antipodal = haversine_miles(0.0, 0.0, 0.0, 180.0)
    assert antipodal == pytest.approx(math.pi * EARTH_RADIUS_MILES, rel=1e-9)


def test_haversine_vectorized_matches_scalar() -> None:
    lat1 = np.array([30.2672, 40.7128, 0.0])
    lon1 = np.array([-97.7431, -74.0060, 179.9])
    lat2 = np.array([32.7767, 34.0522, 0.0])
    lon2 = np.array([-96.7970, -118.2437, -179.9])

    vec = haversine_vectorized_miles(lat1, lon1, lat2, lon2)
    for i in range(len(lat1)):
        expected = haversine_miles(lat1[i], lon1[i], lat2[i], lon2[i])
        assert vec[i] == pytest.approx(expected, rel=1e-12)


def test_ecef_projection_and_chord_arc_equivalence() -> None:
    lats = [30.2672, 32.7767, 40.7128, 34.0522, 61.2181]
    lons = [-97.7431, -96.7970, -74.0060, -118.2437, -149.9003]
    ecef = latlon_to_ecef_miles(lats, lons)

    assert ecef.shape == (5, 3)
    # Every projected point lies on the sphere of radius EARTH_RADIUS_MILES
    radii = np.linalg.norm(ecef, axis=1)
    assert np.allclose(radii, EARTH_RADIUS_MILES, rtol=1e-12)

    # 3D Euclidean distance converted via chord->arc matches exact Haversine for all pairs
    for i in range(len(lats)):
        for j in range(len(lats)):
            chord = float(np.linalg.norm(ecef[i] - ecef[j]))
            arc_from_chord = chord_miles_to_arc_miles(chord)
            exact = haversine_miles(lats[i], lons[i], lats[j], lons[j])
            assert arc_from_chord == pytest.approx(exact, abs=1e-9)
            assert arc_miles_to_chord_miles(exact) == pytest.approx(chord, abs=1e-9)


@pytest.mark.parametrize("bad_val", [-1.0, float("nan"), float("inf")])
def test_arc_and_chord_reject_invalid_values(bad_val: float) -> None:
    with pytest.raises(ValueError):
        arc_miles_to_chord_miles(bad_val)
    with pytest.raises(ValueError):
        chord_miles_to_arc_miles(bad_val)


def test_resample_route_polyline_invariants_and_scaling() -> None:
    # Austin -> Waco -> Dallas
    coords = [(-97.7431, 30.2672), (-97.1467, 31.5493), (-96.7970, 32.7767)]
    road_miles = 195.4
    sampled = resample_route_polyline(coords, step_miles=5.0, total_distance_miles=road_miles)

    assert sampled.total_distance_miles == pytest.approx(road_miles)
    assert sampled.mile_markers[0] == pytest.approx(0.0)
    assert sampled.mile_markers[-1] == pytest.approx(road_miles)
    assert np.all(np.diff(sampled.mile_markers) > 0.0)
    assert np.max(np.diff(sampled.mile_markers)) <= 5.0 + 1e-9
    # Exact start and finish preserved
    assert sampled.latitudes[0] == pytest.approx(30.2672)
    assert sampled.longitudes[0] == pytest.approx(-97.7431)
    assert sampled.latitudes[-1] == pytest.approx(32.7767)
    assert sampled.longitudes[-1] == pytest.approx(-96.7970)


def test_resample_route_polyline_zero_distance_and_error_paths() -> None:
    # Identical endpoints (0-mile route)
    zero = resample_route_polyline([(-97.7431, 30.2672), (-97.7431, 30.2672)], step_miles=2.0)
    assert len(zero.mile_markers) == 2
    assert zero.total_distance_miles == 0.0

    with pytest.raises(ValueError, match="at least 2"):
        resample_route_polyline([(-97.7431, 30.2672)])

    with pytest.raises(ValueError, match="step_miles"):
        resample_route_polyline([(-97.7, 30.2), (-96.8, 32.7)], step_miles=0.0)

    with pytest.raises(ValueError, match="step_miles"):
        resample_route_polyline([(-97.7, 30.2), (-96.8, 32.7)], step_miles=-2.0)

    with pytest.raises(ValueError, match="total_distance_miles"):
        resample_route_polyline(
            [(-97.7, 30.2), (-96.8, 32.7)], total_distance_miles=-10.0
        )


def test_compute_bounds_happy_and_empty() -> None:
    bounds = compute_bounds([(-97.74, 30.26), (-74.00, 40.71), (-90.19, 38.62)])
    assert bounds == (-97.74, 30.26, -74.00, 40.71)

    with pytest.raises(ValueError, match="empty"):
        compute_bounds([])


def test_encode_and_decode_polyline_matches_google_reference_vector() -> None:
    # Google official spec vector: (lat=38.5, lon=-120.2), (40.7, -120.95), (43.252, -126.453)
    geojson_coords = [(-120.2, 38.5), (-120.95, 40.7), (-126.453, 43.252)]
    encoded = encode_polyline(geojson_coords)
    assert encoded == "_p~iF~ps|U_ulLnnqC_mqNvxq`@"

    decoded = decode_polyline(encoded)
    assert len(decoded) == len(geojson_coords)
    for (lon_d, lat_d), (lon_e, lat_e) in zip(decoded, geojson_coords, strict=True):
        assert lon_d == pytest.approx(lon_e, abs=1e-5)
        assert lat_d == pytest.approx(lat_e, abs=1e-5)

    assert encode_polyline([]) == ""
    assert decode_polyline("") == []

    with pytest.raises(ValueError, match="Truncated"):
        decode_polyline("_p~iF~ps|")  # truncated second coordinate


def test_simplify_polyline_preserves_endpoints_shape_and_limits() -> None:
    # Sharp L-shape with many collinear intermediate points -> corner MUST survive simplification
    leg_a = [(-100.0 + i * 0.1, 30.0) for i in range(50)]
    leg_b = [(-95.0, 30.0 + i * 0.1) for i in range(1, 51)]
    l_shape = leg_a + leg_b

    simplified = simplify_polyline(l_shape, max_points=10)
    assert len(simplified) <= 10
    assert simplified[0] == l_shape[0]
    assert simplified[-1] == l_shape[-1]
    # Corner (-95.0, 30.0) must be preserved
    assert any(
        abs(lon - (-95.0)) < 0.2 and abs(lat - 30.0) < 0.2 for lon, lat in simplified
    )

    # Already small enough -> unchanged
    small = [(-97.0, 30.0), (-96.0, 31.0), (-95.0, 32.0)]
    assert simplify_polyline(small, max_points=5) == small

    # Degenerate zero-span polyline
    same = [(-97.0, 30.0)] * 20
    assert simplify_polyline(same, max_points=5) == [(-97.0, 30.0), (-97.0, 30.0)]

    with pytest.raises(ValueError, match="at least 2"):
        simplify_polyline(small, max_points=1)
