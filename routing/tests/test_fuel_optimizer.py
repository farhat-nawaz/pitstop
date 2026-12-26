import math
import random
import time
from decimal import Decimal

import pytest

from routing.exceptions import InsufficientFuelCoverageError
from routing.services.fuel_optimizer import FuelPlan, optimize_fuel_stops
from routing.services.spatial_index import CorridorStation, IndexedStation


def _cand(
    opis_id: int,
    mile: float,
    price: str,
    *,
    detour: float = 0.5,
) -> CorridorStation:
    station = IndexedStation(
        opis_id=opis_id,
        name=f"STOP #{opis_id}",
        address="I-40",
        city="Town",
        state="TX",
        rack_id=100,
        retail_price=Decimal(price),
        latitude=35.0,
        longitude=-100.0,
    )
    return CorridorStation(
        station=station,
        mile_marker=mile,
        detour_miles=detour,
    )


def _assert_physical_and_financial_invariants(plan: FuelPlan) -> None:
    """Assert every physical range and financial accounting invariant on any FuelPlan."""
    assert plan.en_route_fuel_cost == sum((s.cost for s in plan.stops), Decimal("0.00"))
    assert plan.total_fuel_cost == plan.initial_fuel_cost + plan.en_route_fuel_cost
    initial_miles = plan.initial_fuel_gallons * plan.vehicle_mpg
    expected_purchased = max(0.0, (plan.total_distance_miles - initial_miles) / plan.vehicle_mpg)
    assert plan.total_gallons_purchased == pytest.approx(expected_purchased, abs=1e-2)

    prev_mile = 0.0
    prev_fuel_after = plan.initial_fuel_gallons * plan.vehicle_mpg
    for idx, stop in enumerate(plan.stops, start=1):
        assert stop.sequence == idx
        assert stop.gallons_purchased > 0.0
        leg = stop.mile_marker - prev_mile
        assert leg >= -1e-6
        assert leg <= prev_fuel_after + 0.05
        assert stop.fuel_on_arrival_miles >= -0.05
        assert stop.fuel_after_refuel_miles <= plan.vehicle_max_range_miles + 0.05
        prev_mile = stop.mile_marker
        prev_fuel_after = stop.fuel_after_refuel_miles

    final_leg = plan.total_distance_miles - prev_mile
    assert final_leg <= prev_fuel_after + 0.05


def _dp_oracle_min_cost(
    stations: list[tuple[int, float]],
    *,
    total_distance: int,
    max_range: int,
    initial_fuel: int,
    mpg: float = 10.0,
) -> float | None:
    """Exact integer-mile dynamic programming oracle for en-route refueling cost.

    ``stations`` is a list of ``(mile, price_per_gallon)`` with strictly increasing integer miles.
    Returns exact minimum en-route dollar cost, or None if infeasible.
    """
    if total_distance <= initial_fuel:
        return 0.0
    if not stations or stations[0][0] > initial_fuel:
        return None

    nodes = [*stations, (total_distance, 0.0)]
    m = len(nodes)
    inf = float("inf")

    dp = [[inf] * (max_range + 1) for _ in range(m)]
    for f in range(max_range + 1):
        dp[m - 1][f] = 0.0

    for i in range(m - 2, -1, -1):
        mile_i, price_i = nodes[i]
        cost_per_mile = price_i / mpg
        drive_cost = [inf] * (max_range + 1)
        for k in range(max_range + 1):
            best = inf
            for j in range(i + 1, m):
                dist = nodes[j][0] - mile_i
                if dist > k:
                    break
                cand = dp[j][k - dist]
                if cand < best:
                    best = cand
            drive_cost[k] = best

        running_min = inf
        for f in range(max_range, -1, -1):
            running_min = min(running_min, drive_cost[f] + f * cost_per_mile)
            dp[i][f] = running_min - f * cost_per_mile

    best_start = inf
    for i, (mile_i, _) in enumerate(stations):
        if mile_i <= initial_fuel:
            best_start = min(best_start, dp[i][initial_fuel - mile_i])
    return None if math.isinf(best_start) else best_start


# --- Invariant & Boundary Tests ---


@pytest.mark.parametrize("distance", [0.0, 196.0, 382.0, 500.0])
def test_trips_up_to_500_miles_require_zero_stops_on_full_tank(distance: float) -> None:
    # Even with zero stations, trips <= 500 miles finish on the full starting tank.
    plan_empty = optimize_fuel_stops([], total_distance_miles=distance)
    assert plan_empty.stops == ()
    assert plan_empty.initial_fuel_percent == 100.0
    assert plan_empty.initial_fuel_gallons == 50.0
    assert plan_empty.total_gallons_purchased == 0.0
    assert plan_empty.en_route_fuel_cost == Decimal("0.00")
    assert plan_empty.total_fuel_cost == Decimal("0.00")
    assert plan_empty.average_price_per_gallon is None
    assert plan_empty.fuel_on_arrival_at_finish_miles == pytest.approx(500.0 - distance)
    _assert_physical_and_financial_invariants(plan_empty)


def test_sub_500_mile_trip_values_initial_fuel_at_first_corridor_station() -> None:
    # Austin -> Dallas (196 mi): 0 en-route stops, 19.6 gal consumed @ $2.900 = $56.84
    plan = optimize_fuel_stops(
        [_cand(1, 20.0, "2.900"), _cand(2, 120.0, "3.400")],
        total_distance_miles=196.0,
    )
    assert plan.stops == ()
    assert plan.total_gallons_consumed == pytest.approx(19.6)
    assert plan.total_gallons_purchased == 0.0
    assert plan.en_route_fuel_cost == Decimal("0.00")
    assert plan.initial_fuel_cost == Decimal("56.84")
    assert plan.total_fuel_cost == Decimal("56.84")
    assert plan.average_price_per_gallon == Decimal("2.900")
    _assert_physical_and_financial_invariants(plan)


def test_sparse_western_origin_with_first_station_beyond_25_miles_succeeds() -> None:
    # Mimics Los Angeles -> East where nearest station is 132.1 miles away
    plan = optimize_fuel_stops(
        [_cand(1, 132.1, "3.900"), _cand(2, 480.0, "3.100")],
        total_distance_miles=800.0,
    )
    # Coasts past expensive mile 132.1 on full 500 mi tank and refuels at cheap mile 480.0!
    assert [s.station.opis_id for s in plan.stops] == [2]
    assert plan.stops[0].fuel_on_arrival_miles == pytest.approx(20.0)
    assert plan.stops[0].gallons_purchased == pytest.approx(30.0)
    # Initial 50 gal priced at first corridor station ($3.900) = $195.00
    assert plan.initial_fuel_cost == Decimal("195.00")
    # En-route 30 gal @ $3.100 = $93.00
    assert plan.en_route_fuel_cost == Decimal("93.00")
    assert plan.total_fuel_cost == Decimal("288.00")
    _assert_physical_and_financial_invariants(plan)


def test_just_over_500_mile_boundary_succeeds_at_500_and_fails_at_500_1() -> None:
    # Station at exact mile 500.0 is reachable on full 500.0 mi tank
    plan = optimize_fuel_stops(
        [_cand(1, 500.0, "3.000")],
        total_distance_miles=501.0,
    )
    assert len(plan.stops) == 1
    assert plan.stops[0].gallons_purchased == pytest.approx(0.1)
    assert plan.en_route_fuel_cost == Decimal("0.30")
    assert plan.initial_fuel_cost == Decimal("150.00")
    assert plan.total_fuel_cost == Decimal("150.30")
    _assert_physical_and_financial_invariants(plan)

    # Station at mile 500.1 is unreachable on 500.0 mi starting tank
    with pytest.raises(InsufficientFuelCoverageError, match="initial 500.0-mile"):
        optimize_fuel_stops(
            [_cand(1, 500.1, "3.000")],
            total_distance_miles=501.0,
        )


def test_exact_500_mile_leg_succeeds_and_500_1_mile_gap_fails() -> None:
    # Exact 500 mi leg from mile 200 -> mile 700 succeeds
    plan = optimize_fuel_stops(
        [_cand(1, 200.0, "3.000"), _cand(2, 700.0, "3.100")],
        total_distance_miles=900.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [1, 2]
    assert plan.stops[1].fuel_on_arrival_miles == pytest.approx(0.0)
    _assert_physical_and_financial_invariants(plan)

    # Interior gap 500.1 mi (200 -> 700.1) fails cleanly with gap metadata
    with pytest.raises(InsufficientFuelCoverageError) as exc_info:
        optimize_fuel_stops(
            [_cand(1, 200.0, "3.000"), _cand(2, 700.1, "3.100")],
            total_distance_miles=900.0,
        )
    assert exc_info.value.details["gap_start_miles"] == 200.0
    assert exc_info.value.details["gap_end_miles"] == 700.1

    # End gap 500.1 mi (200 -> 700.1 destination) fails cleanly
    with pytest.raises(InsufficientFuelCoverageError):
        optimize_fuel_stops(
            [_cand(1, 200.0, "3.000")],
            total_distance_miles=700.1,
        )


def test_empty_stations_on_trip_over_500_miles_raises_error() -> None:
    with pytest.raises(InsufficientFuelCoverageError):
        optimize_fuel_stops([], total_distance_miles=600.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"total_distance_miles": -1.0}, "total_distance_miles"),
        ({"total_distance_miles": float("nan")}, "total_distance_miles"),
        ({"total_distance_miles": 100.0, "max_range_miles": 0.0}, "max_range_miles"),
        ({"total_distance_miles": 100.0, "mpg": -10.0}, "mpg"),
        ({"total_distance_miles": 100.0, "initial_fuel_fraction": -0.1}, "initial_fuel_fraction"),
        ({"total_distance_miles": 100.0, "initial_fuel_fraction": 1.5}, "initial_fuel_fraction"),
    ],
)
def test_invalid_optimizer_parameters_raise_value_error(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        optimize_fuel_stops([], **kwargs)


# --- Tricky Algorithmic Edge Cases ---


def test_skips_expensive_early_station_inside_initial_range() -> None:
    # A@100 ($4.00) and B@400 ($2.80) are both reachable on initial 500 mi tank.
    # Optimizer must coast past A with 0 purchase and buy only at B.
    plan = optimize_fuel_stops(
        [_cand(1, 100.0, "4.000"), _cand(2, 400.0, "2.800")],
        total_distance_miles=700.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [2]
    # Arrives at B with 100 mi remaining, needs 300 mi -> buys 200 mi = 20.0 gal @ $2.80 = $56.00
    assert plan.stops[0].fuel_on_arrival_miles == pytest.approx(100.0)
    assert plan.stops[0].gallons_purchased == pytest.approx(20.0)
    assert plan.en_route_fuel_cost == Decimal("56.00")
    _assert_physical_and_financial_invariants(plan)


def test_fills_cheap_early_station_before_expensive_lookahead() -> None:
    # A@300 ($2.50) is cheap; B@450 ($4.00) is expensive; D=900 (600 mi from A -> cannot skip B!)
    # Arrives A with 200 mi; fills to 500 (+300 mi @ $2.50 = $75),
    # arrives B with 350 mi, and buys +100 mi @ $4.00 = $40.
    plan = optimize_fuel_stops(
        [_cand(1, 300.0, "2.500"), _cand(2, 450.0, "4.000")],
        total_distance_miles=900.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [1, 2]
    assert plan.stops[0].gallons_purchased == pytest.approx(30.0)
    assert plan.stops[1].gallons_purchased == pytest.approx(10.0)
    assert plan.en_route_fuel_cost == Decimal("75.00") + Decimal("40.00")
    _assert_physical_and_financial_invariants(plan)


def test_equal_price_stations_do_not_create_unnecessary_extra_stops() -> None:
    # A@200 ($3.00) and B@400 ($3.00), D=650: 1 stop at A suffices (or B — both exact $45 en-route)
    plan = optimize_fuel_stops(
        [_cand(1, 200.0, "3.000"), _cand(2, 400.0, "3.000")],
        total_distance_miles=650.0,
    )
    assert len(plan.stops) == 1
    assert plan.en_route_fuel_cost == Decimal("45.00")
    _assert_physical_and_financial_invariants(plan)


def test_duplicate_mile_marker_collapses_to_cheapest_then_lowest_detour() -> None:
    plan = optimize_fuel_stops(
        [
            _cand(1, 300.0, "3.200", detour=0.1),
            _cand(2, 300.0, "2.900", detour=3.0),
            _cand(3, 300.0, "2.900", detour=0.4),
        ],
        total_distance_miles=600.0,
    )
    assert len(plan.stops) == 1
    assert plan.stops[0].station.opis_id == 3
    _assert_physical_and_financial_invariants(plan)


# --- Randomized DP-Oracle Mathematical Optimality Proof ---


@pytest.mark.parametrize("initial_fraction", [1.0, 0.05])
def test_matches_exact_dp_oracle_across_100_randomized_routes(initial_fraction: float) -> None:
    """Prove exact global minimum cost against an independent DP oracle on 100 random routes."""
    rng = random.Random(2026 if initial_fraction == 1.0 else 2027)
    max_range = 100
    initial_fuel = int(round(max_range * initial_fraction))

    feasible_checked = 0
    infeasible_checked = 0

    for trial in range(100):
        total_dist = rng.randint(1, 450)
        num_stations = rng.randint(0, 18)
        sample_k = min(num_stations, total_dist + 1)
        raw_miles = sorted(rng.sample(range(0, total_dist + 1), k=sample_k))

        needs_start = not raw_miles or raw_miles[0] > initial_fuel
        if trial < 80 and total_dist > initial_fuel and needs_start:
            raw_miles.insert(0, rng.randint(0, initial_fuel))

        price_pool = ["2.50", "2.75", "3.00", "3.00", "3.25", "3.50", "4.00", "4.50"]
        oracle_stations: list[tuple[int, float]] = []
        candidates: list[CorridorStation] = []
        for idx, mile in enumerate(raw_miles):
            price_str = rng.choice(price_pool)
            oracle_stations.append((mile, float(price_str)))
            candidates.append(_cand(idx + 1, float(mile), price_str))

        oracle_cost = _dp_oracle_min_cost(
            oracle_stations,
            total_distance=total_dist,
            max_range=max_range,
            initial_fuel=initial_fuel,
            mpg=10.0,
        )

        if oracle_cost is None:
            infeasible_checked += 1
            with pytest.raises(InsufficientFuelCoverageError):
                optimize_fuel_stops(
                    candidates,
                    total_distance_miles=float(total_dist),
                    max_range_miles=float(max_range),
                    mpg=10.0,
                    initial_fuel_fraction=initial_fraction,
                )
        else:
            feasible_checked += 1
            plan = optimize_fuel_stops(
                candidates,
                total_distance_miles=float(total_dist),
                max_range_miles=float(max_range),
                mpg=10.0,
                initial_fuel_fraction=initial_fraction,
            )
            _assert_physical_and_financial_invariants(plan)
            exact_greedy_cost = sum(
                s.gallons_purchased * float(s.price_per_gallon) for s in plan.stops
            )
            assert exact_greedy_cost == pytest.approx(oracle_cost, abs=1e-4), (
                f"Trial {trial} mismatch: greedy={exact_greedy_cost} vs dp={oracle_cost}"
            )

    assert feasible_checked >= 35
    assert infeasible_checked >= 5


def test_coast_to_coast_2800_mile_optimizer_speed_and_invariants() -> None:
    rng = random.Random(99)
    candidates = [
        _cand(i + 1, float(i * 5 + 3), f"{rng.uniform(2.70, 4.20):.3f}")
        for i in range(560)
    ]

    t0 = time.perf_counter()
    plan = optimize_fuel_stops(candidates, total_distance_miles=2800.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 10.0, f"Optimizer took {elapsed_ms:.2f} ms (expected < 10 ms)"
    assert len(plan.stops) >= 5  # 2800 mi - 500 mi start tank = 2300 mi -> at least 5 stops
    assert plan.total_gallons_consumed == pytest.approx(280.0)
    assert plan.total_gallons_purchased == pytest.approx(230.0)
    _assert_physical_and_financial_invariants(plan)
