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
        corridor_tier_miles=10.0,
    )


def _assert_physical_and_financial_invariants(plan: FuelPlan) -> None:
    """Assert every physical range and financial accounting invariant on any FuelPlan."""
    assert plan.total_fuel_cost == sum((s.cost for s in plan.stops), Decimal("0.00"))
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
    """Exact integer-mile dynamic programming oracle for verifying global optimality.

    ``stations`` is a list of ``(mile, price_per_gallon)`` with strictly increasing integer miles.
    Returns exact minimum dollar cost, or None if infeasible.
    """
    if total_distance <= initial_fuel:
        return 0.0
    if not stations or stations[0][0] > initial_fuel:
        return None

    # Append virtual destination at total_distance
    nodes = [*stations, (total_distance, 0.0)]
    m = len(nodes)
    inf = float("inf")

    # dp[i][f] = minimum cost to reach destination starting at node i with integer fuel f
    dp = [[inf] * (max_range + 1) for _ in range(m)]
    for f in range(max_range + 1):
        dp[m - 1][f] = 0.0

    for i in range(m - 2, -1, -1):
        mile_i, price_i = nodes[i]
        cost_per_mile = price_i / mpg
        # First compute cost with fuel_after_refuel = k (driving directly to any reachable j > i)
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

        # Allow buying b >= 0 miles at node i: dp[i][f] = min_{k >= f} (drive_cost[k] + (k - f)*c)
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


@pytest.mark.parametrize("distance", [0.0, 10.0, 25.0])
def test_short_trips_within_5_percent_initial_fuel_need_zero_stops(distance: float) -> None:
    # Even with zero stations on the route, trips <= 25 miles complete on initial 5% fuel.
    plan = optimize_fuel_stops([], total_distance_miles=distance)
    assert plan.stops == ()
    assert plan.total_fuel_cost == Decimal("0.00")
    assert plan.total_gallons_purchased == 0.0
    assert plan.initial_fuel_percent == 5.0
    assert plan.initial_fuel_gallons == 2.5
    assert plan.average_price_per_gallon is None
    assert plan.fuel_on_arrival_at_finish_miles == pytest.approx(25.0 - distance)
    _assert_physical_and_financial_invariants(plan)


def test_just_over_initial_range_boundary_succeeds_at_25_and_fails_at_25_1() -> None:
    # Station at exact mile 25.0 is reachable on 25.0 mi initial fuel
    plan = optimize_fuel_stops(
        [_cand(1, 25.0, "3.000")],
        total_distance_miles=26.0,
    )
    assert len(plan.stops) == 1
    assert plan.stops[0].gallons_purchased == pytest.approx(0.1)
    assert plan.total_fuel_cost == Decimal("0.30")
    _assert_physical_and_financial_invariants(plan)

    # Station at mile 25.1 is unreachable on 25.0 mi initial fuel
    with pytest.raises(InsufficientFuelCoverageError, match="initial 25.0-mile"):
        optimize_fuel_stops(
            [_cand(1, 25.1, "3.000")],
            total_distance_miles=26.0,
        )


def test_exact_500_mile_leg_succeeds_and_500_1_mile_gap_fails() -> None:
    # Exact 500 mi leg from mile 20 -> mile 520 succeeds
    plan = optimize_fuel_stops(
        [_cand(1, 20.0, "3.000"), _cand(2, 520.0, "3.100")],
        total_distance_miles=600.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [1, 2]
    assert plan.stops[1].fuel_on_arrival_miles == pytest.approx(0.0)
    _assert_physical_and_financial_invariants(plan)

    # Interior gap 500.1 mi (20 -> 520.1) fails cleanly with gap metadata
    with pytest.raises(InsufficientFuelCoverageError) as exc_info:
        optimize_fuel_stops(
            [_cand(1, 20.0, "3.000"), _cand(2, 520.1, "3.100")],
            total_distance_miles=600.0,
        )
    assert exc_info.value.details["gap_start_miles"] == 20.0
    assert exc_info.value.details["gap_end_miles"] == 520.1

    # End gap 500.1 mi (20 -> 520.1 destination) fails cleanly
    with pytest.raises(InsufficientFuelCoverageError):
        optimize_fuel_stops(
            [_cand(1, 20.0, "3.000")],
            total_distance_miles=520.1,
        )


def test_empty_stations_on_trip_over_initial_range_raises_error() -> None:
    with pytest.raises(InsufficientFuelCoverageError):
        optimize_fuel_stops([], total_distance_miles=100.0)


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


def test_skips_expensive_early_station_inside_initial_25_mile_window() -> None:
    # A@5 ($4.00) and B@20 ($2.80) are both reachable on initial 25 mi fuel.
    # Optimizer must coast past A with 0 purchase and NOT emit A in stops.
    plan = optimize_fuel_stops(
        [_cand(1, 5.0, "4.000"), _cand(2, 20.0, "2.800")],
        total_distance_miles=200.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [2]
    # Arrives at B with 5 mi remaining, needs 180 mi -> buys 175 mi = 17.5 gal @ $2.80 = $49.00
    assert plan.stops[0].fuel_on_arrival_miles == pytest.approx(5.0)
    assert plan.stops[0].gallons_purchased == pytest.approx(17.5)
    assert plan.total_fuel_cost == Decimal("49.00")
    _assert_physical_and_financial_invariants(plan)


def test_fills_cheap_early_station_before_expensive_lookahead() -> None:
    # A@10 ($2.50) is cheap; B@20 ($4.00) is expensive; D=520 (510 mi from A -> cannot skip B!)
    # Optimal: fill full 500 at A (+485 mi @ $2.50), arrive B with 490, buy +10 mi @ $4.00!
    plan = optimize_fuel_stops(
        [_cand(1, 10.0, "2.500"), _cand(2, 20.0, "4.000")],
        total_distance_miles=520.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [1, 2]
    assert plan.stops[0].gallons_purchased == pytest.approx(48.5)
    assert plan.stops[1].gallons_purchased == pytest.approx(1.0)
    assert plan.total_fuel_cost == Decimal("121.25") + Decimal("4.00")
    _assert_physical_and_financial_invariants(plan)


def test_station_at_mile_zero_and_mile_destination_handled_cleanly() -> None:
    # Cheap station at mile 0, expensive at mile 15, useless station at mile 200 (finish)
    plan = optimize_fuel_stops(
        [_cand(1, 0.0, "2.500"), _cand(2, 15.0, "3.500"), _cand(3, 200.0, "1.000")],
        total_distance_miles=200.0,
    )
    assert [s.station.opis_id for s in plan.stops] == [1]
    assert plan.stops[0].gallons_purchased == pytest.approx(17.5)
    assert plan.total_fuel_cost == Decimal("43.75")
    _assert_physical_and_financial_invariants(plan)


def test_equal_price_stations_do_not_create_unnecessary_extra_stops() -> None:
    # A@10 ($3.00) and B@200 ($3.00), D=400: 1 stop at A suffices!
    plan = optimize_fuel_stops(
        [_cand(1, 10.0, "3.000"), _cand(2, 200.0, "3.000")],
        total_distance_miles=400.0,
    )
    assert len(plan.stops) == 1
    assert plan.stops[0].station.opis_id == 1
    assert plan.total_fuel_cost == Decimal("112.50")
    _assert_physical_and_financial_invariants(plan)


def test_duplicate_mile_marker_collapses_to_cheapest_then_lowest_detour() -> None:
    plan = optimize_fuel_stops(
        [
            _cand(1, 15.0, "3.200", detour=0.1),
            _cand(2, 15.0, "2.900", detour=3.0),
            _cand(3, 15.0, "2.900", detour=0.4),
        ],
        total_distance_miles=150.0,
    )
    assert len(plan.stops) == 1
    # OPIS 3 beats OPIS 1 (cheaper) and OPIS 2 (smaller detour on tied price)
    assert plan.stops[0].station.opis_id == 3
    _assert_physical_and_financial_invariants(plan)


# --- Randomized DP-Oracle Mathematical Optimality Proof ---


def test_matches_exact_dp_oracle_across_100_randomized_routes() -> None:
    """Prove exact global minimum cost against an independent DP oracle on 100 random routes."""
    rng = random.Random(2026)
    max_range = 100  # Scaled down so integer DP table (100 states) runs in milliseconds
    initial_fuel = 5  # Exact 5% invariant!

    feasible_checked = 0
    infeasible_checked = 0

    for trial in range(100):
        total_dist = rng.randint(1, 450)
        num_stations = rng.randint(0, 18)
        sample_k = min(num_stations, total_dist + 1)
        raw_miles = sorted(rng.sample(range(0, total_dist + 1), k=sample_k))

        # Guarantee ~80% feasible routes by injecting a start station on most trials
        needs_start = not raw_miles or raw_miles[0] > initial_fuel
        if trial < 80 and total_dist > initial_fuel and needs_start:
            raw_miles.insert(0, rng.randint(0, initial_fuel))

        # Generate prices with intentional ties, valleys, and spikes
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
                    initial_fuel_fraction=0.05,
                )
        else:
            feasible_checked += 1
            plan = optimize_fuel_stops(
                candidates,
                total_distance_miles=float(total_dist),
                max_range_miles=float(max_range),
                mpg=10.0,
                initial_fuel_fraction=0.05,
            )
            _assert_physical_and_financial_invariants(plan)
            # Exact unrounded greedy cost must match exact DP oracle cost!
            exact_greedy_cost = sum(
                s.gallons_purchased * float(s.price_per_gallon) for s in plan.stops
            )
            assert exact_greedy_cost == pytest.approx(oracle_cost, abs=1e-4), (
                f"Trial {trial} mismatch: greedy={exact_greedy_cost} vs dp={oracle_cost}"
            )

    assert feasible_checked >= 35
    assert infeasible_checked >= 10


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
    assert len(plan.stops) >= 6  # 2800 mi / 500 mi range needs at least 6 stops
    assert plan.total_gallons_consumed == pytest.approx(280.0)
    assert plan.total_gallons_purchased == pytest.approx(277.5)
    _assert_physical_and_financial_invariants(plan)
