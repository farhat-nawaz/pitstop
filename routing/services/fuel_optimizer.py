"""Exact minimum-cost refueling optimizer obeying 500-mile range, 10 MPG, and full-tank start."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from routing.exceptions import InsufficientFuelCoverageError
from routing.services.spatial_index import CorridorStation, IndexedStation

_EPSILON_MILES: float = 1e-6
_CENT = Decimal("0.01")
_MILLI = Decimal("0.001")


@dataclass(frozen=True, slots=True)
class FuelStopPlan:
    """Single optimal refueling stop along a route."""

    sequence: int
    station: IndexedStation
    mile_marker: float
    distance_from_route_miles: float
    price_per_gallon: Decimal
    gallons_purchased: float
    cost: Decimal
    fuel_on_arrival_miles: float
    fuel_after_refuel_miles: float


@dataclass(frozen=True, slots=True)
class FuelPlan:
    """Complete cost-optimal refueling plan and financial summary."""

    stops: tuple[FuelStopPlan, ...]
    total_distance_miles: float
    vehicle_max_range_miles: float
    vehicle_mpg: float
    initial_fuel_percent: float
    initial_fuel_gallons: float
    total_gallons_consumed: float
    total_gallons_purchased: float
    initial_fuel_cost: Decimal
    en_route_fuel_cost: Decimal
    total_fuel_cost: Decimal
    average_price_per_gallon: Decimal | None
    fuel_on_arrival_at_finish_miles: float


def _collapse_same_mile_stations(
    candidates: Sequence[CorridorStation],
    total_distance_miles: float,
) -> list[CorridorStation]:
    """Filter to [0, total_distance] and keep only the best station at each mile marker.

    Keeping strictly increasing mile markers guarantees termination and dominance pruning:
    at the same mile marker, a higher-priced station is strictly dominated.
    """
    in_bounds = [
        c
        for c in candidates
        if -_EPSILON_MILES <= c.mile_marker <= total_distance_miles + _EPSILON_MILES
    ]
    in_bounds.sort(
        key=lambda c: (
            c.mile_marker,
            c.station.retail_price,
            c.detour_miles,
            c.station.opis_id,
        )
    )

    collapsed: list[CorridorStation] = []
    for candidate in in_bounds:
        clamped_mile = min(total_distance_miles, max(0.0, candidate.mile_marker))
        normalized = (
            candidate
            if clamped_mile == candidate.mile_marker
            else CorridorStation(
                station=candidate.station,
                mile_marker=clamped_mile,
                detour_miles=candidate.detour_miles,
            )
        )
        if not collapsed or (normalized.mile_marker - collapsed[-1].mile_marker) > _EPSILON_MILES:
            collapsed.append(normalized)
        else:
            # Same mile marker: keep strictly better (price, detour, opis_id).
            prev = collapsed[-1]
            if (
                normalized.station.retail_price,
                normalized.detour_miles,
                normalized.station.opis_id,
            ) < (
                prev.station.retail_price,
                prev.detour_miles,
                prev.station.opis_id,
            ):
                collapsed[-1] = normalized

    return collapsed


def _validate_parameters(
    total_distance_miles: float,
    max_range_miles: float,
    mpg: float,
    initial_fuel_fraction: float,
) -> None:
    if not math.isfinite(total_distance_miles) or total_distance_miles < 0.0:
        raise ValueError("total_distance_miles must be a finite non-negative number.")
    if not math.isfinite(max_range_miles) or max_range_miles <= 0.0:
        raise ValueError("max_range_miles must be a finite positive number.")
    if not math.isfinite(mpg) or mpg <= 0.0:
        raise ValueError("mpg must be a finite positive number.")
    if not math.isfinite(initial_fuel_fraction) or not (0.0 <= initial_fuel_fraction <= 1.0):
        raise ValueError("initial_fuel_fraction must be between 0.0 and 1.0 inclusive.")


def optimize_fuel_stops(
    candidates: Sequence[CorridorStation],
    *,
    total_distance_miles: float,
    max_range_miles: float = 500.0,
    mpg: float = 10.0,
    initial_fuel_fraction: float = 1.0,
) -> FuelPlan:
    """Compute the globally minimum-cost refueling plan along a 1D route.

    Invariants:
    - Vehicle starts at mile 0 with ``initial_fuel_fraction * max_range_miles`` of fuel
      (default 100% = 500.0 miles = 50.0 gallons).
    - Tank capacity never exceeds ``max_range_miles`` (500.0 miles = 50.0 gallons).
    - Trips with ``total_distance_miles <= initial_fuel_miles`` require 0 en-route stops.
    - Initial tank fuel burned (``min(total_distance_miles, initial_fuel_miles) / mpg``) is
      valued at the first corridor station's retail price (when available) so ``total_fuel_cost``
      accounts for all fuel consumed across the trip without leaving starting fuel uncosted.
    - Arrival fuel target at the destination is 0.0 miles for trips requiring refueling.
    """
    _validate_parameters(total_distance_miles, max_range_miles, mpg, initial_fuel_fraction)

    initial_fuel_miles = initial_fuel_fraction * max_range_miles
    initial_fuel_gallons = initial_fuel_miles / mpg
    total_gallons_consumed = total_distance_miles / mpg
    mpg_dec = Decimal(str(mpg))

    stations = _collapse_same_mile_stations(candidates, total_distance_miles)
    initial_burned_miles = min(total_distance_miles, initial_fuel_miles)
    if initial_burned_miles > _EPSILON_MILES and stations:
        initial_burned_gal_dec = Decimal(f"{initial_burned_miles:.6f}") / mpg_dec
        initial_fuel_cost = (
            initial_burned_gal_dec * stations[0].station.retail_price
        ).quantize(_CENT, rounding=ROUND_HALF_UP)
    else:
        initial_fuel_cost = Decimal("0.00")

    # Single-tank trip: finish on initial fuel with 0 en-route stops.
    if total_distance_miles <= initial_fuel_miles + _EPSILON_MILES:
        avg_price = (
            stations[0].station.retail_price.quantize(_MILLI, rounding=ROUND_HALF_UP)
            if initial_burned_miles > _EPSILON_MILES and stations
            else None
        )
        return FuelPlan(
            stops=(),
            total_distance_miles=total_distance_miles,
            vehicle_max_range_miles=max_range_miles,
            vehicle_mpg=mpg,
            initial_fuel_percent=round(initial_fuel_fraction * 100.0, 4),
            initial_fuel_gallons=round(initial_fuel_gallons, 4),
            total_gallons_consumed=round(total_gallons_consumed, 4),
            total_gallons_purchased=0.0,
            initial_fuel_cost=initial_fuel_cost,
            en_route_fuel_cost=Decimal("0.00"),
            total_fuel_cost=initial_fuel_cost,
            average_price_per_gallon=avg_price,
            fuel_on_arrival_at_finish_miles=round(
                max(0.0, initial_fuel_miles - total_distance_miles), 4
            ),
        )

    if not stations or stations[0].mile_marker > initial_fuel_miles + _EPSILON_MILES:
        nearest_mile = stations[0].mile_marker if stations else None
        raise InsufficientFuelCoverageError(
            f"No fuel station found within the initial {initial_fuel_miles:.1f}-mile "
            f"({initial_fuel_fraction * 100:.0f}% tank) starting range.",
            details={
                "gap_start_miles": 0.0,
                "gap_end_miles": nearest_mile if nearest_mile is not None else total_distance_miles,
                "initial_range_miles": initial_fuel_miles,
            },
        )

    n = len(stations)
    prices = [s.station.retail_price for s in stations]
    miles = [s.mile_marker for s in stations]

    # Precompute next strictly cheaper station index via monotonic stack in O(n).
    next_strictly_cheaper: list[int | None] = [None] * n
    stack: list[int] = []
    for i in range(n):
        while stack and prices[i] < prices[stack[-1]]:
            next_strictly_cheaper[stack.pop()] = i
        stack.append(i)

    # Precompute next equal-or-cheaper station index (used ONLY for zero-cost coasting).
    next_equal_or_cheaper: list[int | None] = [None] * n
    stack.clear()
    for i in range(n):
        while stack and prices[i] <= prices[stack[-1]]:
            next_equal_or_cheaper[stack.pop()] = i
        stack.append(i)

    # Drive from mile 0 to the first reachable station on initial fuel.
    idx = 0
    fuel = initial_fuel_miles - miles[0]
    stops: list[FuelStopPlan] = []

    while True:
        cur_mile = miles[idx]

        # 1. Coast with 0 purchase if an equal-or-cheaper station is already within current fuel.
        eq_idx = next_equal_or_cheaper[idx]
        if eq_idx is not None and (miles[eq_idx] - cur_mile) <= fuel + _EPSILON_MILES:
            fuel = max(0.0, fuel - (miles[eq_idx] - cur_mile))
            idx = eq_idx
            continue

        # 2. If a strictly cheaper station is reachable within full tank range,
        #    buy just enough fuel to reach it and drive there.
        cheaper_idx = next_strictly_cheaper[idx]
        if (
            cheaper_idx is not None
            and (miles[cheaper_idx] - cur_mile) <= max_range_miles + _EPSILON_MILES
        ):
            dist_to_target = miles[cheaper_idx] - cur_mile
            miles_to_buy = max(0.0, dist_to_target - fuel)
            if miles_to_buy > _EPSILON_MILES:
                stops.append(
                    _build_stop(
                        sequence=len(stops) + 1,
                        candidate=stations[idx],
                        miles_to_buy=miles_to_buy,
                        fuel_on_arrival=fuel,
                        mpg_dec=mpg_dec,
                    )
                )
                fuel += miles_to_buy
            fuel = max(0.0, fuel - dist_to_target)
            idx = cheaper_idx
            continue

        # 3. No strictly cheaper station within tank range: if destination is reachable, finish!
        dist_to_finish = total_distance_miles - cur_mile
        if dist_to_finish <= max_range_miles + _EPSILON_MILES:
            miles_to_buy = max(0.0, dist_to_finish - fuel)
            if miles_to_buy > _EPSILON_MILES:
                stops.append(
                    _build_stop(
                        sequence=len(stops) + 1,
                        candidate=stations[idx],
                        miles_to_buy=miles_to_buy,
                        fuel_on_arrival=fuel,
                        mpg_dec=mpg_dec,
                    )
                )
                fuel += miles_to_buy
            fuel_at_finish = max(0.0, fuel - dist_to_finish)
            break

        # 4. Otherwise, fill tank to max_range_miles and drive to the cheapest reachable station.
        best_next_idx: int | None = None
        best_key: tuple[Decimal, float, float, int] | None = None
        scan = idx + 1
        while scan < n and (miles[scan] - cur_mile) <= max_range_miles + _EPSILON_MILES:
            # Prefer lowest price; on equal price prefer smaller detour, then farther along route.
            key = (
                prices[scan],
                stations[scan].detour_miles,
                -miles[scan],
                stations[scan].station.opis_id,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_next_idx = scan
            scan += 1

        if best_next_idx is None:
            gap_end = stations[scan].mile_marker if scan < n else total_distance_miles
            raise InsufficientFuelCoverageError(
                f"No fuel station reachable within {max_range_miles:.0f} miles after mile "
                f"{cur_mile:.1f} (next coverage at mile {gap_end:.1f}).",
                details={
                    "gap_start_miles": round(cur_mile, 2),
                    "gap_end_miles": round(gap_end, 2),
                    "gap_length_miles": round(gap_end - cur_mile, 2),
                    "max_range_miles": max_range_miles,
                },
            )

        miles_to_buy = max(0.0, max_range_miles - fuel)
        if miles_to_buy > _EPSILON_MILES:
            stops.append(
                _build_stop(
                    sequence=len(stops) + 1,
                    candidate=stations[idx],
                    miles_to_buy=miles_to_buy,
                    fuel_on_arrival=fuel,
                    mpg_dec=mpg_dec,
                )
            )
            fuel += miles_to_buy

        dist_to_next = miles[best_next_idx] - cur_mile
        fuel = max(0.0, fuel - dist_to_next)
        idx = best_next_idx

    en_route_fuel_cost = sum((s.cost for s in stops), Decimal("0.00"))
    total_fuel_cost = initial_fuel_cost + en_route_fuel_cost
    total_gallons_purchased = sum(s.gallons_purchased for s in stops)
    avg_price = (
        (total_fuel_cost / Decimal(f"{total_gallons_consumed:.6f}")).quantize(
            _MILLI, rounding=ROUND_HALF_UP
        )
        if total_gallons_consumed > 0.0
        else None
    )

    return FuelPlan(
        stops=tuple(stops),
        total_distance_miles=total_distance_miles,
        vehicle_max_range_miles=max_range_miles,
        vehicle_mpg=mpg,
        initial_fuel_percent=round(initial_fuel_fraction * 100.0, 4),
        initial_fuel_gallons=round(initial_fuel_gallons, 4),
        total_gallons_consumed=round(total_gallons_consumed, 4),
        total_gallons_purchased=round(total_gallons_purchased, 4),
        initial_fuel_cost=initial_fuel_cost,
        en_route_fuel_cost=en_route_fuel_cost,
        total_fuel_cost=total_fuel_cost,
        average_price_per_gallon=avg_price,
        fuel_on_arrival_at_finish_miles=round(fuel_at_finish, 4),
    )


def _build_stop(
    *,
    sequence: int,
    candidate: CorridorStation,
    miles_to_buy: float,
    fuel_on_arrival: float,
    mpg_dec: Decimal,
) -> FuelStopPlan:
    gallons_dec = Decimal(f"{miles_to_buy:.6f}") / mpg_dec
    cost = (gallons_dec * candidate.station.retail_price).quantize(_CENT, rounding=ROUND_HALF_UP)
    return FuelStopPlan(
        sequence=sequence,
        station=candidate.station,
        mile_marker=round(candidate.mile_marker, 2),
        distance_from_route_miles=round(candidate.detour_miles, 2),
        price_per_gallon=candidate.station.retail_price,
        gallons_purchased=round(float(gallons_dec), 4),
        cost=cost,
        fuel_on_arrival_miles=round(fuel_on_arrival, 2),
        fuel_after_refuel_miles=round(fuel_on_arrival + miles_to_buy, 2),
    )
