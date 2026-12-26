"""Benchmark cold/warm latency, API calls, and fuel invariants on live US routes."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal

from django.core.cache import cache
from django.core.management.base import BaseCommand, CommandError

from routing.models import FuelStation, USPlace
from routing.services.route_planner import RoutePlanner
from routing.services.routing_providers import aclose_shared_http_client
from routing.services.spatial_index import aget_station_index, reset_station_index

BENCHMARK_ROUTES: tuple[tuple[str, str, str], ...] = (
    ("Short (~20 mi)", "Austin, TX", "Round Rock, TX"),
    ("Regional (<500 mi)", "Austin, TX", "Dallas, TX"),
    ("West Coast (<500 mi)", "San Francisco, CA", "Los Angeles, CA"),
    ("Interstate (~800 mi)", "Chicago, IL", "New York, NY"),
    ("Coast-to-Coast (E->W)", "New York, NY", "Los Angeles, CA"),
    ("Coast-to-Coast (W->E)", "Los Angeles, CA", "New York, NY"),
)


async def _run_benchmarks() -> list[dict]:
    # Pre-warm spatial index once (just like a running ASGI worker after startup).
    reset_station_index()
    await aget_station_index()
    planner = RoutePlanner()
    rows: list[dict] = []

    try:
        for label, start, finish in BENCHMARK_ROUTES:
            cache.clear()

            t_cold = time.perf_counter()
            cold = await planner.plan_route(start=start, finish=finish)
            cold_total_ms = (time.perf_counter() - t_cold) * 1000.0

            t_warm = time.perf_counter()
            warm = await planner.plan_route(start=start, finish=finish)
            warm_total_ms = (time.perf_counter() - t_warm) * 1000.0

            _verify_invariants(cold, warm, label)

            summary = cold["summary"]
            rows.append(
                {
                    "label": label,
                    "pair": f"{start} -> {finish}",
                    "miles": cold["route"]["total_distance_miles"],
                    "stops": summary["total_stops"],
                    "cost": summary["total_fuel_cost"],
                    "cold_ms": cold_total_ms,
                    "compute_ms": summary["compute_time_ms"],
                    "warm_ms": warm_total_ms,
                    "cold_calls": summary["external_api_calls"],
                    "warm_calls": warm["summary"]["external_api_calls"],
                }
            )
    finally:
        await aclose_shared_http_client()

    return rows


def _verify_invariants(cold: dict, warm: dict, label: str) -> None:
    summary = cold["summary"]
    stops = cold["fuel_stops"]
    total_miles = cold["route"]["total_distance_miles"]

    if summary["external_api_calls"] > 1:
        raise CommandError(
            f"[{label}] Expected <= 1 cold external call, got {summary['external_api_calls']}"
        )
    if warm["summary"]["external_api_calls"] != 0:
        raise CommandError(
            f"[{label}] Expected 0 warm external calls, got {warm['summary']['external_api_calls']}"
        )

    summed_en_route = sum((Decimal(s["cost"]) for s in stops), Decimal("0.00"))
    if summed_en_route != Decimal(summary["en_route_fuel_cost"]):
        raise CommandError(
            f"[{label}] En-route cost mismatch: sum(stops)={summed_en_route} "
            f"!= {summary['en_route_fuel_cost']}"
        )
    expected_total = Decimal(summary["initial_fuel_cost"]) + summed_en_route
    if expected_total != Decimal(summary["total_fuel_cost"]):
        raise CommandError(
            f"[{label}] Total cost mismatch: initial+en_route={expected_total} "
            f"!= total={summary['total_fuel_cost']}"
        )

    if total_miles <= 500.0:
        if stops:
            raise CommandError(f"[{label}] Expected 0 stops for <= 500 mi trip, got {len(stops)}")
    else:
        if not stops or stops[0]["mile_marker"] > 500.5:
            raise CommandError(f"[{label}] First stop violates 500-mile full-tank starting range.")
        prev = 0.0
        for s in stops:
            if s["mile_marker"] - prev > 500.5:
                raise CommandError(f"[{label}] Leg exceeded 500 mi max range.")
            prev = s["mile_marker"]
        if total_miles - prev > 500.5:
            raise CommandError(f"[{label}] Final leg exceeded 500 mi max range.")


class Command(BaseCommand):
    help = "Benchmark live OSRM cold/warm latency, external API calls, and fuel invariants."

    def handle(self, *args, **options) -> None:
        if not USPlace.objects.exists() or not FuelStation.objects.exists():
            raise CommandError(
                "Database is not seeded. Run 'load_us_places' and 'load_fuel_prices' first."
            )

        rows = asyncio.run(_run_benchmarks())

        header = (
            f"{'Category':<24} {'Route':<36} {'Miles':>8} {'Stops':>5} "
            f"{'Cost':>9} {'Cold ms':>9} {'Calc ms':>8} {'Warm ms':>8} {'Calls':>5}"
        )
        self.stdout.write(header)
        self.stdout.write("-" * len(header))
        for r in rows:
            self.stdout.write(
                f"{r['label']:<24} {r['pair']:<36} {r['miles']:>8.1f} {r['stops']:>5d} "
                f"{'$' + r['cost']:>9} {r['cold_ms']:>9.1f} {r['compute_ms']:>8.2f} "
                f"{r['warm_ms']:>8.2f} {r['cold_calls']:>2d}/{r['warm_calls']:<2d}"
            )
        self.stdout.write(
            self.style.SUCCESS("All benchmark routes passed call-budget and fuel invariants!")
        )
