# Pitstop — USA Fuel-Optimal Route Planner API

A high-performance, pure-JSON **async Django 6.1 + Django Ninja** API (served over **Uvicorn ASGI**) that computes driving routes between any two USA locations along with **globally cost-optimal fuel stops**, GeoJSON map data, and exact fuel spend.

---

## Highlights

- **Latest Stable Django (`6.1.4`) + First-Class Async Django Ninja (`1.8.0`)** over **Uvicorn ASGI**.
- **Minimal External API Calls**: Typically **1 external HTTP call** per cold route request (OSRM only) and **0** on cache hits—zero API keys required out of the box, with optional **OpenRouteService** support via `ORS_API_KEY`.
- **Fast Internal Compute**: ~4–24 ms across 6,626 US fuel stations (even on a 2,810-mile coast-to-coast trip) using an in-memory **3D ECEF `scipy.spatial.cKDTree`** and an **$O(N \log N)$ exact optimal refueling algorithm**.
- **Pure-API Map Output**: Returns RFC 7946 GeoJSON `FeatureCollection` (route `LineString` + start, finish, and fuel-stop `Point` markers), bounding box, Google `encoded_polyline`, and a stateless `geojson.io` `map_preview_url`—no HTML templates or frontend code.
- **Exhaustive Test Suite**: 168 automated unit, async integration, error-path, and **100-trial exact DP-oracle optimality** tests.

---

## Quickstart

### Prerequisites
- Python **3.13**
- [`uv`](https://docs.astral.sh/uv/) package manager

### Run in 3 Steps

```bash
# 1. Install dependencies into .venv
uv sync --python 3.13

# 2. Apply migrations and load US places + US fuel stations (~2 seconds total)
uv run python manage.py migrate
uv run python manage.py load_us_places
uv run python manage.py load_fuel_prices

# 3. Start the async ASGI server
uv run uvicorn config.asgi:application --reload
```

> **Fast Reload Shortcut**: After `migrate`, you can also load the pre-geocoded fuel snapshot directly in ~0.2s via `uv run python manage.py load_fuel_prices --from-geocoded` (note: `load_us_places` is still recommended so `"City, ST"` and ZIP lookups use 0 external calls).

Interactive OpenAPI 3.1 docs (Swagger UI) are automatically served at:
- `http://127.0.0.1:8000/api/docs`

---

## API Reference

### 1. Health Check
```bash
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool
```

### 2. Plan Fuel-Optimal Route (`POST /api/v1/route/` or `GET /api/v1/route/`)

Supported location formats for `start` and `finish`:
- `"City, ST"` or `"City, State"` (e.g., `"Austin, TX"`, `"New York, New York"`) → **0 external geocoding calls**
- 5-digit US ZIP or ZIP+4 (e.g., `"78701"`, `"78701-1234"`) → **0 external geocoding calls**
- Coordinates object `{"lat": 30.2672, "lon": -97.7431}` or string `"30.2672, -97.7431"` → **0 external geocoding calls**
- Full US street addresses (e.g., `"1600 Pennsylvania Ave NW, Washington, DC"`) → concurrent cached Photon lookup

#### Example Requests

```bash
# POST with US city names (1 external API call cold, 0 warm)
curl -s -X POST http://127.0.0.1:8000/api/v1/route/ \
  -H "Content-Type: application/json" \
  -d '{"start": "Austin, TX", "finish": "Dallas, TX"}' | python3 -m json.tool

# POST with explicit coordinates and custom corridor width
curl -s -X POST http://127.0.0.1:8000/api/v1/route/ \
  -H "Content-Type: application/json" \
  -d '{
    "start": {"lat": 40.7128, "lon": -74.0060},
    "finish": {"lat": 34.0522, "lon": -118.2437},
    "corridor_miles": 10.0
  }' | python3 -m json.tool

# GET query-parameter convenience endpoint
curl -s "http://127.0.0.1:8000/api/v1/route/?start=Chicago,%20IL&finish=New%20York,%20NY" \
  | python3 -m json.tool
```

#### Response Shape (`200 OK`)

```json
{
  "route": {
    "start": { "query": "Austin, TX", "label": "Austin, TX", "latitude": 30.298622, "longitude": -97.754134 },
    "finish": { "query": "Dallas, TX", "label": "Dallas, TX", "latitude": 32.793333, "longitude": -96.766513 },
    "total_distance_miles": 196.0,
    "estimated_duration_minutes": 182.4,
    "bounds": [-97.754134, 30.298622, -96.766513, 32.793333],
    "encoded_polyline": "...",
    "map_preview_url": "https://geojson.io/#data=data:application/json,...",
    "geojson": {
      "type": "FeatureCollection",
      "features": [
        { "type": "Feature", "properties": { "kind": "route" }, "geometry": { "type": "LineString", "coordinates": ["..."] } },
        { "type": "Feature", "properties": { "kind": "start" }, "geometry": { "type": "Point", "coordinates": [-97.754134, 30.298622] } },
        { "type": "Feature", "properties": { "kind": "finish" }, "geometry": { "type": "Point", "coordinates": [-96.766513, 32.793333] } },
        { "type": "Feature", "properties": { "kind": "fuel_stop", "sequence": 1 }, "geometry": { "type": "Point", "coordinates": ["..."] } }
      ]
    }
  },
  "fuel_stops": [
    {
      "sequence": 1,
      "opis_id": 44,
      "name": "CIRCLE K #2612042",
      "address": "I-35, EXIT 271",
      "city": "Jarrell",
      "state": "TX",
      "latitude": 30.8241,
      "longitude": -97.6039,
      "mile_marker": 18.4,
      "distance_from_route_miles": 0.8,
      "price_per_gallon": "2.919",
      "gallons_purchased": 17.1,
      "cost": "49.91",
      "fuel_on_arrival_miles": 6.6,
      "fuel_after_refuel_miles": 177.6
    }
  ],
  "summary": {
    "vehicle_max_range_miles": 500.0,
    "vehicle_mpg": 10.0,
    "initial_fuel_percent": 5.0,
    "initial_fuel_gallons": 2.5,
    "total_stops": 3,
    "total_gallons_consumed": 19.6,
    "total_gallons_purchased": 17.1,
    "total_fuel_cost": "47.81",
    "average_price_per_gallon": "2.796",
    "external_api_calls": 1,
    "compute_time_ms": 5.76,
    "cached": false
  }
}
```

#### Structured Error Status Codes

| Status | `error` Code | Cause |
|---|---|---|
| `400` | `invalid_location` | Empty/malformed input, unknown ZIP code, or unresolvable address |
| `400` | `non_us_location` | Input resolved or detected outside the USA (e.g., `"Toronto, ON"`, `"London, UK"`) |
| `422` | `unroutable` | Valid US locations with no drivable route (e.g., `"Honolulu, HI"` → `"Los Angeles, CA"`) |
| `422` | `insufficient_fuel_coverage` | Unbridgeable station gap exceeding the 25-mile start range or 500-mile max range |
| `422` | *(Pydantic validation)* | Missing required JSON fields or out-of-range parameters |
| `502` | `upstream_service_error` | Upstream OSRM / ORS / Photon timeout or HTTP failure |

---

## Vehicle & Fueling Invariants

Every route computation strictly enforces and exposes these documented invariants:

- **Maximum Vehicle Range**: `500.0` miles (`50.0`-gallon tank at `10.0` MPG).
- **5% Initial Fuel Invariant**: The vehicle starts at mile `0` with **5% of a full tank = `2.5` gallons = `25.0` miles of range**.
  - *Why*: Allows driving from any US start location to the nearest cost-optimal fuel station within `25.0` miles along the corridor without assuming a fuel station exists at the exact start coordinate.
  - *Short trips (`<= 25.0` miles)*: Finish entirely on initial fuel with `0` stops, `total_gallons_purchased = 0.0`, and `total_fuel_cost = "0.00"`.
- **Arrival Fuel Target**: `0.0` miles remaining at the destination so total spend is strictly minimal (no unnecessary surplus fuel bought).
- **Exact Financial Accounting**: Every stop cost is computed in `Decimal` (`ROUND_HALF_UP`), and `summary.total_fuel_cost` always equals the exact penny sum of `fuel_stops[*].cost`. The summary exposes `initial_fuel_gallons` (`2.5`), `total_gallons_consumed` (`distance / 10`), and `total_gallons_purchased` (`max(0, (distance - 25) / 10)`).

---

## Architecture, Design Decisions & Performance Optimizations

A complete technical design document lives in [architecture.md](architecture.md). Below are the key engineering decisions and why each exists:

### 1. Why Django 6.1 + Async Django Ninja over Uvicorn ASGI?
- **True End-to-End Non-Blocking Async**: Route planning is I/O-bound on external routing calls. Endpoints are native `async def` Django Ninja handlers running on Uvicorn ASGI, using `httpx.AsyncClient`, concurrent `asyncio.gather` for start/finish location resolution (halving worst-case street-address geocoding latency), and Django 6.1's native async ORM (`afirst()`) and async cache (`aget()`/`aset()`).
- **Compiled Validation & Serialization**: Pydantic v2 (`pydantic-core` in Rust) validates and serializes large GeoJSON responses much faster than pure-Python DRF serializers.
- **Zero-Boilerplate OpenAPI 3.1**: Type-annotated schemas double as `/api/docs` documentation with no HTML browsable-API overhead.

### 2. Why Offline Fuel Geocoding + Bundled `USPlace` Table?
Profiling `fuel-prices-for-be-assessment.csv` (8,151 rows) revealed four critical data realities:
1. **No `lat`/`lon` columns**—only text `Address`, `City`, `State`.
2. **99.9% highway/interstate exit addresses** (e.g., `"I-44, EXIT 283 & US-69"`), which street-level batch geocoders fail to match.
3. **620 Canadian rows** across 9 provinces (`AB, BC, MB, NB, NS, ON, QC, SK, YT`) mixed into the file.
4. **905 duplicate OPIS Truckstop IDs** (e.g., `OPIS 20` listed twice with variant names) and trailing whitespace in `City`.

To satisfy both the **speed** and **1–3 API call** requirements:
- `data/us-places.csv` merges the public **US Census 2024 National Places Gazetteer** (39,385 US city/town centroids) and **GeoNames US Postal Codes** (40,977 US ZIP codes).
- `manage.py load_fuel_prices` strips whitespace, filters strictly to the 50 US states + DC (dropping the 620 Canadian rows), deduplicates by `OPIS Truckstop ID` keeping the **minimum retail price** (deterministic tie-break on fuller station name), and geocodes **100% (6,626 / 6,626)** of US stations offline with **0 network calls** (using normalized abbreviations like `Mt.` → `Mount` and a spaceless `compact_name` index matching `"De Forest"` ↔ `"DeForest"`).
- At API request time, the same `USPlace` table resolves `"City, ST"` and 5-digit ZIP inputs locally in **< 1 ms with 0 HTTP calls**, keeping normal requests to **1 external call total** (OSRM only). Full street addresses fall back cleanly to cached Photon lookups.

### 3. Why 3D ECEF `scipy.spatial.cKDTree` + Polyline Resampling?
External routing APIs (OSRM/ORS) know nothing about the 6,626 stations in the CSV. Calling a routing API per station would take hundreds of calls, while brute-forcing 20,000 route vertices × 6,626 stations in Python takes tens of seconds.
- At startup (lazily on first request), all 6,626 `FuelStation` rows are projected onto a 3D Earth-Centered Earth-Fixed (ECEF) sphere ($R_\oplus = 3958.756$ mi) inside a C-compiled `scipy.spatial.cKDTree`.
- Converting spherical arc radius to exact 3D Euclidean chord distance ($2R\sin(\text{arc}/2R)$) makes Euclidean `cKDTree` queries **mathematically identical to exact Haversine** with zero latitude/Mercator distortion.
- The OSRM polyline is resampled every `2.0` miles (~1,400 points coast-to-coast) with cumulative road mile markers scaled to OSRM's authoritative road distance, then queried in a single batch `query_ball_point` call in **~2–5 ms**.

### 4. Why Adaptive Corridor Widening?
The CSV has uneven regional density (e.g., Texas has 790 rows while California has only 16). Using a permanently wide 50-mile corridor would pull in distant off-highway stations on dense corridors, while a rigid 10-mile corridor could leave sparse Western stretches unsolvable.
- `find_corridor_with_adaptive_widening` queries the tight default corridor (`10` mi) first, then checks for uncovered gaps violating the `25`-mile initial range or `500`-mile tank range—widening (`25` → `50` mi) **only across uncovered gap intervals**.

### 5. Exact Minimum-Cost Refueling Algorithm (`FuelOptimizer`)
- Uses the **Khuller–Malekian–Mestre greedy lookahead algorithm** with $O(N)$ monotonic stacks for next-cheaper-station lookup, running in **$O(N \log N)$ (< 1 ms)**.
- Collapses duplicate same-mile candidates to the dominant cheapest station, coasts with 0 purchase when current fuel reaches an equal-or-cheaper station, buys just enough to reach any strictly cheaper station within 500 miles, and fills to capacity only when no cheaper station lies within 500 miles (driving to the cheapest reachable station ahead).
- Proven globally optimal in `routing/tests/test_fuel_optimizer.py` against an independent **exact dynamic programming (DP) oracle across 100 randomized routes**.

### 6. Two-Level Async Caching & Zero-Copy Cache Hits
- **Level 1 (`CachedRoutingProvider`)**: Caches OSRM/ORS responses keyed by 5-decimal `(start_lat, start_lon) -> (finish_lat, finish_lon)`, so querying `"Austin, TX"` followed by `{lat, lon}` for Austin reuses the cached route with **0 external calls**. Identical start/finish pairs short-circuit immediately with 0 calls. Upstream errors are never cached.
- **Level 2 (`RoutePlanner`)**: Caches the assembled route plan response keyed by normalized request parameters. Cache hits construct a shallow top-level + `summary` copy instead of deep-copying tens of thousands of GeoJSON vertices, cutting coast-to-coast warm latency by **~9x–21x** (down to 0.9–6.2 ms).

---

## Live Benchmarks

Measured via `uv run python manage.py benchmark_routes` against live public OSRM and all 6,626 geocoded US stations:

| Category | Route | Distance | Stops | Total Cost | Cold Total | Internal Compute | Warm Cache | External Calls (Cold/Warm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Short (`<= 25 mi`) | Austin, TX → Round Rock, TX | 19.8 mi | 0 | $0.00 | 799.1 ms | **3.75 ms** | **1.23 ms** | 1 / 0 |
| Regional (`< 500 mi`) | Austin, TX → Dallas, TX | 196.0 mi | 3 | $47.81 | 1122.2 ms | **5.76 ms** | **0.86 ms** | 1 / 0 |
| Interstate (`~800 mi`) | Chicago, IL → New York, NY | 795.5 mi | 3 | $233.62 | 2478.7 ms | **14.87 ms** | **2.42 ms** | 1 / 0 |
| Coast-to-Coast (`~2800 mi`) | New York, NY → Los Angeles, CA | 2810.5 mi | 17 | $844.78 | 4656.7 ms | **23.86 ms** | **6.21 ms** | 1 / 0 |

*(Cold latency is >99% upstream public OSRM network round-trip; internal spatial search + optimization stays under 25 ms even across 2,810 miles.)*

---

## Configuration

Copy `.env.example` to `.env` to customize settings:

| Variable | Default | Description |
|---|---|---|
| `ROUTING_PROVIDER` | `osrm` | Routing backend: `osrm` (free, no key) or `ors` (OpenRouteService) |
| `OSRM_BASE_URL` | `https://router.project-osrm.org` | OSRM base URL (point to self-hosted OSRM for lowest cold latency) |
| `ORS_API_KEY` | *(empty)* | Required only when `ROUTING_PROVIDER=ors` |
| `PHOTON_BASE_URL` | `https://photon.komoot.io` | Fallback geocoder for full street addresses |
| `DEFAULT_CORRIDOR_MILES` | `10.0` | Default off-route corridor radius in miles |
| `HTTP_TIMEOUT_SECONDS` | `10.0` | Upstream HTTP request timeout |
| `ROUTE_CACHE_TTL_SECONDS` | `3600` | Async route & response cache TTL |

---

## Testing & Verification

```bash
# Lint & static analysis
uv run ruff check .

# Django system checks
uv run python manage.py check

# Full test suite (168 unit, async integration, error-path, and DP-oracle tests)
uv run pytest -v

# Live end-to-end benchmark & invariant check
uv run python manage.py benchmark_routes
```
