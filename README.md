# Pitstop — USA Fuel-Optimal Route Planner API

A high-performance, pure-JSON **async Django 6.1 + Django Ninja** API (served over **Uvicorn ASGI**) that computes driving routes between any two USA locations along with **globally cost-optimal fuel stops**, RFC 7946 GeoJSON map data, and exact fuel spend.

---

## Highlights

- **Latest Stable Django (`6.1.4`) + First-Class Async Django Ninja (`1.8.0`)** over **Uvicorn ASGI**.
- **Minimal External API Calls**: Typically **1 external HTTP call** per cold route request (OSRM only, zero API keys required) and **0** on cache hits, backed by a shared persistent keep-alive `httpx.AsyncClient` and a strict worst-case cap of **≤ 3 external calls** even for two uncached street addresses.
- **Fast Internal Compute**: ~5–61 ms end-to-end spatial search, optimization, and GeoJSON assembly across all 6,626 US fuel stations (even on a 2,810-mile coast-to-coast trip) using an in-memory **3D ECEF `scipy.spatial.cKDTree`** and an **$O(N \log N)$ exact optimal refueling algorithm**.
- **Pure-API Map Output**: Returns an RFC 7946 GeoJSON `FeatureCollection` (route `LineString` + start, finish, and fuel-stop `Point` markers) and bounding box—no HTML templates or frontend code.
- **Strict Offline USA Validation**: Uses offline US border polygons (CONUS, Alaska, Hawaii) to reject border-adjacent non-US coordinates (e.g., Toronto, Montreal, Vancouver, Tijuana, Monterrey, Nassau) with 0 external calls, and rejects non-US top-ranked Photon text results instead of falling back to US homonyms.
- **Exhaustive Test Suite**: 159 automated unit, async integration, error-path, and **200-trial exact DP-oracle optimality** tests.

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

> **Automatic Fallback & Fast Reload**: If `data/fuel-prices-for-be-assessment.csv` is absent, `manage.py load_fuel_prices` automatically falls back to the tracked pre-geocoded snapshot `data/fuel-prices-geocoded.csv` (also selectable explicitly via `--from-geocoded`). Running `load_us_places` is recommended so `"City, ST"` and ZIP lookups use 0 external calls.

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
  -d '{"start": "Chicago, IL", "finish": "New York, NY"}' | python3 -m json.tool

# POST with explicit coordinates and custom corridor width
curl -s -X POST http://127.0.0.1:8000/api/v1/route/ \
  -H "Content-Type: application/json" \
  -d '{
    "start": {"lat": 40.7128, "lon": -74.0060},
    "finish": {"lat": 34.0522, "lon": -118.2437},
    "corridor_miles": 10.0
  }' | python3 -m json.tool

# GET query-parameter convenience endpoint
curl -s "http://127.0.0.1:8000/api/v1/route/?start=Austin,%20TX&finish=Dallas,%20TX" \
  | python3 -m json.tool
```

#### Response Shape (`200 OK`)

```json
{
  "route": {
    "start": { "query": "Chicago, IL", "label": "Chicago, IL", "latitude": 41.837551, "longitude": -87.681844 },
    "finish": { "query": "New York, NY", "label": "New York, NY", "latitude": 40.663468, "longitude": -73.938697 },
    "total_distance_miles": 795.5,
    "estimated_duration_minutes": 756.2,
    "bounds": [-87.681844, 40.663468, -73.938697, 41.837551],
    "geojson": {
      "type": "FeatureCollection",
      "features": [
        { "type": "Feature", "properties": { "kind": "route" }, "geometry": { "type": "LineString", "coordinates": ["..."] } },
        { "type": "Feature", "properties": { "kind": "start" }, "geometry": { "type": "Point", "coordinates": [-87.681844, 41.837551] } },
        { "type": "Feature", "properties": { "kind": "finish" }, "geometry": { "type": "Point", "coordinates": [-73.938697, 40.663468] } },
        { "type": "Feature", "properties": { "kind": "fuel_stop", "sequence": 1 }, "geometry": { "type": "Point", "coordinates": ["..."] } }
      ]
    }
  },
  "fuel_stops": [
    {
      "sequence": 1,
      "opis_id": 123,
      "name": "LOVE'S TRAVEL STOP",
      "address": "I-80, EXIT 218",
      "city": "Hubbard",
      "state": "OH",
      "latitude": 41.1564,
      "longitude": -80.5692,
      "mile_marker": 392.0,
      "distance_from_route_miles": 1.4,
      "price_per_gallon": "2.899",
      "gallons_purchased": 29.55,
      "cost": "85.67",
      "fuel_on_arrival_miles": 108.0,
      "fuel_after_refuel_miles": 403.5
    }
  ],
  "summary": {
    "vehicle_max_range_miles": 500.0,
    "vehicle_mpg": 10.0,
    "initial_fuel_percent": 100.0,
    "initial_fuel_gallons": 50.0,
    "total_stops": 1,
    "total_gallons_consumed": 79.55,
    "total_gallons_purchased": 29.55,
    "initial_fuel_cost": "149.95",
    "en_route_fuel_cost": "85.67",
    "total_fuel_cost": "235.62",
    "average_price_per_gallon": "2.962",
    "external_api_calls": 1,
    "compute_time_ms": 12.4,
    "cached": false
  }
}
```

#### Structured Error Status Codes

| Status | `error` Code | Cause |
|---|---|---|
| `400` | `invalid_location` | Empty/malformed input, unknown ZIP code, or unresolvable address |
| `400` | `non_us_location` | Input resolved or detected outside the USA (e.g., `"Toronto, ON"`, `"Dublin, Ireland"`, `{lat: 43.65, lon: -79.38}`) |
| `422` | `unroutable` | Valid US locations with no drivable route (e.g., `"Honolulu, HI"` → `"Los Angeles, CA"`) |
| `422` | `insufficient_fuel_coverage` | Unbridgeable station gap exceeding the 500-mile tank range within the requested corridor |
| `422` | *(Pydantic validation)* | Missing required JSON fields or out-of-range parameters |
| `502` | `upstream_service_error` | Upstream OSRM or Photon timeout or HTTP failure |

---

## Vehicle & Fueling Invariants

Every route computation strictly enforces and exposes these documented invariants:

- **Maximum Vehicle Range**: `500.0` miles (`50.0`-gallon tank at `10.0` MPG).
- **Full-Tank Departure Invariant**: The vehicle starts at mile `0` with a full `500.0`-mile (`50.0`-gallon) tank.
  - *Single-tank trips (`<= 500.0` miles)*: Require **`0` en-route stops** (`fuel_stops = []`, `total_gallons_purchased = 0.0`, `en_route_fuel_cost = "0.00"`), while sparse Western origins (e.g., Los Angeles → New York, San Francisco → Los Angeles) work symmetrically without failing when no OPIS truck stop lies within 25 miles of downtown.
- **Complete Fuel-Cost Accounting**: Every gallon consumed (`total_distance_miles / 10.0`) is accounted for:
  - `initial_fuel_cost`: Values initial tank fuel burned (`min(total_distance_miles, 500.0) / 10.0` gal) at the first corridor station's retail price (when corridor coverage exists).
  - `en_route_fuel_cost`: Exact `Decimal` (`ROUND_HALF_UP`) penny sum of `fuel_stops[*].cost`.
  - `total_fuel_cost`: Exact sum `initial_fuel_cost + en_route_fuel_cost`.
- **Arrival Fuel Target**: `0.0` miles remaining at the destination on multi-stop trips so en-route spend is strictly minimal (no unnecessary surplus fuel bought).

---

## Architecture, Design Decisions & Performance Optimizations

### 1. Async Django 6.1 + Django Ninja over Uvicorn ASGI
- Endpoints are native `async def` Django Ninja handlers running on Uvicorn ASGI, using a shared persistent keep-alive `httpx.AsyncClient` (reusing TLS sessions across requests), concurrent `asyncio.gather` for start/finish location resolution, and Django 6.1's native async ORM (`afirst()`) and async cache (`aget()`/`aset()`).
- Pydantic v2 (`pydantic-core` in Rust) validates requests and serializes GeoJSON responses cleanly, while auto-generating OpenAPI 3.1 docs at `/api/docs`.

### 2. Offline Fuel Geocoding & Local `USPlace` Resolution
Profiling `data/fuel-prices-for-be-assessment.csv` (8,151 rows) revealed four data realities:
1. **No `lat`/`lon` columns**—only text `Address`, `City`, `State`.
2. **Highway/interstate exit addresses** (e.g., `"I-44, EXIT 283 & US-69"`), which street-level geocoders fail to match.
3. **620 Canadian rows** across 9 provinces (`AB, BC, MB, NB, NS, ON, QC, SK, YT`) mixed into the file.
4. **905 duplicate OPIS Truckstop IDs** and trailing whitespace in `City`.

To keep cold requests fast and within 1–3 external API calls:
- `data/us-places.csv` merges the **US Census 2024 National Places Gazetteer** (39,385 US city/town centroids) and **GeoNames US Postal Codes** (40,977 US ZIP codes).
- `manage.py load_fuel_prices` strips whitespace, filters strictly to the 50 US states + DC, deduplicates by `OPIS Truckstop ID` keeping the **minimum retail price** (deterministic tie-break on fuller station name), geocodes **100% (6,626 / 6,626)** of US stations offline with **0 network calls**, and invalidates the in-memory spatial index on reload.
- At request time, `USPlace` resolves `"City, ST"` and 5-digit ZIP inputs locally in **< 1 ms with 0 HTTP calls**, keeping normal cold requests to **1 external call total** (OSRM only). Full street addresses fall back to cached Photon lookups, and OSRM retries are capped at `0` whenever geocoding already used 2 external calls so total external HTTP calls never exceed 3.

### 3. Single-Pass 3D ECEF `scipy.spatial.cKDTree` Corridor Lookup
- On first request, all 6,626 `FuelStation` rows are projected onto a 3D Earth-Centered Earth-Fixed (ECEF) sphere ($R_\oplus = 3958.756$ mi) inside a C-compiled `scipy.spatial.cKDTree`.
- Converting spherical arc radius to exact 3D Euclidean chord distance ($2R\sin(\text{arc}/2R)$) makes Euclidean `cKDTree` queries **mathematically identical to exact Haversine** with zero latitude distortion.
- The OSRM polyline is resampled every `2.0` miles (~1,400 points coast-to-coast) with cumulative road mile markers scaled to OSRM's authoritative road distance, then queried in a single strict `corridor_miles` pass (`find_stations_along_route`) in **~2–5 ms**—never silently widening to uncosted off-route detours.

### 4. Exact Minimum-Cost Refueling Algorithm (`FuelOptimizer`)
- Uses the **Khuller–Malekian–Mestre greedy lookahead algorithm** with $O(N)$ monotonic stacks for next-cheaper-station lookup, running in **$O(N \log N)$ (< 1 ms)**.
- Proven globally optimal in `routing/tests/test_fuel_optimizer.py` against an independent **exact dynamic programming (DP) oracle across 200 randomized routes** (100 trials at 100% starting tank and 100 trials at 5% starting tank).

### 5. Single-Layer Coordinate-Keyed Async Response Cache
- `RoutePlanner` maintains a single async cache keyed on resolved 5-decimal `(start_lat, start_lon) -> (finish_lat, finish_lon)` + `corridor_miles` and vehicle parameters, so querying `"Austin, TX"` followed by `{lat, lon}` for Austin hits the same cached plan with **0 external calls**.
- Cache hits return a shallow copy of top-level metadata (`start`/`finish` labels and `summary`) without deep-copying large GeoJSON coordinate arrays. Identical start/finish pairs short-circuit immediately with 0 external calls, and upstream errors are never cached.

---

## Live Benchmarks

Measured via `uv run python manage.py benchmark_routes` against live public OSRM and all 6,626 geocoded US stations (`Calc ms` includes resampling, cKDTree corridor lookup, fuel optimization, and full RFC 7946 GeoJSON assembly):

| Category | Route | Distance | Stops | Total Cost | Cold Total | Internal Compute | Warm Cache | External Calls (Cold/Warm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Short (`~20 mi`) | Austin, TX → Round Rock, TX | 19.8 mi | 0 | $5.80 | 568.6 ms | **5.16 ms** | **5.30 ms** | 1 / 0 |
| Regional (`<500 mi`) | Austin, TX → Dallas, TX | 196.0 mi | 0 | $57.46 | 319.0 ms | **11.28 ms** | **5.15 ms** | 1 / 0 |
| West Coast (`<500 mi`) | San Francisco, CA → Los Angeles, CA | 429.8 mi | 0 | $0.00* | 342.8 ms | **18.50 ms** | **4.82 ms** | 1 / 0 |
| Interstate (`~800 mi`) | Chicago, IL → New York, NY | 795.5 mi | 2 | $259.18 | 380.9 ms | **56.54 ms** | **4.17 ms** | 1 / 0 |
| Coast-to-Coast (`E→W`) | New York, NY → Los Angeles, CA | 2810.5 mi | 15 | $853.60 | 451.3 ms | **60.77 ms** | **7.87 ms** | 1 / 0 |
| Coast-to-Coast (`W→E`) | Los Angeles, CA → New York, NY | 2810.7 mi | 15 | $871.66 | 283.5 ms | **54.51 ms** | **8.50 ms** | 1 / 0 |

*\*The OPIS dataset contains no truck stops along the I-5 corridor between San Francisco and Los Angeles (all 8 unique CA stations are in Southern California near I-8/I-10), so the 429.8-mile single-tank trip completes with 0 stops and `$0.00` corridor-priced fuel.*

---

## Configuration

Copy `.env.example` to `.env` to customize settings:

| Variable | Default | Description |
|---|---|---|
| `OSRM_BASE_URL` | `https://router.project-osrm.org` | OSRM base URL (point to self-hosted OSRM for lowest cold latency) |
| `PHOTON_BASE_URL` | `https://photon.komoot.io` | Fallback geocoder for full street addresses |
| `DEFAULT_CORRIDOR_MILES` | `10.0` | Strict off-route corridor radius in miles |
| `HTTP_TIMEOUT_SECONDS` | `10.0` | Upstream HTTP request timeout |
| `ROUTE_CACHE_TTL_SECONDS` | `3600` | Async route plan cache TTL |

---

## Testing & Verification

```bash
# Lint & static analysis
uv run ruff check .

# Django system checks
uv run python manage.py check

# Full test suite (159 unit, async integration, error-path, and DP-oracle tests)
uv run pytest -v

# Live end-to-end benchmark & invariant check
uv run python manage.py benchmark_routes
```
