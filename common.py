"""
Shared helpers for the London Polymarket weather simulator.

Market facts (checked on polymarket.com, Nov 2026):
  - "Highest temperature in London on <date>?" resolves on Wunderground's
    Daily Observations table for London City Airport (EGLC), whole degrees C,
    London local day. Buckets are 1 C wide with "X or below" / "Y or higher" tails.
"""
from __future__ import annotations

import csv
import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

LONDON = ZoneInfo("Europe/London")
EGLC_LAT, EGLC_LON = 51.5053, 0.0553

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
OM_FORECAST = "https://api.open-meteo.com/v1/forecast"
OM_ENSEMBLE = "https://ensemble-api.open-meteo.com/v1/ensemble"
OM_PREVIOUS = "https://previous-runs-api.open-meteo.com/v1/forecast"
AWC_METAR = "https://aviationweather.gov/api/data/metar"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

DET_MODELS = ["ecmwf_ifs025", "ecmwf_aifs025", "gfs_seamless", "icon_seamless",
              "ukmo_seamless", "meteofrance_seamless", "knmi_seamless", "gem_seamless"]
ENS_MODELS = ["ecmwf_ifs025", "gfs025", "icon_seamless"]

# Station ring around London City (EGLC): official airport METAR sites in every
# direction, 20-110 km out, so whichever way the wind blows there are stations
# upwind. Used by the spatial layer (offsets, upwind innovation, nowcast).
RING = {
    "EGKB": "Biggin Hill (S, 20 km)",   "EGLL": "Heathrow (W, 30 km)",
    "EGWU": "Northolt (WNW, 30 km)",    "EGTO": "Rochester (ESE, 40 km)",
    "EGKK": "Gatwick (SSW, 40 km)",     "EGSS": "Stansted (N, 45 km)",
    "EGGW": "Luton (NW, 45 km)",        "EGMC": "Southend (E, 50 km)",
    "EGLF": "Farnborough (WSW, 55 km)", "EGVO": "Odiham (WSW, 65 km)",
    "EGKA": "Shoreham (SSW, 75 km)",    "EGSC": "Cambridge (N, 80 km)",
    "EGTK": "Oxford (WNW, 85 km)",      "EGMH": "Manston (E, 100 km)",
    "EGUN": "Mildenhall (NNE, 100 km)", "EGUW": "Wattisham (NE, 110 km)",
}

# Traders whose weather trades we log, to copy-test and to learn their triggers.
WATCH_WALLETS = {
    "0xeb1b3ef2729ab7be83e1337ec81f24467c7f87c0": "weather_bot_44_cities",
}

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "london-weather-sim/1.0 (research, paper trading only)"


def get_json(url: str, params=None, retries: int = 4, timeout: int = 30):
    last = None
    for i in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # network blips are normal over a week
            last = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


def post_json(url: str, body, retries: int = 4, timeout: int = 30):
    last = None
    for i in range(retries):
        try:
            r = SESSION.post(url, json=body, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"POST {url} failed: {last}")


def data_trades(params: dict) -> tuple[list[dict], str | None]:
    """Data API v2 /v2/trades (v1 /trades was retired 2 Nov 2026).
    Returns rows normalised to the field names the rest of the code uses."""
    res = get_json(f"{DATA_API}/v2/trades", params) or {}
    rows = res.get("data") or []
    out = []
    for t in rows:
        out.append({
            "proxyWallet": t.get("proxy_wallet"), "side": t.get("side"),
            "asset": t.get("token_id"), "conditionId": t.get("condition_id"),
            "size": t.get("size"), "price": t.get("price"),
            "timestamp": t.get("timestamp"), "title": t.get("title"),
            "slug": t.get("slug"), "eventSlug": t.get("event_slug"),
            "outcome": t.get("outcome"), "outcomeIndex": t.get("outcome_index"),
            "transactionHash": t.get("transaction_hash"), "name": t.get("name"),
        })
    nxt = (res.get("pagination") or {}).get("next_cursor")
    return out, nxt


def london_slug(d: date) -> str:
    month = d.strftime("%B").lower()
    return f"highest-temperature-in-london-on-{month}-{d.day}-{d.year}"


def parse_bucket(title: str) -> tuple[float, float]:
    """'17°C' -> (17,17); '13°C or below' -> (-inf,13); '23°C or higher' -> (23,inf)."""
    t = (title or "").lower().replace("º", "°")
    rng = re.search(r"(-?\d+)\s*[-–]\s*(-?\d+)", t)
    if rng:
        return float(rng.group(1)), float(rng.group(2))
    nums = [int(x) for x in re.findall(r"-?\d+", t)]
    if not nums:
        raise ValueError(f"cannot parse bucket {title!r}")
    if "below" in t or "lower" in t or "under" in t:
        return float("-inf"), float(nums[0])
    if "higher" in t or "above" in t or "over" in t:
        return float(nums[0]), float("inf")
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return float(nums[0]), float(nums[0])


def load_event(d: date) -> dict | None:
    """Return {'date', 'slug', 'markets': [{bucket, lo, hi, yes_token, no_token, ...}]}."""
    slug = london_slug(d)
    res = get_json(f"{GAMMA}/events", {"slug": slug})
    if not res:
        return None
    ev = res[0] if isinstance(res, list) else res
    out = []
    for m in ev.get("markets", []):
        title = m.get("groupItemTitle") or m.get("question", "")
        try:
            lo, hi = parse_bucket(title)
        except ValueError:
            continue
        toks = m.get("clobTokenIds")
        toks = json.loads(toks) if isinstance(toks, str) else (toks or [])
        outs = m.get("outcomes")
        outs = json.loads(outs) if isinstance(outs, str) else (outs or [])
        prices = m.get("outcomePrices")
        prices = json.loads(prices) if isinstance(prices, str) else (prices or [])
        yes_i = outs.index("Yes") if "Yes" in outs else 0
        no_i = 1 - yes_i
        out.append(dict(
            bucket=title, lo=lo, hi=hi,
            yes_token=toks[yes_i] if len(toks) > yes_i else None,
            no_token=toks[no_i] if len(toks) > no_i else None,
            condition_id=m.get("conditionId"),
            closed=bool(m.get("closed")),
            final_yes=float(prices[yes_i]) if len(prices) > yes_i else None,
            fees_enabled=m.get("feesEnabled"),
            start=m.get("startDate") or ev.get("startDate"),
            end=m.get("endDate") or ev.get("endDate"),
        ))
    out.sort(key=lambda r: (r["lo"], r["hi"]))
    return {"date": d.isoformat(), "slug": slug, "title": ev.get("title"),
            "markets": out}


class CsvLog:
    """Append-only CSV writer, one file per day, header written once."""

    def __init__(self, name: str, fields: list[str]):
        self.name, self.fields = name, fields

    def write(self, rows: list[dict]):
        if not rows:
            return
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        f = DATA / "live" / self.name / f"{day}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
