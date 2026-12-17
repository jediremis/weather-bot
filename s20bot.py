"""
Strategy 20 signal bot (paper only - it never places a trade).

Rules (backtest Feb-Nov 2026: 482 bets, +$31,817 at $100 a bet, no losing month):
  * 20 cities (paused cities are skipped), checks at 09:00 and 11:00 local time
  * wet days only: yesterday's forecast for today shows daytime cloud >= 60% or >= 0.2 mm rain
  * YES on the forecast bucket or a warmer one, priced 10-30c,
    when the model is 16-30 points above the cost (price + 1c + fee)
  * never the same bucket twice in a day
Buying rule shown in each alert: buy now at +1c (cancel what does not fill), retry +1c every
minute for 10 minutes, then a +2c limit order for 1 hour, never above the max price.

  python s20bot.py --cron            one pass (GitHub Actions): scan cities due now, settle, daily summary
  python s20bot.py --now london      scan one city right now (test; ignores the clock, not logged as a check)
  python s20bot.py --selftest        rebuild recent training days live and compare (no messages)
  python s20bot.py --test-notify     send a test message
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import common as C
import signalbot as SB          # reuse: forecasts, airport readings, balloons, features, market, prices, notify

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "s20_models.json").read_text())
OUT = C.DATA / "s20"
OUT.mkdir(parents=True, exist_ok=True)
SIGNALS, SCANS, STATE, FILLS = OUT / "signals.csv", OUT / "scans.csv", OUT / "state.json", OUT / "fills.csv"
BUCKETS = OUT / "buckets.csv"          # every bucket looked at on wet days (to compare live with the backtest)
VILNIUS = ZoneInfo("Europe/Vilnius")
CHECKS = {"9am": (9.0, 10.5), "11am": (11.0, 12.5)}      # local-time windows for each check
PRICE_MIN, PRICE_MAX, GAP_MIN, GAP_MAX, STAKE = 0.10, 0.30, 0.16, 0.30, 100.0
WET_CLOUD, WET_RAIN = 60.0, 0.2
WX_MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"]
SUMMARY_AFTER = 21.0           # Vilnius time: daily summary on the first run after 21:00 (after the US West 11am checks)
log = SB.log
notify = SB.notify


BALLOON_DEADLINE = [float("inf")]      # stop trying the balloon server after this time (keeps runs short)


def fetch_sounding(wmo: str, when: datetime, verbose: bool = False):
    """Wyoming sounding. 400/404 = no sounding at that time (no retry); 503/timeouts = server busy (retry, backing off)."""
    params = {"datetime": when.strftime("%Y-%m-%d %H:%M:%S"), "id": wmo, "type": "TEXT:LIST"}
    for attempt, wait in enumerate((0, 4, 10, 20)):
        if time.time() + wait > BALLOON_DEADLINE[0]:
            return None
        time.sleep(wait)
        try:
            r = C.SESSION.get(SB.WYOMING_NEW, params=params, timeout=40, headers={"User-Agent": "Mozilla/5.0 weather-bot"})
        except Exception as exc:
            if verbose:
                log(f"   {wmo} {when:%d %H}Z try{attempt}: {type(exc).__name__}")
            continue
        rows = SB._parse_sounding(r.text) if r.status_code == 200 else None
        if verbose:
            log(f"   {wmo} {when:%d %H}Z try{attempt}: HTTP {r.status_code}, rows {len(rows) if rows else 0}")
        if rows:
            return rows
        if r.status_code in (400, 404) or (r.status_code == 200 and not rows):
            return None                      # no sounding for this time / station
    return None


SB.fetch_sounding = fetch_sounding


DATA_API = "https://data-api.polymarket.com/v2/prices-history"   # the old CLOB price history was retired (Dec 2026)


def price_series(token: str, start: int, end: int, bucket: int = 60) -> list[tuple[int, float]]:
    j = C.get_json(DATA_API, {"token_id": token, "start": start, "end": end, "bucket_seconds": bucket}, retries=2, timeout=20) or {}
    return [(int(r["timestamp"]), float(r["price"])) for r in (j.get("data") or []) if r.get("price") is not None]


def yes_price(token: str, verbose: bool = False) -> float | None:
    """Latest YES price (same series the backtest used), from the Data API v2."""
    now = int(time.time())
    try:
        r = C.SESSION.get(DATA_API, params={"token_id": token, "as_of": now}, timeout=20)
        rows = (r.json() or {}).get("data") or []
        if verbose:
            log(f"   as_of: HTTP {r.status_code}, body {r.text[:160]!r}")
        if rows and now - int(rows[-1]["timestamp"]) < 12 * 3600:
            return float(rows[-1]["price"])
    except Exception as exc:
        if verbose:
            log(f"   as_of: {type(exc).__name__} {exc}")
    try:
        pts = price_series(token, now - 6 * 3600, now + 60)
        if verbose:
            log(f"   window 6h: {len(pts)} points, last {pts[-1] if pts else None}")
        if pts:
            return pts[-1][1]
    except Exception as exc:
        if verbose:
            log(f"   window 6h: {type(exc).__name__} {exc}")
    try:                                     # last resort: a real last trade (side is empty when there was none)
        j = C.get_json(f"{C.CLOB}/last-trade-price", {"token_id": token}, retries=1, timeout=15) or {}
        if verbose:
            log(f"   last trade: {j}")
        if j.get("side") and j.get("price") not in (None, ""):
            return float(j["price"])
    except Exception:
        pass
    return None


SB.yes_price = yes_price


def parse_sounding(txt: str):
    """Wyoming TEXT:LIST table -> levels. Columns are found by name; wind speed is converted
    to m/s only when the header says knots (SKNT). The new Wyoming service already gives m/s."""
    up = txt.upper()
    if "<PRE>" not in up:
        return None
    pre = txt[up.find("<PRE>") + 5: up.find("</PRE>")]
    lines = pre.splitlines()
    head = next((ln for ln in lines if "PRES" in ln and "HGHT" in ln), None)
    names = head.split() if head else ["PRES", "HGHT", "TEMP", "DWPT", "RELH", "MIXR", "DRCT", "SKNT"]
    units = next((ln for ln in lines if ln.strip().startswith("hPa")), "")
    knots = "KNOT" in units.upper() or ("SKNT" in names and "M/S" not in units.upper())
    spd_name = next((n for n in ("SKNT", "SPED", "SPD") if n in names), names[7] if len(names) > 7 else "SKNT")
    idx = {n: i for i, n in enumerate(names)}
    rows, started = [], False
    for ln in lines:
        if ln.strip().startswith("hPa"):
            started = True
            continue
        if not started or ln.startswith("---") or len(ln) < 50:
            continue

        def col(name):
            i = idx.get(name)
            if i is None:
                return np.nan
            try:
                return float(ln[i * 7:(i + 1) * 7].strip())
            except ValueError:
                return np.nan
        p, z, t, td, drct, spd = col("PRES"), col("HGHT"), col("TEMP"), col("DWPT"), col("DRCT"), col(spd_name)
        rows.append(dict(surface=not rows, p=p, z=z, t=t,
                         dpd=(t - td) if not (math.isnan(t) or math.isnan(td)) else np.nan,
                         wdir=drct, wspd=(spd * 0.5144 if knots else spd) if not math.isnan(spd) else np.nan))
    return rows if len(rows) >= 5 else None


SB._parse_sounding = parse_sounding


def cost_of(price: float) -> float:
    return price + 0.05 * price * (1 - price)


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---------------------------------------------------------------- daily model (cached per city and day)
def wet_check(m: dict, day: date) -> dict:
    """Yesterday's runs for today, 09-17 local: mean cloud cover and rain, averaged over 3 models."""
    cloud, rain = [], []
    for model in WX_MODELS:
        try:
            res = C.get_json(C.OM_PREVIOUS, {
                "latitude": m["lat"], "longitude": m["lon"], "models": model, "timezone": m["tz"],
                "hourly": "cloud_cover_previous_day1,precipitation_previous_day1",
                "start_date": day.isoformat(), "end_date": day.isoformat()}, retries=2, timeout=30)
        except Exception as exc:
            log(f"{m['name']} wet {model}: {exc}")
            continue
        h = pd.DataFrame((res or {}).get("hourly", {}))
        if h.empty:
            continue
        h["hr"] = pd.to_datetime(h["time"]).dt.hour
        d = h[(h.hr >= 9) & (h.hr <= 17)]
        cc = [c for c in d.columns if c.startswith("cloud_cover")]
        pc = [c for c in d.columns if c.startswith("precipitation")]
        if cc and d[cc[0]].notna().any():
            cloud.append(float(d[cc[0]].mean()))
        if pc and d[pc[0]].notna().any():
            rain.append(float(d[pc[0]].sum()))
    if not cloud and not rain:
        raise RuntimeError("no cloud/rain forecast")
    c = float(np.mean(cloud)) if cloud else float("nan")
    r = float(np.mean(rain)) if rain else float("nan")
    return dict(cloud=round(c, 1), rain=round(r, 2), wet=bool((c >= WET_CLOUD) or (r >= WET_RAIN)))


def day_model(m: dict, day: date) -> dict:
    d0 = day - timedelta(days=22)
    lead1 = SB.lead1_daily(m, d0, day)
    if lead1.empty or pd.Timestamp(day) not in lead1.index:
        raise RuntimeError("no forecasts for today")
    truth = SB.daily_truth(m, SB.metar_obs(m, d0, day))
    BALLOON_DEADLINE[0] = time.time() + 45
    bal, bal_note = SB.balloon_features(m, day)
    BALLOON_DEADLINE[0] = float("inf")
    r = SB.features_for(m, day, lead1, truth, bal)
    p = m if bal else m["nob"]            # no balloon today -> the model trained without balloons
    x = np.array([r.get(f, np.nan) for f in p["features"]], dtype=float)
    x = np.where(np.isnan(x), np.array(p["median"]), x)
    mean_shift = float(np.array(p["coef"]) @ ((x - np.array(p["mean"])) / np.array(p["scale"])) + p["intercept"])
    y = np.array([r.get(f, np.nan) for f in p["sd_features"]], dtype=float)
    y = np.where(np.isnan(y), np.array(p["sd_median"]), y)
    spread = p["sd_k"] * math.exp(float(np.array(p["sd_coef"]) @ ((y - np.array(p["sd_mean"])) / np.array(p["sd_scale"])) + p["sd_intercept"]))
    wb = 2 if m["unit"] == "F" else 1
    out = dict(mu=float(r["mu"]), shift=mean_shift, spread=spread, centre=float(r["mu"]) + mean_shift,
               fcb=int(math.floor(round(r["mu"]) / wb)), balloon=bal_note,
               model="with balloon" if bal else "no-balloon backup")
    out.update(wet_check(m, day))
    return out


def bucket_prob(dm: dict, lo: float, hi: float) -> float:
    a = -1e9 if lo == -math.inf else lo - 0.5
    b = 1e9 if hi == math.inf else hi + 0.5
    return phi((b - dm["centre"]) / dm["spread"]) - phi((a - dm["centre"]) / dm["spread"])


def position(m: dict, dm: dict, lo: float, hi: float) -> str:
    wb = 2 if m["unit"] == "F" else 1
    blo = math.floor((-1e9 if lo == -math.inf else lo) / wb) - dm["fcb"]
    bhi = math.floor((1e9 if hi == math.inf else hi) / wb) - dm["fcb"]
    return "forecast" if blo <= 0 <= bhi else ("colder" if bhi < 0 else "warmer")


def max_price(p: float) -> float:
    """Highest price where the model is still GAP_MIN above the cost (price + fee)."""
    lo, hi = 0.0, 0.999
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p - cost_of(mid) >= GAP_MIN else (lo, mid)
    return math.floor(lo * 1000) / 1000


# ---------------------------------------------------------------- order book
def book_asks(token: str) -> list[tuple[float, float]]:
    try:
        b = C.post_json(f"{C.CLOB}/books", [{"token_id": token}], retries=2, timeout=20)
        asks = (b[0] if isinstance(b, list) and b else {}).get("asks") or []
        return sorted((float(a["price"]), float(a["size"])) for a in asks)
    except Exception:
        return []


def dollars_at(asks, limit: float) -> float:
    return round(sum(p * s for p, s in asks if p <= limit + 1e-9), 2)


# ---------------------------------------------------------------- one check of one city
def check_city(city: str, day: date, check: str, state: dict, test: bool = False) -> list[dict]:
    m = MODELS[city]
    key = f"{city}:{day.isoformat()}"
    dm = state.get("model", {}).get(key)
    if dm is None:
        dm = day_model(m, day)
        state.setdefault("model", {})[key] = dm
    unit = "°F" if m["unit"] == "F" else "°C"
    row = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), city=city, day=day.isoformat(), check=check,
               forecast=round(dm["mu"], 2), model_centre=round(dm["centre"], 2), spread=round(dm["spread"], 2),
               cloud=dm["cloud"], rain=dm["rain"], wet=dm["wet"], balloon=dm["balloon"], model=dm.get("model", ""), test=test, market_buckets="", closest="")
    signals = []
    if dm["wet"]:
        bought = set(state.get("bought", {}).get(key, []))
        mk = SB.market(m, day)
        row["market_buckets"] = len(mk)
        seen = []
        for b in mk:
            pos = position(m, dm, b["lo"], b["hi"])
            yp = SB.yes_price(b["yes_token"])
            p = bucket_prob(dm, b["lo"], b["hi"])
            gap = None if yp is None else p - cost_of(min(yp + 0.01, 0.999))
            why = ("colder bucket" if pos == "colder" else "already bought" if b["bucket"] in bought
                   else "no price" if yp is None else "price outside 10-30c" if not (PRICE_MIN <= yp < PRICE_MAX)
                   else "gap too small" if gap < GAP_MIN else "gap above 30" if gap >= GAP_MAX else "SIGNAL")
            seen.append(dict(time=row["time"], city=city, day=day.isoformat(), check=check, bucket=b["bucket"], position=pos,
                             price=None if yp is None else round(yp, 3), model_p=round(p, 4),
                             gap=None if gap is None else round(gap, 4), result=why, test=test))
            if why != "SIGNAL":
                continue
            asks = book_asks(b["yes_token"])
            mx = max_price(p)
            lim1, lim2 = min(round(yp + 0.01, 3), mx), min(round(yp + 0.02, 3), mx)
            sig = dict(row, bucket=b["bucket"], position=pos, price=round(yp, 3), model_p=round(p, 4), gap=round(gap, 4),
                       buy_1c=lim1, buy_2c=lim2, max_price=mx, avail_1c=dollars_at(asks, lim1), avail_2c=dollars_at(asks, lim2),
                       avail_max=dollars_at(asks, mx), best_ask=asks[0][0] if asks else "",
                       best_ask_usd=round(asks[0][0] * asks[0][1], 2) if asks else "", yes_token=b["yes_token"], condition_id=b["condition_id"], slug=b["slug"],
                       icao_in_rules=b["icao_in_rules"], settled="", won="", pnl="", fill_10min="", fill_2c_hour="")
            signals.append(sig)
            if not test:
                state.setdefault("bought", {}).setdefault(key, []).append(b["bucket"])
    if dm["wet"]:
        cand = [x for x in seen if x["position"] != "colder" and x["gap"] is not None]
        if cand:
            best = max(cand, key=lambda x: x["gap"] if PRICE_MIN <= (x["price"] or 0) < PRICE_MAX else x["gap"] - 1)
            row["closest"] = (f"{best['bucket']}: model {best['model_p']:.0%}, price {best['price'] * 100:.0f}c, "
                              f"gap {best['gap'] * 100:.0f} pts ({best['result']})")
        if not test and seen:
            pd.DataFrame(seen).to_csv(BUCKETS, mode="a", header=not BUCKETS.exists(), index=False)
    if not test:
        pd.DataFrame([row]).to_csv(SCANS, mode="a", header=not SCANS.exists(), index=False)
        if signals:
            pd.DataFrame(signals).to_csv(SIGNALS, mode="a", header=not SIGNALS.exists(), index=False)
    send = notify if not test else (lambda t, b: log(f"DRYRUN {t} | {b}"))
    for s in signals:
        c = lambda v: f"{v * 100:.1f}c" if v < 0.1 else f"{v * 100:.0f}c" if abs(v * 100 - round(v * 100)) < 0.05 else f"{v * 100:.1f}c"
        seller = "" if s["best_ask"] == "" else f"; cheapest seller now {c(s['best_ask'])} (${s['best_ask_usd']:.0f})"
        send(f"{'[TEST] ' if test else ''}BUY YES - {m['name']} {s['bucket']} ({day:%d %b}, {check} check)",
               f"Signal price {c(s['price'])}.\n"
               f"1) Buy now at {c(s['buy_1c'])} (+1c), cancel what does not fill; retry {c(s['buy_1c'])} every minute for 10 min.\n"
               f"2) Then limit order at {c(s['buy_2c'])} (+2c) for 1 hour. Never above {c(s['max_price'])}.\n"
               f"Model {s['model_p']:.0%} vs market {s['price']:.0%} (gap {s['gap'] * 100:.0f} pts). "
               f"Forecast {dm['mu']:.1f}{unit}, model centre {dm['centre']:.1f}{unit}. "
               f"Wet day: cloud {dm['cloud']:.0f}%, rain {dm['rain']:.1f} mm. Balloon: {dm['balloon']}.\n"
               f"Order book now: ${s['avail_1c']:.0f} at <= {c(s['buy_1c'])}, ${s['avail_2c']:.0f} at <= {c(s['buy_2c'])}"
               f"{seller}."
               f"{'' if s['icao_in_rules'] else ' CHECK THE STATION IN THE RULES!'}")
    log(f"{city} {day} {check}: wet={dm['wet']} (cloud {dm['cloud']}%, rain {dm['rain']}mm) "
        f"fc {dm['mu']:.1f} centre {dm['centre']:.1f} sd {dm['spread']:.2f} {dm['balloon']} -> {len(signals)} signal(s)")
    return signals


# ---------------------------------------------------------------- fill tracking (10 minutes after signals)
def track_fills(signals: list[dict], minutes: int = 10):
    todo = [s for s in signals if s["avail_1c"] < STAKE]
    best = {id(s): s["avail_1c"] for s in signals}
    last = {id(s): s["avail_1c"] for s in signals}
    for i in range(minutes):
        if not todo:
            break
        time.sleep(60)
        for s in todo:
            now = dollars_at(book_asks(s["yes_token"]), s["buy_1c"])
            best[id(s)] += max(0.0, now - last[id(s)])           # new sellers that appeared at <= +1c
            last[id(s)] = now
        todo = [s for s in todo if best[id(s)] < STAKE]
    rows = [dict(time=s["time"], city=s["city"], day=s["day"], bucket=s["bucket"], buy_1c=s["buy_1c"],
                 first=s["avail_1c"], within_10min=round(min(best[id(s)], STAKE * 10), 2)) for s in signals]
    if rows:
        pd.DataFrame(rows).to_csv(FILLS, mode="a", header=not FILLS.exists(), index=False)
        S = pd.read_csv(SIGNALS, dtype=str)
        for r in rows:
            k = (S.time == r["time"]) & (S.city == r["city"]) & (S.bucket == r["bucket"])
            S.loc[k, "fill_10min"] = f"{min(r['within_10min'], STAKE):.0f}"
        S.to_csv(SIGNALS, index=False)


# ---------------------------------------------------------------- settle
def settle():
    if not SIGNALS.exists():
        return
    S = pd.read_csv(SIGNALS, dtype=str)
    changed = False
    for i, s in S[S["settled"].fillna("") == ""].iterrows():
        if date.fromisoformat(s["day"]) >= datetime.now(ZoneInfo(MODELS[s["city"]]["tz"])).date():
            continue
        try:
            res = C.get_json(f"{C.GAMMA}/events", {"slug": s["slug"]})
            ev = res[0] if isinstance(res, list) else res
            mk = [x for x in ev.get("markets", []) if x.get("conditionId") == s["condition_id"]]
            if not mk or not mk[0].get("closed"):
                continue
            outs = mk[0]["outcomes"]; outs = json.loads(outs) if isinstance(outs, str) else outs
            prices = mk[0]["outcomePrices"]; prices = json.loads(prices) if isinstance(prices, str) else prices
            yes_won = float(prices[outs.index("Yes")]) > 0.5
            pay = cost_of(float(s["buy_1c"]))
            pnl = STAKE / pay - STAKE if yes_won else -STAKE
            # would the +2c order have filled in the hour after the 10-minute retries?
            t0 = int(datetime.fromisoformat(s["time"]).timestamp()) + 600
            try:
                h = price_series(s["yes_token"], t0, t0 + 3600)
            except Exception:
                h = []
            low = min((p for _, p in h), default=None)
            S.loc[i, ["settled", "won", "pnl", "fill_2c_hour"]] = [
                datetime.now(timezone.utc).isoformat(timespec="seconds"), "yes" if yes_won else "no", f"{pnl:.2f}",
                "" if low is None else ("yes" if low <= float(s["buy_2c"]) + 1e-9 else "no")]
            changed = True
            notify(f"{'WON' if yes_won else 'LOST'}: {MODELS[s['city']]['name']} YES {s['bucket']} ({s['day']})",
                   f"{'+' if yes_won else ''}{pnl:,.2f} on $100 at {float(s['buy_1c']) * 100:.1f}c (paper).")
        except Exception as exc:
            log(f"settle {s['city']} {s['day']}: {exc}")
    if changed:
        S.to_csv(SIGNALS, index=False)


# ---------------------------------------------------------------- daily summary
def summary(state: dict, force: bool = False):
    now_v = datetime.now(VILNIUS)
    tag = now_v.date().isoformat()
    if not force and (now_v.hour + now_v.minute / 60 < SUMMARY_AFTER or state.get("summary_sent") == tag):
        return
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    done = []
    if SCANS.exists():
        sc = pd.read_csv(SCANS)
        sc = sc[pd.to_datetime(sc.time, utc=True) >= since]
        if "test" in sc:
            sc = sc[sc["test"].astype(str) != "True"]
        done = list(zip(sc.city, sc.check))
    active = [c for c, m in MODELS.items() if not m.get("paused")]
    missing = [f"{MODELS[c]['name']} {k}" for c in active for k in CHECKS if (c, k) not in done]
    lines = [f"Checks done: {len(set(done))} of {len(active) * 2}" + (f". Missed: {', '.join(missing)}" if missing else " (all done)")]
    if SIGNALS.exists():
        S = pd.read_csv(SIGNALS)
        new = S[pd.to_datetime(S.time, utc=True) >= since]
        lines.append(f"Signals in the last 24 h: {len(new)}" + (": " + ", ".join(f"{MODELS[r.city]['name']} {r.bucket}" for r in new.itertuples()) if len(new) else ""))
        st = S[S.settled.notna() & (S.settled.astype(str) != "")]
        if len(st):
            pnl = pd.to_numeric(st.pnl, errors="coerce")
            month = st[st.day.astype(str).str[:7] == now_v.strftime("%Y-%m")]
            lines.append(f"Paper results so far: {len(st)} settled, {(st.won == 'yes').sum()} won, total {pnl.sum():+,.0f} "
                         f"(this month {pd.to_numeric(month.pnl, errors='coerce').sum():+,.0f}).")
    if SCANS.exists():
        sc2 = pd.read_csv(SCANS)
        sc2 = sc2[(pd.to_datetime(sc2.time, utc=True) >= since) & sc2.get("closest", pd.Series(dtype=str)).notna()]
        if len(sc2):
            sc2 = sc2.drop_duplicates(["city", "day"], keep="last")
            lines.append("Closest misses on wet days:\n" + "\n".join(f"- {MODELS[r.city]['name']} {r.closest}" for r in sc2.itertuples()))
    paused = [m["name"] for m in MODELS.values() if m.get("paused")]
    if paused:
        lines.append("Paused: " + ", ".join(paused))
    notify("Strategy 20 - daily summary", "\n".join(lines))
    state["summary_sent"] = tag


# ---------------------------------------------------------------- one pass
def one_pass(state: dict):
    fresh = []
    for city, m in MODELS.items():
        if m.get("paused"):
            continue
        now = datetime.now(ZoneInfo(m["tz"]))
        h = now.hour + now.minute / 60
        for check, (a, b) in CHECKS.items():
            if not (a <= h < b):
                continue
            key = f"{city}:{now.date().isoformat()}:{check}"
            if state.get("done", {}).get(key):
                log(f"{city} {check}: already done")
                continue
            try:
                fresh += check_city(city, now.date(), check, state)
                state.setdefault("done", {})[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            except Exception as exc:
                log(f"{city} {check} failed: {exc}")
                traceback.print_exc()
                fk = key + ":fails"
                state.setdefault("fails", {})[fk] = state.get("fails", {}).get(fk, 0) + 1
                if state["fails"][fk] >= 2:
                    notify(f"Strategy 20: {m['name']} {check} check failed", str(exc)[:300])
            save(state)
    if fresh:
        track_fills(fresh)
    try:
        settle()
    except Exception as exc:
        log(f"settle failed: {exc}")
    try:
        summary(state)
    except Exception as exc:
        log(f"summary failed: {exc}")
    save(state)


def save(state: dict):
    cutoff = (date.today() - timedelta(days=5)).isoformat()
    for k in ("model", "bought", "done", "fails"):
        state[k] = {kk: v for kk, v in state.get(k, {}).items() if kk.split(":")[1] >= cutoff}
    STATE.write_text(json.dumps(state, indent=1))


# ---------------------------------------------------------------- self-test
def selftest():
    """Rebuild the last training days live and compare with the training features."""
    worst = []
    for city, m in MODELS.items():
        try:
            r0 = m["check_rows"][-1]
            day = date.fromisoformat(r0["date"])
            d0 = day - timedelta(days=22)
            lead1 = SB.lead1_daily(m, d0, day)
            truth = SB.daily_truth(m, SB.metar_obs(m, d0, day))
            bal, note = SB.balloon_features(m, day)
            r = SB.features_for(m, day, lead1, truth, bal)
            diffs = {f: abs((r.get(f) if r.get(f) is not None else np.nan) - (r0[f] if r0[f] is not None else np.nan))
                     for f in m["features"]}
            big = {f: round(v, 2) for f, v in diffs.items() if not np.isnan(v) and v > 0.15}
            nan_live = [f for f in m["features"] if r0[f] is not None and pd.isna(r.get(f))]
            log(f"SELFTEST {city} {day}: mu live {r['mu']:.2f} vs train {r0['mu']:.2f}; {note}; "
                f"big diffs {big or 'none'}; missing live {nan_live or 'none'}")
            worst.append((city, len(big), len(nan_live)))
        except Exception as exc:
            log(f"SELFTEST {city} failed: {exc}")
            worst.append((city, 99, 99))
    today_ok = 0
    cache = {"model": {}}
    for city, m in MODELS.items():
        try:
            day = datetime.now(ZoneInfo(m["tz"])).date()
            dm = day_model(m, day)
            cache["model"][f"{city}:{day.isoformat()}"] = dm
            log(f"TODAY {city} {day}: fc {dm['mu']:.1f} centre {dm['centre']:.1f} sd {dm['spread']:.2f} "
                f"cloud {dm['cloud']}% rain {dm['rain']}mm wet={dm['wet']} {dm['balloon']}")
            today_ok += 1
        except Exception as exc:
            log(f"TODAY {city} failed: {exc}")
    for city, m in MODELS.items():
        if m.get("paused"):
            continue
        try:
            day = datetime.now(ZoneInfo(m["tz"])).date()
            check_city(city, day, "dryrun", cache, test=True)
        except Exception as exc:
            log(f"DRYRUN {city} failed: {exc}")
    log(f"SELFTEST done: {today_ok}/{len(MODELS)} cities built today; per city (big diffs, missing): {worst}")


def pricetest():
    for city in ("london", "nyc"):
        m = MODELS[city]
        day = datetime.now(ZoneInfo(m["tz"])).date()
        mk = SB.market(m, day)
        log(f"PRICETEST {city} {day}: {len(mk)} buckets")
        for b in mk[:3]:
            log(f" bucket {b['bucket']} token {b['yes_token'][:12]}...")
            log(f"  -> price {yes_price(b['yes_token'], verbose=True)}")


def balloontest():
    """Print the raw Wyoming text layout for a few stations (to check the column parser)."""
    for wmo, when in (("10868", datetime(2026, 11, 29, 0, tzinfo=timezone.utc)), ("68816", datetime(2026, 11, 30, 0, tzinfo=timezone.utc)),
                      ("72501", datetime(2026, 11, 30, 0, tzinfo=timezone.utc))):
        params = {"datetime": when.strftime("%Y-%m-%d %H:%M:%S"), "id": wmo, "type": "TEXT:LIST"}
        for attempt in range(4):
            r = C.SESSION.get(SB.WYOMING_NEW, params=params, timeout=40, headers={"User-Agent": "Mozilla/5.0 weather-bot"})
            if r.status_code == 200:
                break
            time.sleep(8)
        txt = r.text
        up = txt.upper()
        pre = txt[up.find("<PRE>") + 5: up.find("</PRE>")] if "<PRE>" in up else txt[:2000]
        lines = pre.splitlines()
        log(f"RAW {wmo} {when:%d %H}Z HTTP {r.status_code}, {len(lines)} lines")
        for ln in lines[:14]:
            log("RAW| " + ln)
        mid = [ln for ln in lines if ln[:7].strip() in ("925.0", "850.0", "700.0")]
        for ln in mid[:6]:
            log("RAW| " + ln)
        rows = SB._parse_sounding(txt)
        if rows:
            import balloons as B
            B.STATIONS["X"] = wmo
            log(f"FEAT {wmo}: {B.features({'station': 'X', 'time': when, 'lv': rows})}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cron", action="store_true")
    ap.add_argument("--now", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--test-notify", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--balloontest", action="store_true")
    ap.add_argument("--pricetest", action="store_true")
    a = ap.parse_args()
    if a.test_notify:
        return notify("Strategy 20 bot", "Test message - it works.")
    if a.selftest:
        return selftest()
    if a.balloontest:
        return balloontest()
    if a.pricetest:
        return pricetest()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if a.summary:
        summary(state, force=True)
        return save(state)
    if a.now is not None:
        for city in (a.now or [c for c in MODELS if not MODELS[c].get("paused")]):
            day = datetime.now(ZoneInfo(MODELS[city]["tz"])).date()
            check_city(city, day, "test", {}, test=True)
        return
    if a.cron:
        return one_pass(state)
    ap.print_help()


if __name__ == "__main__":
    main()
