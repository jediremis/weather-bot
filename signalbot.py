"""
Morning signal bot: London, Munich, Seattle, Atlanta, Cape Town.

At 07:00 local time in each city (the overnight weather balloon is out by then) it
  1. gets yesterday's forecasts for today (7 weather models), the recent airport
     readings and the overnight balloon,
  2. runs that city's forecast-miss model,
  3. applies the city's rule (call threshold, extra filter, YES at least 5c),
  4. reads the live Polymarket order book,
  5. notifies you of every bet that passes, and logs it.
It settles each logged bet when the market resolves and tells you the result.
It never places a trade. Paper only.

  caffeinate -i python3 signalbot.py            run all day (leave it open)
  python3 signalbot.py --now munich             scan one city right now (ignores the clock)
  python3 signalbot.py --test-notify            send a test notification
  python3 signalbot.py --report                 paper results so far

Phone notifications (either or both):
  ntfy.txt      one line: your secret ntfy topic name (free ntfy app on the iPhone)
  telegram.txt  line 1 Telegram bot token, line 2 your chat id
Without them you get Mac notifications only.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import common as C

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "city_models.json").read_text())
OUT = C.DATA / "signals"
OUT.mkdir(parents=True, exist_ok=True)
SIGNALS = OUT / "signals.csv"
SCANS = OUT / "scans.csv"
STATE = OUT / "state.json"
SCAN_FROM, SCAN_UNTIL = 7.0, 11.0          # local hours: scan once a day in this window
WYOMING_OLD = "http://weather.uwyo.edu/cgi-bin/sounding"
WYOMING_NEW = "https://weather.uwyo.edu/wsgi/sounding"


def log(msg: str):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


# ---------------------------------------------------------------- notifications
def notify(title: str, body: str):
    try:
        if sys.platform != "darwin":
            raise RuntimeError("not a Mac")
        safe = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(["osascript", "-e",
                        f'display notification "{safe(body)}" with title "{safe(title)}" sound name "Glass"'],
                       timeout=10, check=False)
    except Exception:
        pass
    import os
    nt = ROOT / "ntfy.txt"
    topic_env = os.environ.get("NTFY_TOPIC", "").strip()
    if topic_env or nt.exists():
        try:
            topic = topic_env or nt.read_text().strip().splitlines()[0].strip()
            C.SESSION.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
                           headers={"Title": title.encode("utf-8"), "Priority": "high", "Tags": "partly_sunny_rain"},
                           timeout=20)
        except Exception as exc:
            log(f"ntfy failed: {exc}")
    tg = ROOT / "telegram.txt"
    tg_env = (os.environ.get("TELEGRAM_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    if all(tg_env) or tg.exists():
        try:
            token, chat = tg_env if all(tg_env) else [x.strip() for x in tg.read_text().splitlines()[:2]]
            C.SESSION.post(f"https://api.telegram.org/bot{token}/sendMessage",
                           json={"chat_id": chat, "text": f"{title}\n{body}"}, timeout=20)
        except Exception as exc:
            log(f"telegram failed: {exc}")
    log(f"NOTIFY {title} | {body}")


# ---------------------------------------------------------------- live data
def lead1_daily(m: dict, d0: date, d1: date) -> pd.DataFrame:
    """Daily max of each model's forecast made the day before (lead1), local days d0..d1."""
    cols = {}
    for model in m["core_models"]:
        try:
            res = C.get_json(C.OM_PREVIOUS, {
                "latitude": m["lat"], "longitude": m["lon"], "hourly": "temperature_2m_previous_day1",
                "models": model, "timezone": m["tz"], "start_date": d0.isoformat(), "end_date": d1.isoformat()},
                retries=2, timeout=30)
        except Exception as exc:
            log(f"{m['name']} forecast {model}: {exc}")
            continue
        h = pd.DataFrame((res or {}).get("hourly", {}))
        if h.empty:
            continue
        col = [c for c in h.columns if c.startswith("temperature_2m_previous_day1")][0]
        h["date"] = pd.to_datetime(h["time"]).dt.normalize()
        cols[model] = h.groupby("date")[col].max()
        time.sleep(0.5)
    return pd.DataFrame(cols)


def metar_obs(m: dict, d0: date, d1: date) -> pd.DataFrame:
    p = {"station": m["icao"], "data": ["tmpf", "sknt"], "tz": "Etc/UTC", "format": "onlycomma",
         "latlon": "no", "missing": "M", "trace": "T", "direct": "no", "report_type": [3, 4],
         "sts": f"{d0.isoformat()}T00:00Z", "ets": f"{(d1 + timedelta(days=1)).isoformat()}T00:00Z"}
    r = C.SESSION.get(C.IEM_ASOS, params=p, timeout=60)
    r.raise_for_status()
    from io import StringIO
    obs = pd.read_csv(StringIO(r.text))
    obs["valid"] = pd.to_datetime(obs["valid"], utc=True)
    for c in ("tmpf", "sknt"):
        obs[c] = pd.to_numeric(obs[c], errors="coerce")
    obs = obs.dropna(subset=["tmpf"])
    obs["local"] = obs["valid"].dt.tz_convert(m["tz"])
    return obs


def daily_truth(m: dict, obs: pd.DataFrame) -> pd.Series:
    t = obs["tmpf"].round() if m["unit"] == "F" else ((obs["tmpf"] - 32) * 5 / 9).round()
    g = pd.DataFrame({"t": t, "day": obs["local"].dt.tz_localize(None).dt.normalize(),
                      "hr": obs["local"].dt.hour})
    d = g.groupby("day").agg(tmax=("t", "max"), hours=("hr", "nunique"))
    return d[d["hours"] >= 18]["tmax"]


def _parse_sounding(txt: str) -> list[dict] | None:
    up = txt.upper()
    if "<PRE>" not in up:
        return None
    pre = txt[up.find("<PRE>") + 5: up.find("</PRE>")]
    rows, started = [], False
    for ln in pre.splitlines():
        if ln.strip().startswith("hPa"):
            started = True
            continue
        if not started or ln.startswith("---") or len(ln) < 50:
            continue

        def col(i):
            try:
                return float(ln[i * 7:(i + 1) * 7].strip())
            except ValueError:
                return np.nan
        p, z, t, td, drct, sknt = col(0), col(1), col(2), col(3), col(6), col(7)
        rows.append(dict(surface=not rows, p=p, z=z, t=t,
                         dpd=(t - td) if not (math.isnan(t) or math.isnan(td)) else np.nan,
                         wdir=drct, wspd=sknt * 0.5144 if not math.isnan(sknt) else np.nan))
    return rows if len(rows) >= 5 else None


def fetch_sounding(wmo: str, when: datetime) -> list[dict] | None:
    tries = [
        (WYOMING_NEW, {"datetime": when.strftime("%Y-%m-%d %H:%M:%S"), "id": wmo, "type": "TEXT:LIST"}),
        (WYOMING_OLD, {"region": "europe", "TYPE": "TEXT:LIST", "YEAR": when.strftime("%Y"),
                       "MONTH": when.strftime("%m"), "FROM": when.strftime("%d%H"), "TO": when.strftime("%d%H"),
                       "STNM": wmo}),
    ]
    for url, params in tries:
        try:
            r = C.SESSION.get(url, params=params, timeout=20)
            if r.status_code == 200:
                rows = _parse_sounding(r.text)
                if rows:
                    return rows
        except Exception:
            continue
    return None


def balloon_features(m: dict, day: date) -> tuple[dict | None, str]:
    """Newest ascent with nominal time <= 06:00 local on `day`, at most 18 h old, nearest station first."""
    import balloons as B
    tz = ZoneInfo(m["tz"])
    cut = datetime(day.year, day.month, day.day, 6, tzinfo=tz).astimezone(timezone.utc)
    cands = []
    t = cut.replace(minute=0, second=0, microsecond=0)
    while t >= cut - timedelta(hours=18):
        if t.hour % 6 == 0:
            cands.append(t)
        t -= timedelta(hours=1)
    for when in cands:                                  # newest first
        for st in m["balloons"]:                        # nearest station first
            rows = fetch_sounding(st["wmo"], when)
            if rows:
                B.STATIONS[st["igra"]] = st["name"]
                f = B.features({"station": st["igra"], "time": when, "lv": rows})
                if f:
                    return f, f"{st['name']} {when:%d %b %H}Z"
    return None, "no balloon"


# ---------------------------------------------------------------- model
def features_for(m: dict, day: date, lead1: pd.DataFrame, truth: pd.Series, bal: dict | None) -> dict:
    """Exactly the training features (lab/citytest.py) for one day."""
    WB = 2 if m["unit"] == "F" else 1
    L = lead1.copy()
    if m["unit"] == "F":
        L = L * 9 / 5 + 32
    D = pd.DataFrame(index=L.index)
    D["truth"] = truth.reindex(D.index)
    D["mu"] = L.mean(axis=1); D["sd"] = L.std(axis=1); D["rng"] = L.max(axis=1) - L.min(axis=1)
    D["mu_c"] = (D.mu - 32) * 5 / 9 if m["unit"] == "F" else D.mu
    D["fc"] = np.floor(D.mu.round() / WB)
    D["edge_dist"] = (D.mu - (D.fc * WB + (WB - 1) / 2)).abs()
    err = (D.truth - D.mu).shift(2)
    D["bias7"] = err.rolling(7, min_periods=3).mean()
    D["absbias14"] = err.abs().rolling(14, min_periods=5).mean()
    D["doy_s"] = np.sin(2 * np.pi * D.index.dayofyear / 365.25)
    D["doy_c"] = np.cos(2 * np.pi * D.index.dayofyear / 365.25)
    D["err1"] = (D.truth - D.mu).shift(1)
    r = D.loc[pd.Timestamp(day)].to_dict()
    b = bal or {}
    for k in ("t_sfc", "t925", "t850", "inversion", "lapse_sfc_850", "dpd925", "dpd850", "wspd925", "thick_1000_500"):
        r[f"b0_{k}"] = b.get(k, np.nan)
    ws, wd = b.get("wspd925", np.nan), b.get("wdir925", np.nan)
    r["b0_u"] = -ws * math.sin(math.radians(wd)) if not (pd.isna(ws) or pd.isna(wd)) else np.nan
    r["b0_v"] = -ws * math.cos(math.radians(wd)) if not (pd.isna(ws) or pd.isna(wd)) else np.nan
    r["b0_t850_pot_vs_mu"] = r["b0_t850"] + 14 - r["mu_c"]
    r["b0_tsfc_vs_mu"] = r["b0_t_sfc"] - r["mu_c"]
    return r


def predict(m: dict, r: dict) -> tuple[float, float, float]:
    x = np.array([r.get(f, np.nan) for f in m["features"]], dtype=float)
    x = np.where(np.isnan(x), np.array(m["median"]), x)
    z = (x - np.array(m["mean"])) / np.array(m["scale"])
    lg = np.array(m["coef"]) @ z + np.array(m["intercept"])
    p = np.exp(lg - lg.max()); p /= p.sum()
    q = np.log(np.clip(p, 1e-6, 1)) / m["temperature"]
    q = np.exp(q - q.max()); q /= q.sum()
    return float(q[0]), float(q[1]), float(q[2])      # colder, same, warmer


# ---------------------------------------------------------------- market
def market(m: dict, day: date) -> list[dict]:
    slug = f"highest-temperature-in-{m['slug']}-on-{day.strftime('%B').lower()}-{day.day}-{day.year}"
    res = C.get_json(f"{C.GAMMA}/events", {"slug": slug})
    if not res:
        return []
    ev = res[0] if isinstance(res, list) else res
    desc = ev.get("description") or ""
    if m["icao"] not in desc and "wunderground" not in desc.lower():
        log(f"{m['name']}: market rules do not name {m['icao']} - check the station!")
    out = []
    for mk in ev.get("markets", []):
        try:
            lo, hi = C.parse_bucket(mk.get("groupItemTitle") or mk.get("question", ""))
        except ValueError:
            continue
        toks = mk.get("clobTokenIds"); toks = json.loads(toks) if isinstance(toks, str) else (toks or [])
        outs = mk.get("outcomes"); outs = json.loads(outs) if isinstance(outs, str) else (outs or [])
        if len(toks) < 2:
            continue
        yi = outs.index("Yes") if "Yes" in outs else 0
        out.append(dict(bucket=mk.get("groupItemTitle"), lo=lo, hi=hi, yes_token=toks[yi], no_token=toks[1 - yi],
                        condition_id=mk.get("conditionId"), slug=slug, icao_in_rules=m["icao"] in desc))
    return out


def yes_price(token: str) -> float | None:
    """Last traded/marked YES price - the same measure the backtest used."""
    now = int(time.time())
    try:
        h = (C.get_json(f"{C.CLOB}/prices-history", {"market": token, "startTs": now - 6 * 3600,
                                                      "endTs": now, "fidelity": 1}, retries=2, timeout=20) or {}).get("history") or []
        return float(h[-1]["p"]) if h else None
    except Exception:
        return None


def best_ask(token: str) -> tuple[float | None, float]:
    try:
        b = C.post_json(f"{C.CLOB}/books", [{"token_id": token}], retries=2, timeout=20)
        asks = (b[0] if isinstance(b, list) and b else {}).get("asks") or []
        asks = sorted(((float(a["price"]), float(a["size"])) for a in asks))
        return (asks[0][0], sum(p * s for p, s in asks[:3])) if asks else (None, 0.0)
    except Exception:
        return None, 0.0


# ---------------------------------------------------------------- one scan
def scan(city: str, day: date, quiet_if_none: bool = True) -> list[dict]:
    m = MODELS[city]
    d0 = day - timedelta(days=22)
    lead1 = lead1_daily(m, d0, day)
    if lead1.empty or pd.Timestamp(day) not in lead1.index:
        raise RuntimeError("no forecasts for today")
    obs = metar_obs(m, d0, day)
    truth = daily_truth(m, obs)
    bal, bal_note = balloon_features(m, day)
    r = features_for(m, day, lead1, truth, bal)
    pc, ps, pw = predict(m, r)
    WB = 2 if m["unit"] == "F" else 1
    fc = int(r["fc"])
    unit = "°F" if m["unit"] == "F" else "°C"
    fc_txt = f"{fc*WB}-{fc*WB+1}{unit}" if WB == 2 else f"{fc}{unit}"
    rule, extra = m["rule"], m["extra"]
    extra_ok, extra_txt = True, ""
    if extra and extra["kind"] == "morning_wind_kt_at_least":
        tz = ZoneInfo(m["tz"])
        lo_t = datetime(day.year, day.month, day.day, tzinfo=tz)
        o = obs[(obs["local"] >= lo_t) & (obs["local"] <= lo_t + timedelta(hours=6, minutes=48))]
        wind = float(o.sort_values("valid")["sknt"].iloc[-1]) if len(o) and o["sknt"].notna().any() else float("nan")
        extra_ok = not math.isnan(wind) and wind >= extra["value"]
        extra_txt = f"morning wind {wind:.0f} kt (need {extra['value']}+)"
    elif extra and extra["kind"] == "yesterday_miss_at_least":
        e1 = r.get("err1", float("nan"))
        extra_ok = not pd.isna(e1) and e1 >= extra["value"]
        extra_txt = f"yesterday {e1:+.1f}{unit} vs forecast (need +{extra['value']})"
    row = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), city=city, day=day.isoformat(),
               forecast=round(r["mu"], 2), forecast_bucket=fc_txt, p_colder=round(pc, 4), p_warmer=round(pw, 4),
               balloon=bal_note, extra=extra_txt, extra_ok=extra_ok)
    signals = []
    sides = [s for s, p in (("colder", pc), ("warmer", pw)) if p < rule["call_below"]]
    if sides and extra_ok:
        mk = market(m, day)
        row["market_buckets"] = len(mk)
        for b in mk:
            if "colder" in sides and b["hi"] < fc * WB:
                side = "colder"
            elif "warmer" in sides and b["lo"] >= (fc + 1) * WB:
                side = "warmer"
            else:
                continue
            yp = yes_price(b["yes_token"])
            if yp is None or yp < rule["min_yes"]:
                continue
            ask, depth = best_ask(b["no_token"])
            pay = ask if ask is not None else min(1 - yp + 0.02, 0.999)
            fee = 0.05 * pay * (1 - pay)
            sig = dict(row, bucket=b["bucket"], side=side, yes_price=round(yp, 4), no_ask=ask,
                       no_depth_usd=round(depth, 2), profit_per_10=round(10 / (pay + fee) - 10, 2),
                       condition_id=b["condition_id"], slug=b["slug"], icao_in_rules=b["icao_in_rules"],
                       settled="", won="", pnl="")
            signals.append(sig)
    pd.DataFrame([row]).to_csv(SCANS, mode="a", header=not SCANS.exists(), index=False)
    if signals:
        pd.DataFrame(signals).to_csv(SIGNALS, mode="a", header=not SIGNALS.exists(), index=False)
        for s in signals:
            ask = f"{s['no_ask']:.3f}" if s["no_ask"] is not None else "no ask"
            chance = s["p_colder"] if s["side"] == "colder" else s["p_warmer"]
            notify(f"BET: {m['name']} NO on {s['bucket']}",
                   f"{day:%d %b}. Forecast {s['forecast_bucket']}; model: only {chance:.0%} chance it comes in "
                   f"{s['side']}. YES {s['yes_price']*100:.1f}c, NO ask {ask} "
                   f"(~${s['no_depth_usd']:.0f} available), +${s['profit_per_10']:.2f} per $10. "
                   f"{s['extra']} {'' if s['icao_in_rules'] else 'CHECK STATION IN RULES!'}".strip())
    elif not quiet_if_none:
        notify(f"{m['name']}: no bet today",
               f"Forecast {fc_txt}, chance colder {pc:.0%}, warmer {pw:.0%}. {extra_txt} {bal_note}")
    log(f"{city} {day}: colder {pc:.1%} warmer {pw:.1%} fc {fc_txt} {bal_note} {extra_txt} -> {len(signals)} bet(s)")
    return signals


# ---------------------------------------------------------------- settle
def settle():
    if not SIGNALS.exists():
        return
    S = pd.read_csv(SIGNALS, dtype={"settled": str, "won": str, "pnl": str})
    changed = False
    for i, s in S[S["settled"].fillna("") == ""].iterrows():
        if date.fromisoformat(s["day"]) >= date.today():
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
            pay = s["no_ask"] if pd.notna(s["no_ask"]) else min(1 - s["yes_price"] + 0.02, 0.999)
            cost = pay + 0.05 * pay * (1 - pay)
            pnl = -10.0 if yes_won else 10 / cost - 10
            S.loc[i, ["settled", "won", "pnl"]] = [datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                   "no" if yes_won else "yes", f"{pnl:.2f}"]
            changed = True
            notify(f"{'LOST' if yes_won else 'WON'}: {MODELS[s['city']]['name']} NO on {s['bucket']}",
                   f"{s['day']}: {'-$10.00' if yes_won else f'+${pnl:.2f}'} per $10 (paper).")
        except Exception as exc:
            log(f"settle {s['city']} {s['day']}: {exc}")
    if changed:
        S.to_csv(SIGNALS, index=False)


def report():
    if not SIGNALS.exists():
        print("no signals yet"); return
    S = pd.read_csv(SIGNALS)
    done = S[S["settled"].notna()]
    print(f"signals: {len(S)}, settled: {len(done)}, won: {(done['won'] == 'yes').sum()}, lost: {(done['won'] == 'no').sum()}, "
          f"paper profit on $10 bets: ${pd.to_numeric(done['pnl']).sum():.2f}")
    print(S[["day", "city", "bucket", "yes_price", "no_ask", "profit_per_10", "won", "pnl"]].tail(30).to_string(index=False))


# ---------------------------------------------------------------- one pass (scheduler)
def one_pass(state: dict):
    for city, m in MODELS.items():
        now = datetime.now(ZoneInfo(m["tz"]))
        h = now.hour + now.minute / 60
        key = f"{city}:{now.date().isoformat()}"
        if SCAN_FROM <= h < SCAN_UNTIL and state.get(key) != "done":
            try:
                scan(city, now.date())
                state[key] = "done"
            except Exception as exc:
                log(f"{city} scan failed: {exc}")
                traceback.print_exc()
                state[key + ":fails"] = state.get(key + ":fails", 0) + 1
                if state[key + ":fails"] >= 2:
                    notify(f"{m['name']}: scan failed", str(exc)[:200])
        else:
            log(f"{city}: {now:%H:%M} local - {'already scanned today' if state.get(key) == 'done' else 'outside the 07:00-11:00 window'}")
    cutoff = (date.today() - timedelta(days=10)).isoformat()
    state = {k: v for k, v in state.items() if k.split(":")[1] >= cutoff}
    STATE.write_text(json.dumps(state, indent=1))
    try:
        settle()
    except Exception as exc:
        log(f"settle failed: {exc}")


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", nargs="*", help="scan these cities right now")
    ap.add_argument("--test-notify", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--cron", action="store_true", help="one pass (for a scheduler such as GitHub Actions), then exit")
    a = ap.parse_args()
    if a.test_notify:
        return notify("Weather bot", "Test notification - it works.")
    if a.report:
        return report()
    if a.now is not None:
        for city in (a.now or list(MODELS)):
            day = datetime.now(ZoneInfo(MODELS[city]["tz"])).date()
            scan(city, day, quiet_if_none=False)
        return
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if a.cron:
        return one_pass(state)
    log(f"signal bot running for {', '.join(m['name'] for m in MODELS.values())}. Paper only.")
    notify("Weather bot started", "Watching " + ", ".join(m["name"] for m in MODELS.values()))
    while True:
        for city, m in MODELS.items():
            now = datetime.now(ZoneInfo(m["tz"]))
            h = now.hour + now.minute / 60
            key = f"{city}:{now.date().isoformat()}"
            if SCAN_FROM <= h < SCAN_UNTIL and not state.get(key):
                try:
                    scan(city, now.date())
                    state[key] = "done"
                except Exception as exc:
                    log(f"{city} scan failed: {exc}")
                    traceback.print_exc()
                    state[key + ":fails"] = state.get(key + ":fails", 0) + 1
                    if state[key + ":fails"] >= 6:
                        state[key] = "failed"
                        notify(f"{m['name']}: scan failed", str(exc)[:200])
                STATE.write_text(json.dumps(state))
        try:
            settle()
        except Exception as exc:
            log(f"settle failed: {exc}")
        time.sleep(300)


if __name__ == "__main__":
    main()
