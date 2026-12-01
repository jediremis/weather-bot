"""
Weather balloon (radiosonde) soundings around London, from NOAA's Integrated
Global Radiosonde Archive (IGRA v2, free).

Stations: Herstmonceux (SE), Larkhill (W), Watnall (N), De Bilt (E), Trappes (S).
Launches at 00 and 12 UTC. The 00 UTC ascent is out before London's morning.

  python3 balloons.py            full history + recent files, then features
  python3 balloons.py --recent   only the recent files (used by the collector)

Output: data/history/balloons/<station>.txt (raw) and
        data/history/balloon_features.csv - one row per ascent:
        temperature at 1000/925/850/700 hPa, surface temperature, inversion
        strength (warmest air below 850 hPa minus the surface), lapse rate,
        low-level humidity (dewpoint depression), 925 hPa wind, 1000-500 hPa
        thickness.
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import common as C

STATIONS = {
    "UKM00003882": "Herstmonceux",
    "UKM00003743": "Larkhill",
    "UKM00003354": "Watnall",
    "NLM00006260": "De Bilt",
    "FRM00007145": "Trappes",
}
BASE = "https://www.ncei.noaa.gov/pub/data/igra/data"
OUT = C.DATA / "history" / "balloons"
OUT.mkdir(parents=True, exist_ok=True)


def _find(folder: str, sid: str) -> str | None:
    """File name for a station in an IGRA folder (names carry a start year)."""
    r = C.SESSION.get(f"{BASE}/{folder}/", timeout=60)
    r.raise_for_status()
    m = re.findall(rf'href="({sid}-data[^"]*\.zip)"', r.text)
    return m[0] if m else None


def _download(folder: str, sid: str) -> str:
    name = _find(folder, sid)
    if not name:
        raise RuntimeError(f"{sid} not found in {folder}")
    r = C.SESSION.get(f"{BASE}/{folder}/{name}", timeout=600)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return z.read(z.namelist()[0]).decode("ascii", "replace")


def parse(text: str, sid: str, since: str = "2024-06-01") -> list[dict]:
    """IGRA v2 fixed-width format -> list of ascents with their levels."""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("#"):
            y, mo, d, h = int(line[13:17]), int(line[18:20]), int(line[21:23]), int(line[24:26])
            if h == 99:
                cur = None
                continue
            t = datetime(y, mo, d, h, tzinfo=timezone.utc)
            cur = None if t.strftime("%Y-%m-%d") < since else {"station": sid, "time": t, "lv": []}
            if cur:
                out.append(cur)
            continue
        if cur is None or len(line) < 51:
            continue

        def num(a, b, scale=1.0):
            v = line[a:b].strip()
            try:
                v = int(v)
            except ValueError:
                return np.nan
            return np.nan if v in (-9999, -8888) else v * scale

        cur["lv"].append(dict(surface=line[1] == "1", p=num(9, 15, 0.01), z=num(16, 21),
                              t=num(22, 27, 0.1), dpd=num(34, 39, 0.1),
                              wdir=num(40, 45), wspd=num(46, 51, 0.1)))
    return out


def features(asc: dict) -> dict | None:
    lv = pd.DataFrame(asc["lv"])
    if lv.empty or lv["p"].isna().all():
        return None
    lv = lv.dropna(subset=["p"]).sort_values("p", ascending=False)
    tt = lv.dropna(subset=["t"])
    if len(tt) < 4:
        return None

    def at(p, col="t"):
        d = lv.dropna(subset=[col])
        if d.empty or p > d["p"].max() or p < d["p"].min():
            return np.nan
        return float(np.interp(np.log(p), np.log(d["p"][::-1]), d[col][::-1]))

    sfc = tt[tt.surface]
    t_sfc = float(sfc["t"].iloc[0]) if len(sfc) else float(tt["t"].iloc[0])
    low = tt[tt["p"] >= 850]
    zz = lv.dropna(subset=["z"])
    thick = np.nan
    if len(zz) > 3:
        z1000, z500 = at(1000, "z"), at(500, "z")
        thick = z500 - z1000
    return dict(station=STATIONS[asc["station"]], time=asc["time"].isoformat(),
                t_sfc=t_sfc, t1000=at(1000), t925=at(925), t850=at(850), t700=at(700),
                inversion=float(low["t"].max() - t_sfc) if len(low) else np.nan,
                lapse_sfc_850=t_sfc - at(850),
                dpd925=at(925, "dpd"), dpd850=at(850, "dpd"),
                wspd925=at(925, "wspd"), wdir925=at(925, "wdir"),
                thick_1000_500=thick)


WMO = {"UKM00003882": "03882", "UKM00003743": "03743", "UKM00003354": "03354",
       "NLM00006260": "06260", "FRM00007145": "07145"}
WYOMING = "http://weather.uwyo.edu/cgi-bin/sounding"


def fetch_wyoming(when: datetime, sid: str) -> dict | None:
    """One ascent from the University of Wyoming archive (posted ~1-2 h after
    launch, much faster than NOAA's IGRA). Returns the same features or None."""
    params = {"region": "europe", "TYPE": "TEXT:LIST", "YEAR": when.strftime("%Y"),
              "MONTH": when.strftime("%m"), "FROM": when.strftime("%d%H"),
              "TO": when.strftime("%d%H"), "STNM": WMO[sid]}
    r = C.SESSION.get(WYOMING, params=params, timeout=60)
    if r.status_code != 200 or "<PRE>" not in r.text.upper():
        return None
    txt = r.text
    pre = txt[txt.upper().find("<PRE>") + 5: txt.upper().find("</PRE>")]
    lines = pre.splitlines()
    rows, started = [], False
    for ln in lines:
        if ln.strip().startswith("hPa"):
            started = True
            continue
        if not started or ln.startswith("---") or len(ln) < 50:
            continue
        def col(i):
            v = ln[i * 7:(i + 1) * 7].strip()
            try:
                return float(v)
            except ValueError:
                return np.nan
        p, z, t, td, drct, sknt = col(0), col(1), col(2), col(3), col(6), col(7)
        rows.append(dict(surface=not rows, p=p, z=z, t=t,
                         dpd=(t - td) if pd.notna(t) and pd.notna(td) else np.nan,
                         wdir=drct, wspd=sknt * 0.5144 if pd.notna(sknt) else np.nan))
    if len(rows) < 5:
        return None
    return features({"station": sid, "time": when, "lv": rows})


def latest_fast(day=None, hour: int = 0) -> int:
    """Fetch today's 00 UTC ascents from Wyoming and add them to balloon_features.csv."""
    day = day or datetime.now(timezone.utc).date()
    when = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)
    f = C.DATA / "history" / "balloon_features.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = []
    for sid, name in STATIONS.items():
        if len(old) and ((old.station == name) & (old.time == when.isoformat())).any():
            continue
        try:
            ft = fetch_wyoming(when, sid)
        except Exception:
            ft = None
        if ft:
            ft["source"] = "wyoming"
            new.append(ft)
    if new:
        out = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        out.to_csv(f, index=False)
    return len(new)


def run(recent_only: bool = False):
    rows = []
    for sid, name in STATIONS.items():
        texts = []
        for folder in (["data-y2d"] if recent_only else ["data-por", "data-y2d"]):
            f = OUT / f"{sid}-{folder}.txt"
            try:
                txt = _download(folder, sid)
                f.write_text(txt)
            except Exception as exc:
                print(f"{name} {folder}: {exc}")
                txt = f.read_text() if f.exists() else ""
            texts.append(txt)
        if recent_only:   # keep the full-history file too, if it exists
            por = OUT / f"{sid}-data-por.txt"
            if por.exists():
                texts.insert(0, por.read_text())
        seen = set()
        for txt in texts:
            for asc in parse(txt, sid):
                if asc["time"] in seen:
                    continue
                seen.add(asc["time"])
                ft = features(asc)
                if ft:
                    rows.append(ft)
        print(f"{name}: {len(seen)} ascents since mid-2024")
    df = pd.DataFrame(rows).sort_values(["time", "station"])
    df.to_csv(C.DATA / "history" / "balloon_features.csv", index=False)
    print("features ->", C.DATA / "history" / "balloon_features.csv", len(df))
    return len(df)


if __name__ == "__main__":
    run(recent_only="--recent" in sys.argv)
