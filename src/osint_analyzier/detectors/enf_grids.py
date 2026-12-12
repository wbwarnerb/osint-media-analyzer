"""Public grid-frequency logs used as ENF references, downloaded on demand and cached per day.

Sources (both free, no account):
* Great Britain: NESO "System Frequency" historic data, 1 s resolution, monthly CSVs (UTC),
  published about a month after the month ends. https://www.neso.energy/data-portal/system-frequency-data
* Nordic (Norway, Sweden, Finland, eastern Denmark): Fingrid "Frequency - historical data" (dataset 339),
  10 Hz, monthly .7z archives of daily CSVs in Finnish local time, published about 2-3 months later.
  https://data.fingrid.fi/en/datasets/339

Every day is stored as a float32 array of 86,400 one-second values (NaN where the log has gaps) in
`$OSINT_ENF_CACHE` (default `~/.cache/osint-analyzier/enf`). Only the grid name and month are sent to
the publishers; nothing about the recording leaves the machine.
"""
from __future__ import annotations

import calendar
import io
import os
import shutil
import subprocess
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import httpx
import numpy as np

DAY_S = 86_400
UA = {"User-Agent": "osint-analyzier (ENF reference fetch)"}

GRIDS: dict[str, dict] = {
    "gb": {
        "name": "Great Britain",
        "nominal": 50,
        "covers": "England, Scotland and Wales (Northern Ireland is on the Irish grid)",
        "local_tz": "Europe/London",
        "publisher": "NESO (National Energy System Operator)",
        "url": "https://www.neso.energy/data-portal/system-frequency-data",
        "lag": "about 1 month",
    },
    "nordic": {
        "name": "Nordic",
        "nominal": 50,
        "covers": "Norway, Sweden, Finland and eastern Denmark (Zealand)",
        "local_tz": "Europe/Stockholm",
        "publisher": "Fingrid",
        "url": "https://data.fingrid.fi/en/datasets/339",
        "lag": "about 2-3 months",
    },
}

# Grids that have no free second-by-second archive we can fetch; named so reports can say so.
UNAVAILABLE = {
    50: ["Continental Europe", "Ireland", "Baltic/IPS-UPS (Russia)", "India", "China", "Australia", "Eastern Japan"],
    60: ["US/Canada Eastern Interconnection", "Western Interconnection (WECC)", "ERCOT (Texas)", "Quebec",
         "Western Japan", "Korea", "Brazil"],
}

NESO_PACKAGE = "https://api.neso.energy/api/3/action/package_show?id=system-frequency-data"
FINGRID_FILE = "https://data.fingrid.fi/files/339/{y}/{y}-{m:02d}.7z"


class ReferenceUnavailable(Exception):
    """The log for a month is not published (yet) or could not be fetched."""


def cache_dir() -> Path:
    d = Path(os.getenv("OSINT_ENF_CACHE") or Path.home() / ".cache" / "osint-analyzier" / "enf")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _day_path(grid: str, d: date) -> Path:
    return cache_dir() / grid / f"{d.isoformat()}.npy"


def _missing_marker(grid: str, y: int, m: int) -> Path:
    return cache_dir() / grid / f"{y}-{m:02d}.missing"


def _client(client):
    return client or httpx.Client(timeout=httpx.Timeout(30, read=300), follow_redirects=True, headers=UA)


def _store_days(grid: str, start_utc: datetime, secs: np.ndarray, vals: np.ndarray, days: set[date]):
    """Bin (seconds since start_utc, value) samples into 1 s means and write one file per UTC day."""
    (cache_dir() / grid).mkdir(parents=True, exist_ok=True)
    keep = np.abs(vals - GRIDS[grid]["nominal"]) < 1.0      # logs mark dropouts with 0 or partial values
    secs, vals = secs[keep], vals[keep]
    for d in sorted(days):
        d0 = (datetime(d.year, d.month, d.day, tzinfo=timezone.utc) - start_utc).total_seconds()
        sel = (secs >= d0) & (secs < d0 + DAY_S)
        idx = np.floor(secs[sel] - d0).astype(np.int64)
        tot = np.bincount(idx, weights=vals[sel], minlength=DAY_S)[:DAY_S]
        cnt = np.bincount(idx, minlength=DAY_S)[:DAY_S]
        out = np.full(DAY_S, np.nan, np.float32)
        ok = cnt > 0
        out[ok] = (tot[ok] / cnt[ok]).astype(np.float32)
        if ok.any():
            np.save(_day_path(grid, d), out)


# ------------------------------------------------------------------ Great Britain (NESO)

def _neso_month_url(y: int, m: int, client) -> str:
    want = f"{calendar.month_name[m]} {y}".lower()
    pkg = client.get(NESO_PACKAGE).json()["result"]
    for r in pkg.get("resources", []):
        name = (r.get("name") or "").lower()
        if name.startswith(want) and (r.get("format") or "").upper() == "CSV":
            return r["url"]
    raise ReferenceUnavailable(f"NESO has not published {calendar.month_name[m]} {y} yet")


def _parse_neso(text: str, y: int, m: int):
    """NESO rows look like `2026-11-01 00:00:01,49.975` (midnight rows may omit the time). UTC."""
    start = datetime(y, m, 1, tzinfo=timezone.utc)
    secs, vals = [], []
    for line in io.StringIO(text):
        line = line.strip()
        if not line or line[0] not in "0123456789":
            continue
        ts, _, v = line.partition(",")
        try:
            t = datetime.fromisoformat(ts.strip()).replace(tzinfo=timezone.utc)
            secs.append((t - start).total_seconds())
            vals.append(float(v))
        except ValueError:
            continue
    return start, np.asarray(secs, float), np.asarray(vals, float)


def _fetch_gb_month(y: int, m: int, days: set[date], client, say):
    url = _neso_month_url(y, m, client)
    say(f"Downloading GB grid frequency for {calendar.month_name[m]} {y} (NESO, ~70 MB)")
    r = client.get(url)
    r.raise_for_status()
    start, secs, vals = _parse_neso(r.text, y, m)
    if not len(vals):
        raise ReferenceUnavailable(f"NESO file for {y}-{m:02d} had no readable rows")
    _store_days("gb", start, secs, vals, days)


# ------------------------------------------------------------------ Nordic (Fingrid)

def _extract_7z(archive: Path, members: list[str], dest: Path):
    """Extract members with bsdtar/libarchive (macOS tar), `7z`/`7zz`, or py7zr, whichever exists."""
    for exe, args in (("bsdtar", ["-xf", str(archive), "-C", str(dest)]),
                      ("tar", ["-xf", str(archive), "-C", str(dest)]),
                      ("7zz", ["x", "-y", f"-o{dest}", str(archive)]),
                      ("7z", ["x", "-y", f"-o{dest}", str(archive)])):
        path = shutil.which(exe)
        if not path:
            continue
        extra = members if exe in ("bsdtar", "tar") else []
        res = subprocess.run([path, *args, *extra], capture_output=True, timeout=600)
        if res.returncode == 0:
            return
    try:
        import py7zr  # optional
    except ImportError:
        raise ReferenceUnavailable("Cannot open Fingrid's .7z archive: install 7-Zip (`brew install sevenzip`) "
                                   "or `uv pip install py7zr`") from None
    with py7zr.SevenZipFile(archive) as z:
        z.extract(path=dest, targets=members)


def _parse_fingrid(text: str):
    """Fingrid rows: `2026-09-01 00:00:00.100,50.02193` in Finnish local time (EET/EEST)."""
    tz = ZoneInfo("Europe/Helsinki")
    rows = [ln.split(",", 1) for ln in text.splitlines()[1:] if ln and ln[0].isdigit()]
    if not rows:
        return np.array([]), np.array([])
    ts = np.array([r[0] for r in rows], dtype="datetime64[ms]")
    vals = np.array([float(r[1]) for r in rows])
    # local wall time -> UTC; the offset only changes at DST switches, so resolve it per distinct hour
    hours = ts.astype("datetime64[h]")
    out = ts.astype("datetime64[ms]").astype(np.int64) / 1000.0
    for h in np.unique(hours):
        local = datetime.fromisoformat(str(h)).replace(tzinfo=tz)
        off = local.utcoffset().total_seconds()
        out[hours == h] -= off
    return out, vals


def _fetch_nordic_month(y: int, m: int, days: set[date], client, say):
    url = FINGRID_FILE.format(y=y, m=m)
    with tempfile.TemporaryDirectory(prefix="osint-fingrid-") as td:
        arc = Path(td) / f"{y}-{m:02d}.7z"
        say(f"Downloading Nordic grid frequency for {calendar.month_name[m]} {y} (Fingrid, ~65 MB)")
        with client.stream("GET", url) as r:
            if r.status_code == 404:
                raise ReferenceUnavailable(f"Fingrid has not published {calendar.month_name[m]} {y} yet")
            r.raise_for_status()
            with open(arc, "wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        # local days that overlap the wanted UTC days (UTC day D spans local D and D+1)
        local_days = sorted({d + timedelta(days=k) for d in days for k in (-1, 0, 1)
                             if (d + timedelta(days=k)).month == m and (d + timedelta(days=k)).year == y})
        members = [f"{y}-{m:02d}/Taajuusdata{d.isoformat()}.csv" for d in local_days]
        _extract_7z(arc, members, Path(td))
        epoch0 = datetime(1970, 1, 1, tzinfo=timezone.utc)
        all_s, all_v = [], []
        for mem in members:
            p = Path(td) / mem
            if p.exists():
                s, v = _parse_fingrid(p.read_text())
                all_s.append(s)
                all_v.append(v)
        if not all_s:
            raise ReferenceUnavailable(f"Fingrid archive for {y}-{m:02d} had none of the needed days")
        _store_days("nordic", epoch0, np.concatenate(all_s), np.concatenate(all_v), days)


FETCHERS = {"gb": _fetch_gb_month, "nordic": _fetch_nordic_month}


# ------------------------------------------------------------------ public API

def load_range(grid: str, start: datetime, end: datetime, client: httpx.Client | None = None,
               progress: Callable[[str], None] | None = None, allow_download: bool = True) -> dict:
    """1 Hz reference series covering [start, end) in UTC, fetching and caching missing days.

    Returns {"start": epoch seconds of the first sample, "freqs": float32 array (NaN = no data),
    "days_loaded": [...], "days_missing": [...], "notes": [...]}.
    """
    if grid not in GRIDS:
        raise ValueError(f"unknown grid {grid!r}; choose from {', '.join(GRIDS)}")
    say = progress or (lambda m: None)
    if os.getenv("OSINT_ENF_OFFLINE", "").strip() not in ("", "0"):
        allow_download = False
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    days = []
    d = start.date()
    while d <= (end - timedelta(seconds=1)).date():
        days.append(d)
        d += timedelta(days=1)
    want_months: dict[tuple[int, int], set[date]] = {}
    for d in days:
        if not _day_path(grid, d).exists():
            want_months.setdefault((d.year, d.month), set()).add(d)
    notes = []
    own = client is None
    cl = _client(client) if want_months and allow_download else None
    try:
        for (y, m), need in sorted(want_months.items()):
            marker = _missing_marker(grid, y, m)
            if marker.exists() and (datetime.now().timestamp() - marker.stat().st_mtime) < 12 * 3600:
                notes.append(f"{GRIDS[grid]['name']} {y}-{m:02d}: not published yet (checked recently)")
                continue
            if not allow_download:
                notes.append(f"{GRIDS[grid]['name']} {y}-{m:02d}: not cached and downloads are off")
                continue
            try:
                FETCHERS[grid](y, m, need, cl, say)
            except ReferenceUnavailable as e:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(str(e))
                notes.append(str(e))
            except httpx.HTTPError as e:
                notes.append(f"{GRIDS[grid]['name']} {y}-{m:02d}: download failed ({type(e).__name__})")
    finally:
        if own and cl is not None:
            cl.close()
    t0 = datetime(days[0].year, days[0].month, days[0].day, tzinfo=timezone.utc)
    series = np.full(len(days) * DAY_S, np.nan, np.float32)
    loaded, missing = [], []
    for i, d in enumerate(days):
        p = _day_path(grid, d)
        if p.exists():
            series[i * DAY_S:(i + 1) * DAY_S] = np.load(p)
            loaded.append(d.isoformat())
        else:
            missing.append(d.isoformat())
    a = int((start - t0).total_seconds())
    b = int((end - t0).total_seconds())
    return {"grid": grid, "start": t0.timestamp() + a, "freqs": series[a:b],
            "days_loaded": loaded, "days_missing": missing, "notes": notes}
