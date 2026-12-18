"""Detector 4b: open ADS-B correlation (airplanes.live + OpenSky Network).

Given a candidate lat/lon/radius, fetch aircraft near that point and rank them against
detected acoustic pass events (distance, altitude, speed match and optional time).

Notes
* airplanes.live `point` endpoint is free/anonymous but *live only* (current traffic).
* OpenSky `states/all` works anonymously for live data; historical `time=` queries and the
  flights API need an account. Set OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET (OAuth2 client
  credentials) or OPENSKY_USERNAME / OPENSKY_PASSWORD (legacy basic auth).
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import httpx

UA = {"User-Agent": "osint-analyzier/0.1 (+local research tool)"}
OPENSKY_TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def airplanes_live_point(lat, lon, radius_nm=25, client: httpx.Client | None = None) -> list[dict]:
    radius_nm = max(1, min(250, int(radius_nm)))
    url = f"https://api.airplanes.live/v2/point/{lat:.5f}/{lon:.5f}/{radius_nm}"
    c = client or httpx.Client(timeout=20, headers=UA)
    try:
        r = c.get(url)
        r.raise_for_status()
        data = r.json()
    finally:
        if client is None:
            c.close()
    out = []
    for a in data.get("ac", []) or []:
        if a.get("lat") is None or a.get("lon") is None:
            continue
        alt = a.get("alt_baro")
        out.append({
            "source": "airplanes.live",
            "icao24": a.get("hex"), "callsign": (a.get("flight") or "").strip() or None,
            "registration": a.get("r"), "type": a.get("t"), "description": a.get("desc"),
            "lat": a["lat"], "lon": a["lon"],
            "alt_ft": alt if isinstance(alt, (int, float)) else (0 if alt == "ground" else None),
            "on_ground": alt == "ground",
            "gs_kts": a.get("gs"), "track": a.get("track"),
            "seen_s": a.get("seen_pos", a.get("seen")),
        })
    return out


def _opensky_auth(c: httpx.Client):
    cid, sec = os.getenv("OPENSKY_CLIENT_ID"), os.getenv("OPENSKY_CLIENT_SECRET")
    if cid and sec:
        r = c.post(OPENSKY_TOKEN_URL, data={"grant_type": "client_credentials", "client_id": cid,
                                            "client_secret": sec})
        r.raise_for_status()
        return {"headers": {"Authorization": f"Bearer {r.json()['access_token']}"}}
    user, pw = os.getenv("OPENSKY_USERNAME"), os.getenv("OPENSKY_PASSWORD")
    if user and pw:
        return {"auth": (user, pw)}
    return {}


def bbox(lat, lon, radius_km):
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(0.1, math.cos(math.radians(lat))))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon


def opensky_states(lat, lon, radius_km=40, when: int | None = None, client: httpx.Client | None = None) -> list[dict]:
    lamin, lamax, lomin, lomax = bbox(lat, lon, radius_km)
    params = {"lamin": f"{lamin:.4f}", "lamax": f"{lamax:.4f}", "lomin": f"{lomin:.4f}", "lomax": f"{lomax:.4f}"}
    if when is not None:
        params["time"] = int(when)
    c = client or httpx.Client(timeout=25, headers=UA)
    try:
        kw = _opensky_auth(c)
        r = c.get("https://opensky-network.org/api/states/all", params=params, **kw)
        r.raise_for_status()
        data = r.json()
    finally:
        if client is None:
            c.close()
    out = []
    for s in data.get("states") or []:
        if s[6] is None or s[5] is None:
            continue
        out.append({
            "source": "opensky", "icao24": s[0], "callsign": (s[1] or "").strip() or None,
            "origin_country": s[2], "lat": s[6], "lon": s[5],
            "alt_ft": round(s[7] * 3.28084) if s[7] is not None else None,
            "on_ground": bool(s[8]), "gs_kts": round(s[9] * 1.94384, 1) if s[9] is not None else None,
            "track": s[10], "time_position": s[3],
        })
    return out


def opensky_flights_by_aircraft(icao24: str, begin: int, end: int) -> list[dict]:
    """Historical flights for one airframe (requires OpenSky credentials)."""
    with httpx.Client(timeout=25, headers=UA) as c:
        kw = _opensky_auth(c)
        r = c.get("https://opensky-network.org/api/flights/aircraft",
                  params={"icao24": icao24.lower(), "begin": int(begin), "end": int(end)}, **kw)
        r.raise_for_status()
        return r.json()


def fetch_aircraft(lat, lon, radius_km=40, when: int | None = None, sources=("airplanes.live", "opensky")) -> dict:
    results, errors = [], {}
    if "airplanes.live" in sources and when is None:
        try:
            results += airplanes_live_point(lat, lon, radius_km / 1.852)
        except Exception as e:  # network/API problems shouldn't kill the pipeline
            errors["airplanes.live"] = str(e)
    if "opensky" in sources:
        try:
            results += opensky_states(lat, lon, radius_km, when=when)
        except Exception as e:
            errors["opensky"] = str(e)
    seen, merged = set(), []
    for a in results:
        key = (a.get("icao24") or "").lower() or id(a)
        if key in seen:
            continue
        seen.add(key)
        a["distance_km"] = round(haversine_km(lat, lon, a["lat"], a["lon"]), 2)
        merged.append(a)
    merged.sort(key=lambda a: a["distance_km"])
    return {"aircraft": merged, "errors": errors, "query": {"lat": lat, "lon": lon, "radius_km": radius_km,
                                                             "time": when}}


def correlate(events: list[dict], aircraft: list[dict], radius_km=40.0, recording_start: datetime | None = None) -> list[dict]:
    """Rank nearby aircraft as candidates for each acoustic pass event.

    Score combines proximity (audible aircraft are usually < ~10 km slant range), low altitude,
    and agreement between the Doppler-implied speed and reported ground speed.
    """
    out = []
    airborne = [a for a in aircraft if not a.get("on_ground")]
    for ev in events:
        cands = []
        for a in airborne:
            d = a.get("distance_km", 0.0)
            alt_km = (a.get("alt_ft") or 0) * 0.0003048
            slant = math.hypot(d, alt_km)
            prox = math.exp(-slant / 8.0)
            spd = 0.5
            if a.get("gs_kts") and ev.get("est_speed_kts"):
                rel = abs(a["gs_kts"] - ev["est_speed_kts"]) / max(a["gs_kts"], 1)
                spd = math.exp(-rel * 2)
            score = 0.65 * prox + 0.35 * spd
            cands.append({**{k: a.get(k) for k in ("icao24", "callsign", "type", "registration", "source",
                                                   "alt_ft", "gs_kts", "distance_km")},
                          "slant_km": round(slant, 2), "score": round(score, 3)})
        cands.sort(key=lambda c: c["score"], reverse=True)
        entry = {"event_id": ev.get("id"), "event_center_s": ev.get("center"), "candidates": cands[:5]}
        if recording_start:
            entry["event_time_utc"] = (recording_start.astimezone(timezone.utc).timestamp() + ev.get("center", 0))
            entry["event_time_utc"] = datetime.fromtimestamp(entry["event_time_utc"], tz=timezone.utc).isoformat()
        out.append(entry)
    return out


def analyze(events, lat, lon, radius_km=40.0, when: int | None = None, recording_start=None) -> dict:
    # Treat a supplied snapshot timestamp as the recording epoch when no capture time is known.
    base = recording_start or (datetime.fromtimestamp(when, timezone.utc) if when is not None else None)
    if base and base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    if not base or not events:
        fetched = fetch_aircraft(lat, lon, radius_km, when=when if when is not None else int(base.timestamp()) if base else None)
        return {**fetched, "status": "ok" if fetched["aircraft"] or not fetched["errors"] else "error",
                "aircraft_count": len(fetched["aircraft"]), "correlations": [],
                "note": "Snapshot only. Time-aligned candidates require capture time and a detected pass."}

    snapshots, correlations, errors = {}, [], {}
    for ev in events:
        arrival = base.timestamp() + ev["center"]
        # Bound historical API traffic and reuse snapshots for nearby detections.
        targets = [when] if when is not None and recording_start else [round(arrival - dt) for dt in (0, 15, 30)]
        positions = {}
        for t in targets:
            if t not in snapshots and len(snapshots) < 30:
                snapshot = fetch_aircraft(lat, lon, radius_km, when=t)
                snapshots[t] = snapshot["aircraft"]
                errors.update(snapshot["errors"])
            for a in snapshots.get(t, []):
                if a.get("on_ground") or a.get("time_position") is None or a.get("alt_ft") is None:
                    continue
                delay = math.hypot(a["distance_km"], a["alt_ft"] * .0003048) / .343
                residual = abs(a["time_position"] + delay - arrival)
                if residual <= 10:
                    previous = positions.get(a["icao24"])
                    if not previous or previous["residual_s"] > residual:
                        positions[a["icao24"]] = dict(a, residual_s=round(residual, 2), sound_delay_s=round(delay, 2))
        entry = correlate([ev], list(positions.values()), radius_km, base)[0]
        for a in entry["candidates"]:
            obs = positions[a["icao24"]]
            a.update(residual_s=obs["residual_s"], sound_delay_s=obs["sound_delay_s"],
                     time_position=obs["time_position"], score=round(a["score"] * math.exp(-obs["residual_s"]/10), 3))
        entry["candidates"].sort(key=lambda a: -a["score"])
        correlations.append(entry)
    aircraft = {a["icao24"]: a for rows in snapshots.values() for a in rows}
    return {"status": "ok" if aircraft or not errors else "error", "aircraft_count": len(aircraft),
            "aircraft": list(aircraft.values())[:50], "errors": errors, "correlations": correlations,
            "query": {"lat": lat, "lon": lon, "radius_km": radius_km, "times": list(snapshots)},
            "note": "Historical snapshots only, up to 30 requests. Approximate sound delay, no terrain correction."}
