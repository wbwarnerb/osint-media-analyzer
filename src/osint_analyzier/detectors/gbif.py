"""GBIF public API: species name matching + occurrence country facets (with on-disk cache)."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import httpx

API = "https://api.gbif.org/v1"
CACHE_TTL = 30 * 24 * 3600
UA = {"User-Agent": "osint-analyzier/0.1 (+local research tool)"}


def cache_dir() -> Path:
    d = Path(os.getenv("OSINT_ANALYZIER_CACHE", Path.home() / ".cache" / "osint-analyzier"))
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Cache:
    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text())
        except Exception:
            self.data = {}

    def get(self, key):
        v = self.data.get(key)
        if v and time.time() - v["ts"] < CACHE_TTL:
            return v["value"]
        return None

    def set(self, key, value):
        self.data[key] = {"ts": time.time(), "value": value}
        try:
            self.path.write_text(json.dumps(self.data))
        except Exception:
            pass


def _cache():
    return _Cache(cache_dir() / "gbif_cache.json")


def match_species(name: str, client: httpx.Client | None = None) -> dict:
    cache = _cache()
    key = f"match:{name.lower()}"
    if (hit := cache.get(key)) is not None:
        return hit
    c = client or httpx.Client(timeout=20, headers=UA)
    try:
        r = c.get(f"{API}/species/match", params={"name": name, "verbose": "false"})
        r.raise_for_status()
        d = r.json()
    finally:
        if client is None:
            c.close()
    out = {k: d.get(k) for k in ("usageKey", "scientificName", "canonicalName", "rank", "status",
                                 "confidence", "matchType", "kingdom", "class", "family", "species")}
    cache.set(key, out)
    return out


def country_facets(usage_key: int, month: int | None = None, limit: int = 40,
                   client: httpx.Client | None = None) -> list[dict]:
    cache = _cache()
    key = f"facet:{usage_key}:{month}:{limit}"
    if (hit := cache.get(key)) is not None:
        return hit
    params = {"taxonKey": usage_key, "limit": 0, "facet": "country", "facetLimit": limit,
              "hasCoordinate": "true", "occurrenceStatus": "PRESENT"}
    if month:
        params["month"] = month
    c = client or httpx.Client(timeout=25, headers=UA)
    try:
        r = c.get(f"{API}/occurrence/search", params=params)
        r.raise_for_status()
        d = r.json()
    finally:
        if client is None:
            c.close()
    counts = []
    for fct in d.get("facets", []):
        if fct.get("field") == "COUNTRY":
            counts = fct.get("counts", [])
    total = sum(x["count"] for x in counts) or 1
    out = [{"country": x["name"], "count": x["count"], "share": round(x["count"] / total, 5)} for x in counts]
    cache.set(key, out)
    return out


def species_range(name: str, month: int | None = None) -> dict:
    m = match_species(name)
    if not m.get("usageKey") or m.get("matchType") == "NONE":
        return {"species": name, "status": "not_found", "match": m}
    facets = country_facets(m["usageKey"], month=month)
    return {"species": name, "status": "ok", "match": m, "countries": facets[:25]}


def combine_ranges(ranges: list[dict], weights: dict[str, float] | None = None) -> list[dict]:
    """Score countries where many of the detected species co-occur.

    score = sum over species of (weight * share), plus a bonus for the number of species present.
    """
    agg = defaultdict(lambda: {"score": 0.0, "species": []})
    n = 0
    for rg in ranges:
        if rg.get("status") != "ok":
            continue
        n += 1
        w = (weights or {}).get(rg["species"], 1.0)
        for c in rg["countries"]:
            a = agg[c["country"]]
            a["score"] += w * c["share"]
            a["species"].append(rg["species"])
    out = []
    for country, a in agg.items():
        cover = len(a["species"]) / max(n, 1)
        out.append({"country": country, "species_present": len(a["species"]), "coverage": round(cover, 3),
                    "score": round(a["score"] + cover, 4), "species": a["species"]})
    out.sort(key=lambda x: (x["coverage"], x["score"]), reverse=True)
    return out[:20]


def lookup_many(names: list[str], month: int | None = None, weights=None) -> dict:
    ranges, errors = [], {}
    for nm in dict.fromkeys(n.strip() for n in names if n and n.strip()):
        try:
            ranges.append(species_range(nm, month=month))
        except Exception as e:
            errors[nm] = str(e)
    return {"ranges": ranges, "combined_countries": combine_ranges(ranges, weights), "errors": errors}
