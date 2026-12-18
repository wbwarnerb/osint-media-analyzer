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


BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"  # GBIF backbone taxonomy dataset
SPECIES_RANKS = {"SPECIES", "SUBSPECIES", "VARIETY"}
MATCH_FIELDS = ("usageKey", "scientificName", "canonicalName", "rank", "status", "confidence", "matchType",
                "kingdom", "class", "family", "species")


def _norm(name: str) -> str:
    return " ".join(name.lower().replace("-", " ").replace("'", "").split())


def _scientific_match(name: str, c: httpx.Client) -> dict:
    r = c.get(f"{API}/species/match", params={"name": name, "verbose": "false"})
    r.raise_for_status()
    d = r.json()
    return {k: d.get(k) for k in MATCH_FIELDS}


def _vernacular_match(name: str, c: httpx.Client) -> dict | None:
    """Resolve a common name ("fox sparrow") to a species via GBIF's vernacular-name search.

    Prefers a result whose English common name matches exactly, then birds (BirdNET's domain), then GBIF's order.
    """
    r = c.get(f"{API}/species/search", params={"q": name, "qField": "VERNACULAR", "datasetKey": BACKBONE,
                                                "rank": "SPECIES", "status": "ACCEPTED", "limit": 10})
    r.raise_for_status()
    results = r.json().get("results") or []
    if not results:
        return None
    want = _norm(name)

    def rank(i_res):
        i, res = i_res
        names = {_norm(v.get("vernacularName", "")) for v in res.get("vernacularNames") or []
                 if v.get("language") in ("eng", "", None)}
        return (want not in names, res.get("class") != "Aves", i)

    _, best = min(enumerate(results), key=rank)
    common = next((v["vernacularName"] for v in best.get("vernacularNames") or []
                   if _norm(v.get("vernacularName", "")) == want), None)
    return {"usageKey": best.get("nubKey") or best.get("key"), "scientificName": best.get("scientificName"),
            "canonicalName": best.get("canonicalName"), "rank": best.get("rank"), "status": best.get("taxonomicStatus"),
            "confidence": None, "matchType": "VERNACULAR", "kingdom": best.get("kingdom"), "class": best.get("class"),
            "family": best.get("family"), "species": best.get("species") or best.get("canonicalName"),
            "commonName": common, "exactCommonName": common is not None}


def match_species(name: str, client: httpx.Client | None = None) -> dict:
    """Match a scientific *or* common name to a GBIF backbone species.

    The scientific match is tried first; if it does not land on a species (common names usually come back
    NONE, or as a loose higher-rank match), GBIF's vernacular-name search is used instead.
    """
    cache = _cache()
    key = f"match2:{name.lower()}"
    if (hit := cache.get(key)) is not None:
        return hit
    c = client or httpx.Client(timeout=20, headers=UA)
    try:
        out = _scientific_match(name, c)
        if out.get("matchType") in (None, "NONE", "HIGHERRANK") or out.get("rank") not in SPECIES_RANKS:
            alt = _vernacular_match(name, c)
            if alt and alt.get("usageKey"):
                out = alt
    finally:
        if client is None:
            c.close()
    cache.set(key, out)
    return out


def country_facets(usage_key: int, month: int | None = None, limit: int = 300,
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
    return {"species": name, "status": "ok", "match": m, "countries": facets}


def combine_ranges(ranges: list[dict], weights: dict[str, float] | None = None) -> list[dict]:
    """Score countries where many of the detected species co-occur.

    Downweight widespread species and limit reporting volume to a tie-breaking contribution.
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
            a["score"] += w * (0.8 + 0.2 * c["share"]) / max(1, len(rg["countries"])) ** .5
            a["species"].append(rg["species"])
    out = []
    for country, a in agg.items():
        cover = len(a["species"]) / max(n, 1)
        out.append({"country": country, "species_present": len(a["species"]), "coverage": round(cover, 3),
                    "score": round(a["score"], 4), "species": a["species"]})
    out.sort(key=lambda x: (x["score"], x["coverage"]), reverse=True)
    return out[:20]


def region_facets(usage_key: int, month: int | None = None, limit: int = 300,
                  client: httpx.Client | None = None) -> list[dict]:
    """Occurrence counts per first-level admin region (state/province), as GADM ids like `USA.48_1`."""
    cache = _cache()
    key = f"region:{usage_key}:{month}:{limit}"
    if (hit := cache.get(key)) is not None:
        return hit
    params = {"taxonKey": usage_key, "limit": 0, "facet": "gadmLevel1Gid", "facetLimit": limit,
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
        if fct.get("field") == "GADM_LEVEL_1_GID":
            counts = fct.get("counts", [])
    total = sum(x["count"] for x in counts) or 1
    out = [{"gid": x["name"], "count": x["count"], "share": round(x["count"] / total, 6)} for x in counts]
    cache.set(key, out)
    return out


def gadm_name(gid: str, client: httpx.Client | None = None) -> dict:
    """Human-readable name for a GADM id, e.g. USA.48_1 -> Washington, United States."""
    cache = _cache()
    key = f"gadm:{gid}"
    if (hit := cache.get(key)) is not None:
        return hit
    c = client or httpx.Client(timeout=20, headers=UA)
    try:
        r = c.get(f"{API}/geocode/gadm/{gid}")
        r.raise_for_status()
        d = r.json()
    finally:
        if client is None:
            c.close()
    higher = d.get("higherRegions") or []
    out = {"gid": gid, "name": d.get("name") or gid, "country": higher[0]["name"] if higher else gid.split(".")[0]}
    cache.set(key, out)
    return out


# A region counts as "in range" for a species once it has this many records, so a few vagrant sightings
# do not put a species in a state it does not live in. A count (not a share of global records) keeps
# species recorded mostly elsewhere (e.g. Long-eared Owl, mostly European records) from dropping out.
MIN_REGION_RECORDS = 25


def combine_regions(region_ranges: list[dict], weights: dict[str, float] | None = None, top: int = 15) -> list[dict]:
    """Rank states/provinces by how many of the species occur there, then by how typical the region is.

    `typicality` is the confidence-weighted mean, over species, of the region's record count relative to
    that species' best-recorded region (1.0 = the species' stronghold). Record counts still carry
    observer bias (well-birded regions look stronger), so treat this as a ranking hint, not a probability.
    """
    agg = defaultdict(lambda: {"wrel": 0.0, "species": []})
    n, wtot = 0, 0.0
    for rg in region_ranges:
        if rg.get("status") != "ok" or not rg.get("regions"):
            continue
        n += 1
        w = (weights or {}).get(rg["species"], 1.0)
        wtot += w
        peak = max(c["count"] for c in rg["regions"]) or 1
        for c in rg["regions"]:
            if c["count"] < MIN_REGION_RECORDS:
                continue
            a = agg[c["gid"]]
            a["wrel"] += w * c["count"] / peak
            a["species"].append(rg["species"])
    out = [{"gid": gid, "species_present": len(a["species"]), "coverage": round(len(a["species"]) / max(n, 1), 3),
            "typicality": round(a["wrel"] / (wtot or 1), 4), "species": a["species"]} for gid, a in agg.items()]
    out.sort(key=lambda x: (x["coverage"], x["typicality"]), reverse=True)
    return out[:top]


def region_overlap(names: list[str], month: int | None = None, weights=None, top: int = 15) -> dict:
    """State/province-level version of `lookup_many`: where do the species co-occur below country level?"""
    ranges, errors = [], {}
    for nm in dict.fromkeys(n.strip() for n in names if n and n.strip()):
        try:
            m = match_species(nm)
            if not m.get("usageKey") or m.get("matchType") == "NONE":
                ranges.append({"species": nm, "status": "not_found"})
                continue
            ranges.append({"species": nm, "status": "ok", "regions": region_facets(m["usageKey"], month=month)})
        except Exception as e:
            errors[nm] = str(e)
    combined = combine_regions(ranges, weights, top=top)
    for c in combined:
        try:
            c.update({k: v for k, v in gadm_name(c["gid"]).items() if k != "gid"})
        except Exception:
            c.setdefault("name", c["gid"])
            c.setdefault("country", c["gid"].split(".")[0])
    return {"combined_regions": combined, "species_checked": sum(r["status"] == "ok" for r in ranges),
            "errors": errors}


def lookup_many(names: list[str], month: int | None = None, weights=None) -> dict:
    ranges, errors = [], {}
    for nm in dict.fromkeys(n.strip() for n in names if n and n.strip()):
        try:
            ranges.append(species_range(nm, month=month))
        except Exception as e:
            errors[nm] = str(e)
    return {"ranges": ranges, "combined_countries": combine_ranges(ranges, weights), "errors": errors}
