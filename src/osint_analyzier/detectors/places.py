"""Offline place index shared by speech and OCR. Build with python -m osint_analyzier.detectors.places."""
from __future__ import annotations

import csv
import os
import re
import sqlite3
import unicodedata
from functools import lru_cache
from pathlib import Path


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def build(db, geonames=None, stops=None):
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS places
                    (alias TEXT, name TEXT, kind TEXT, country TEXT, lat REAL, lon REAL,
                     UNIQUE(alias,name,kind,country,lat,lon))""")
        def add(names, name, kind, country, lat, lon):
            con.executemany("INSERT OR IGNORE INTO places VALUES (?,?,?,?,?,?)",
                            ((norm(a), name, kind, country, float(lat), float(lon))
                             for a in set(names) if len(a.strip()) >= 2))
        if geonames:
            with open(geonames, encoding="utf8") as f:
                for line in f:
                    r = line.rstrip("\n").split("\t")
                    if len(r) >= 9 and r[6] in ("P", "A", "S", "T"):
                        add([r[1], r[2], *r[3].split(",")], r[1], r[7], r[8], r[4], r[5])
        if stops:
            with open(stops, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("stop_lat") and r.get("stop_lon"):
                        add([r["stop_name"]], r["stop_name"], "transit stop", "", r["stop_lat"], r["stop_lon"])


@lru_cache(maxsize=1)
def ner(path):
    import spacy
    return spacy.load(path)


def lookup(text):
    db = os.getenv("OSINT_PLACES_DB", ".models/cities.sqlite" if Path(".models/cities.sqlite").is_file() else "")
    if not db:
        return []
    words = re.findall(r"[\w’'-]+", norm(text))
    keys = {" ".join(words[i:i+n]) for i in range(len(words)) for n in range(1, min(7, len(words)-i+1))}
    # Unsegmented scripts can contain the station name inside a sentence.
    for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text):
        keys.update(run[i:i+n] for i in range(len(run)) for n in range(2, min(13, len(run)-i+1)))
    hits = []
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        for key in sorted(keys, key=lambda name: (-len(name), name)):
            if key.isascii() and " " not in key:
                pos = norm(text).find(key)
                context = role(norm(text)[:pos]) != "mention"
                if len(key) < 3 or not context and not any(w.casefold() == key and w[0].isupper()
                                                          for w in re.findall(r"[\w'-]+", text)):
                    continue
            if len(key) < 2 or any(key in h["alias"] for h in hits):
                continue
            rows = con.execute("SELECT * FROM places WHERE alias=? LIMIT 11", (key,)).fetchall()
            if rows:
                hits.append({"alias": key, "candidates": [dict(r) for r in rows[:10]], "more": len(rows)>10})
    return hits


def role(prefix):
    if re.search(r"\b(from|left|leaving|departed|desde|aus|parti de)\s*$", prefix, re.I):
        return "origin"
    if re.search(r"\b(to|towards|bound for|next stop|next station|próxima estación|prochain arrêt)[: ,]*$", prefix, re.I):
        return "destination"
    if re.search(r"\b(in|at|near|outside|currently in|estamos en|ici à) (?:the )?$", prefix, re.I):
        return "stated vicinity"
    return "mention"


def enrich(segment):
    text = segment["text"]
    segment["place_matches"] = lookup(text)
    if "+" in text:
        try:
            import phonenumbers
        except ImportError:
            pass
        else:
            segment["dialing_regions"] = [phonenumbers.region_code_for_number(m.number)
                                          for m in phonenumbers.PhoneNumberMatcher(text, None)]
    model = os.getenv("OSINT_NER_MODEL")
    if model:
        segment["entities"] = [{"name": ent.text, "kind": ent.label_, "role": role(text[:ent.start_char])}
                               for ent in ner(model)(text).ents if ent.label_ in ("LOC","GPE","FAC","ORG")]
    if re.search(r"\b(station|platform|next stop|train|bus|gate|terminal|estación|andén|bahnhof|gare|quai|parada)\b|駅|站|محطة", text, re.I):
        segment.setdefault("events", []).append("possible transit reference")
    if re.search(r"\b(FM|AM)\s*\d|\d+(?:\.\d+)?\s*(?:FM|MHz|kHz)\b|\b(weather forecast|radio station|broadcasting live)\b", text, re.I):
        segment.setdefault("events", []).append("possible broadcast")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("--geonames")
    parser.add_argument("--stops")
    args = parser.parse_args()
    build(args.database, args.geonames, args.stops)
