"""Build a reviewable timeline and cross-check place names across distinct source types."""
from __future__ import annotations

from collections import defaultdict
import re

from .detectors import speech, places


def timeline(report):
    detectors = report.get("detectors", {})
    items, mentions = [], defaultdict(dict)

    def add(source, label, row, **extra):
        entry = {"source": source, "label": label, "start": row.get("start"), "end": row.get("end"),
                 "confidence": row.get("confidence"), **extra}
        items.append(entry)
        return entry

    def mention(name, source, entry):
        mentions[places.norm(name)][source] = entry

    for source in ("environment", "references", "continuity", "aircraft", "context", "flicker"):
        for row in detectors.get(source, {}).get("events", []):
            add(source, row.get("label", "Possible aircraft pass"), row)
    for key in ("phone_tones", "sirens"):
        for row in detectors.get("tones", {}).get(key, []):
            add("tones", row.get("best") or row.get("type") or key, row)
    bio = detectors.get("bioacoustics") or {}
    dropped = set((bio.get("review") or {}).get("dismissed", []))
    for i, row in enumerate((bio.get("birdnet") or {}).get("detections", [])):
        if i not in dropped:
            add("birdnet", row.get("common_name") or row.get("scientific_name"), row,
                constrained=bool(bio.get("location_filtered")))
    for row in detectors.get("lipreading", {}).get("segments", []):
        if row.get("text"):
            add("lipreading", f"{row['track']} · tentative · {row['text']}", row)
    sp = detectors.get("speech") or {}
    for row in sp.get("segments", []):
        entry = add("speech", row["text"], row, speaker=row.get("speaker"), events=row.get("events", []))
        for place in speech.extract_clues(row["text"])["places"]:
            if set(place["roles"]) - {"origin", "destination"}:
                mention(place["name"], "speech", entry)
        for match in row.get("place_matches", []):
            pos = places.norm(row["text"]).find(match["alias"])
            if pos >= 0 and places.role(row["text"][:pos]) not in ("origin", "destination"):
                mention(match["alias"], "speech", entry)
    for image in report.get("visuals", {}).get("images", []):
        if image.get("qr"):
            add("qr", image["qr"], {"start": image.get("t")}, image=image["file"])
        for line in image.get("ocr", []):
            entry = add("ocr", line, {"start": image.get("t")}, image=image["file"])
            for place in speech.extract_clues(line)["places"]:
                mention(place["name"], "ocr", entry)
            for key in list(mentions):
                if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", places.norm(line)):
                    mention(key, "ocr", entry)
    items.sort(key=lambda e: float("inf") if e["start"] is None else e["start"])
    for i, entry in enumerate(items, 1):
        entry["id"] = f"E{i:04}"
    matches = [{"name": name, "evidence": [e["id"] for e in rows.values()]}
               for name, rows in mentions.items() if len(rows) > 1]
    return {"timeline": items, "cross_checks": matches,
            "note": "Scores rank leads only. Captions, dubbed audio and location filters can create dependent evidence."}
