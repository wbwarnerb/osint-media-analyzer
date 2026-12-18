"""Evaluate existing reports against independently labeled JSON Lines, without model or network calls."""
import argparse
import json
import re
from pathlib import Path


def distance(a, b):
    row = list(range(len(b)+1))
    for i, token in enumerate(a, 1):
        new = [i]
        for j, other in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(token != other)))
        row = new
    return row[-1]


def words(text):
    return re.findall(r"\w+", text.casefold())


def run(manifest):
    count = errors = tokens = tp = fp = fn = seconds = 0
    rankings = {"country": [], "city": []}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        gold = json.loads(line)
        report = json.loads((manifest.parent / gold["report"]).read_text())
        speech = report["detectors"].get("speech", {})
        count += 1
        seconds += sum(report.get("timings", {}).values())
        if "transcript" in gold:
            ref = words(gold["transcript"])
            tokens += len(ref)
            errors += distance(ref, words(speech.get("transcript", "")))
        if "places" in gold:
            actual = {p["name"].casefold() for p in speech.get("clues", {}).get("places", [])}
            expected = {p.casefold() for p in gold["places"]}
            tp += len(actual & expected)
            fp += len(actual - expected)
            fn += len(expected - actual)
        for field in rankings:
            if field in gold:
                ranked = [h.get("location", "") for h in (report.get("claude") or {}).get("hypotheses", [])]
                if not ranked:
                    ranked = [c for h in report["summary"]["hypotheses"] for c in h["candidates"]]
                pattern = r"(?<!\w)" + re.escape(gold[field]) + r"(?!\w)"
                rankings[field].append(any(re.search(pattern, c, re.I) for c in ranked[:3]))
    return {"reports": count, "wer": errors/tokens if tokens else None, "false_places": fp,
            "place_precision": tp/(tp+fp) if tp+fp else None, "place_recall": tp/(tp+fn) if tp+fn else None,
            "mean_detector_seconds": seconds/count if count else None,
            "top_three": {k: sum(v)/len(v) if v else None for k, v in rankings.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(run(parser.parse_args().manifest), indent=2))
