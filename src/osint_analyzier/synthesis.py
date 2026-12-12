"""Combine detector findings into geolocation hypotheses.

* `heuristic_summary` always runs (offline, rule-based).
* `claude_synthesis` (optional) sends the *structured findings only* — never raw audio — to Claude.
  Backends: Anthropic API (ANTHROPIC_API_KEY), else the local `claude` CLI (Claude Code) when it is on PATH
  (always run with stdin closed, otherwise it hangs).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

import httpx

DEFAULT_MODEL = os.getenv("OSINT_CLAUDE_MODEL", "claude-sonnet-4-5")


def heuristic_summary(report: dict) -> dict:
    d = report.get("detectors", {})
    evidence, hyps = [], []
    enf = d.get("enf") or {}
    grid = enf.get("nominal_frequency")
    if grid in (50, 60):
        evidence.append({"detector": "enf", "weight": enf.get("confidence", 0),
                         "finding": f"{grid} Hz mains grid", "detail": enf.get("interpretation")})
        hyps.append({"region": f"{grid} Hz grid region", "basis": "ENF",
                     "candidates": (enf.get("regions") or {}).get("regions", []), "confidence": enf.get("confidence", 0)})
    bio = d.get("bioacoustics") or {}
    rev = bio.get("review") or {}
    combo = ((rev.get("gbif") if rev else bio.get("gbif")) or {}).get("combined_countries") or []
    regs = ((rev.get("regions") or {}).get("combined_regions")) or []
    if regs:
        full = [r for r in regs if r["coverage"] >= 1.0] or regs
        names = [f"{r['name']} ({r['country']})" for r in full[:8]]
        evidence.append({"detector": "bioacoustics", "weight": 0.5,
                         "finding": f"{len(rev.get('kept_species') or [])} analyst-reviewed species co-occur in: "
                                    + ", ".join(names[:5])})
        hyps.append({"region": "Reviewed species range (states/provinces)", "basis": "BirdNET (reviewed) + GBIF",
                     "candidates": names, "confidence": round(min(0.8, full[0]["coverage"] * 0.75), 3)})
    if combo:
        evidence.append({"detector": "bioacoustics", "weight": 0.5,
                         "finding": "Species range overlap: " + ", ".join(c["country"] for c in combo[:5])})
        hyps.append({"region": "Species range overlap", "basis": "BirdNET/GBIF",
                     "candidates": [c["country"] for c in combo[:10]], "confidence": round(min(0.8, combo[0]["coverage"] * 0.7), 3)})
    sp = d.get("speech") or {}
    if sp.get("language"):
        evidence.append({"detector": "speech", "weight": sp.get("language_probability") or 0.5,
                         "finding": f"Spoken language: {sp['language']}", "detail": sp.get("language_regions")})
    clues = sp.get("clues") or {}
    if clues.get("places"):
        hyps.append({"region": "Places mentioned in speech", "basis": "transcript",
                     "candidates": [p["name"] for p in clues["places"][:8]], "confidence": 0.4})
    for rt in (clues.get("regional_terms") or [])[:5]:
        evidence.append({"detector": "speech", "weight": 0.3, "finding": f"Regional term '{rt['term']}' → {rt['region']}"})
    ac = d.get("aircraft") or {}
    if ac.get("events"):
        evidence.append({"detector": "aircraft", "weight": 0.3,
                         "finding": f"{len(ac['events'])} aircraft-like Doppler pass(es)",
                         "detail": "Suggests proximity to a flight path, airport approach, or helicopter route."})
    adsb = d.get("adsb") or {}
    if adsb.get("correlations"):
        best = [c["candidates"][0] for c in adsb["correlations"] if c.get("candidates")]
        if best:
            evidence.append({"detector": "adsb", "weight": 0.4, "finding": "ADS-B candidates: " + ", ".join(
                f"{b.get('callsign') or b.get('icao24')} ({b.get('type') or '?'}, {b.get('distance_km')} km)" for b in best[:3])})
    tn = d.get("tones") or {}
    phone = [e for e in tn.get("phone_tones") or [] if e.get("best")]
    for e in phone[:4]:
        evidence.append({"detector": "tones", "weight": e["confidence"],
                         "finding": f"{e['best']} ({' + '.join(f'{f:g}' for f in e['freqs_hz'])} Hz) at {e['start']} s",
                         "detail": e["regions"] + ". " + (tn.get("caveat") or "")})
    if phone:
        best = max(phone, key=lambda e: e["confidence"])
        regions = list(dict.fromkeys(m["regions"] for e in phone for m in e["matches"][:2]))
        hyps.append({"region": "Telephone tone plan", "basis": "phone call-progress tones",
                     "candidates": regions, "confidence": round(best["confidence"] * 0.8, 3)})
    sirens = tn.get("sirens") or []
    for s in sirens[:4]:
        desc = (f"hi-lo siren {s['tones_hz'][0]:g}/{s['tones_hz'][1]:g} Hz" + (f", {s['interval_hint']}" if s.get("interval_hint") else "")
                if s["type"] == "hi-lo" else f"{s['type']} siren {s['f_low_hz']:g}–{s['f_high_hz']:g} Hz")
        evidence.append({"detector": "tones", "weight": s["confidence"], "finding": f"{desc} at {s['start']} s",
                         "detail": s["regions"]})
    if sirens:
        best = max(sirens, key=lambda s: s["confidence"])
        hyps.append({"region": f"Siren style ({best['type']})", "basis": "siren pattern",
                     "candidates": [best.get("interval_hint") or best["regions"]] if best["type"] == "hi-lo" else [best["regions"]],
                     "confidence": round(best["confidence"] * 0.5, 3)})
    # Cross-check: ENF vs. species countries
    if grid in (50, 60) and combo:
        sixty = {"US", "CA", "MX", "BR", "CO", "VE", "PE", "EC", "TW", "KR", "PH", "SA", "CR", "PA", "GT", "HN",
                 "NI", "SV", "DO", "PR", "CU", "JM", "BS"}
        consistent = [c["country"] for c in combo[:15] if (c["country"] in sixty) == (grid == 60)]
        if consistent:
            hyps.insert(0, {"region": "ENF ∩ species range", "basis": "ENF + GBIF",
                            "candidates": consistent[:8], "confidence": round(min(0.9, (enf.get("confidence", 0) + 0.5) / 2 + 0.1), 3)})
    hyps.sort(key=lambda h: h["confidence"], reverse=True)
    return {"evidence": evidence, "hypotheses": hyps,
            "headline": hyps[0]["region"] + ": " + ", ".join(map(str, hyps[0]["candidates"][:6])) if hyps else
            "Insufficient audio evidence for a geolocation hypothesis."}


def _slim(report: dict) -> dict:
    """Strip bulky arrays before sending to an LLM."""
    r = json.loads(json.dumps(report, default=str))
    enf = r.get("detectors", {}).get("enf") or {}
    if enf.get("track"):
        tr = enf["track"]
        enf["track"] = {k: v for k, v in tr.items() if k not in ("times", "freqs")}
    bio = r.get("detectors", {}).get("bioacoustics") or {}
    if bio.get("fallback"):
        bio["fallback"].pop("segments", None)
    rev = bio.get("review")
    if rev and bio.get("birdnet"):
        # The analyst's review wins: send only kept detections, and say what was rejected.
        drop = set(rev.get("dismissed") or [])
        dets = bio["birdnet"].get("detections") or []
        bio["birdnet"]["detections"] = [x for i, x in enumerate(dets) if i not in drop]
        bio["birdnet"]["species"] = rev.get("kept_species") or []
        bio["birdnet"]["sound_events"] = rev.get("sound_events") or []
        bio["analyst_rejected_species"] = [x["common_name"] for x in rev.get("removed_species") or []]
        bio["gbif"] = rev.get("gbif")
        bio["species"] = [x["scientific_name"] for x in rev.get("kept_species") or []]
    if (bio.get("birdnet") or {}).get("detections"):
        bio["birdnet"]["detections"] = bio["birdnet"]["detections"][:40]
    if (bio.get("gbif") or {}).get("ranges"):
        bio["gbif"] = {k: v for k, v in bio["gbif"].items() if k != "ranges"}
    sp = r.get("detectors", {}).get("speech") or {}
    sp.pop("segments", None)
    if sp.get("transcript") and len(sp["transcript"]) > 6000:
        sp["transcript"] = sp["transcript"][:6000] + "…"
    r.pop("spectrograms", None)
    return r


PROMPT = """You are an OSINT geolocation analyst. Below are structured findings extracted from the AUDIO of a video
(ENF mains-hum analysis, BirdNET/GBIF bioacoustics, speech/transcript clues, aircraft Doppler + ADS-B,
telephone call-progress tones and siren patterns). Combine them
into ranked geolocation hypotheses. Weigh reliability (ENF grid classification is strong evidence for broad region;
species ranges narrow by country; transcript clues can be specific but noisy; phone tones identify the
network's national tone plan, and siren styles are only weak regional hints, since both can come from
films, TV, imported vehicles or the far end of an international call). Note contradictions and what extra
checks would confirm or refute each hypothesis.

Respond with ONLY a JSON object of the form:
{"hypotheses":[{"rank":1,"location":"...","granularity":"country|region|city|site","confidence":0.0,
"reasoning":"...","supporting_evidence":["..."],"conflicting_evidence":["..."]}],
"overall_assessment":"...","recommended_next_steps":["..."]}

FINDINGS:
"""


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {"raw": text}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"raw": text}


CLAUDE_CLI_TIMEOUT = int(os.getenv("OSINT_CLAUDE_CLI_TIMEOUT", "90"))
CLAUDE_API_TIMEOUT = 180


def claude_cli_path() -> str | None:
    """Path of the local Claude Code CLI, or None (set OSINT_DISABLE_CLAUDE_CLI=1 to ignore it)."""
    if os.getenv("OSINT_DISABLE_CLAUDE_CLI", "0") == "1":
        return None
    return shutil.which("claude")


def claude_backend() -> str | None:
    """'api' when ANTHROPIC_API_KEY is set, else 'cli' when the claude CLI is on PATH, else None."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return "api"
    if claude_cli_path():
        return "cli"
    return None


def claude_info() -> dict:
    b = claude_backend()
    return {"backend": b, "ready": b is not None,
            "detail": ("ANTHROPIC_API_KEY" if b == "api" else claude_cli_path() if b == "cli" else None)}


def run_claude_cli(prompt: str, model: str | None = None, timeout: float | None = None) -> str:
    """Run `claude -p <prompt>` non-interactively and return its stdout.

    stdin MUST be closed (DEVNULL): with an inherited/open stdin the CLI waits for piped input and hangs.
    """
    exe = claude_cli_path()
    if not exe:
        raise RuntimeError("claude CLI not found on PATH")
    cmd = [exe, "-p", prompt, "--output-format", "text"]
    if model:
        cmd += ["--model", model]
    timeout = timeout or CLAUDE_CLI_TIMEOUT
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"claude CLI did not answer within {timeout:.0f}s "
                           "(try `claude -p hi < /dev/null` in a terminal, or set ANTHROPIC_API_KEY)") from None
    except OSError as e:
        raise RuntimeError(f"could not run claude CLI: {e}") from e
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): "
                           f"{(proc.stderr or proc.stdout).strip()[:400]}")
    if not proc.stdout.strip():
        raise RuntimeError("claude CLI returned an empty answer")
    return proc.stdout


def claude_synthesis(report: dict, model: str | None = None, backend: str | None = None, timeout=None) -> dict:
    return _ask_claude(PROMPT + json.dumps(_slim(report), indent=1), model=model, backend=backend, timeout=timeout)


SPECIES_PROMPT = """You are an ornithologist helping an OSINT analyst. BirdNET identified the species below in the AUDIO of a
video, and the analyst has already removed the detections they judged wrong. Using your knowledge of each species'
breeding, wintering and migration ranges, habitat and vocal behaviour (song vs. call), make a judgement call about
where and in what season this recording was most likely made. Be as specific as the evidence honestly allows
(region, habitat, even a likely area), and say how confident you are.

The GBIF overlap tables are occurrence-record counts. They are biased toward well-birded places (e.g. California),
so use them as a range check, not a ranking. BirdNET scores under about 0.5 are often wrong: flag any kept species
that does not fit the rest of the assemblage as a likely misidentification. Sound events (gun, engine, siren, human
voice) are context about the setting, not species. If a month is given, use it; otherwise infer the likely season.

Respond with ONLY a JSON object of the form:
{"most_likely":{"location":"...","granularity":"country|region|site","confidence":0.0,"reasoning":"..."},
"alternatives":[{"location":"...","confidence":0.0,"reasoning":"..."}],
"season":"...","habitat":"...",
"species_notes":[{"species":"...","fit":"supports|neutral|conflicts","note":"..."}],
"caveats":["..."]}

EVIDENCE:
"""


def species_evidence(report: dict) -> dict:
    """Compact, species-only view of a run for the species judgement (uses the analyst's review if any)."""
    d = report.get("detectors") or {}
    bio = d.get("bioacoustics") or {}
    rev = bio.get("review") or {}
    bn = bio.get("birdnet") or {}
    keep = lambda xs: [{k: x.get(k) for k in ("common_name", "scientific_name", "detections", "max_confidence")}
                       for x in xs or []]
    species = rev.get("kept_species") if rev else [x for x in bn.get("species") or []
                                                      if x.get("scientific_name") != x.get("common_name")]
    regs = ((rev.get("regions") or {}).get("combined_regions")) or []
    combo = ((rev.get("gbif") if rev else bio.get("gbif")) or {}).get("combined_countries") or []
    enf = d.get("enf") or {}
    month = rev.get("month") or (report.get("options") or {}).get("month")
    return {
        "kept_species": keep(species),
        "manual_species": bio.get("manual_species") or [],
        "analyst_rejected_species": [x["common_name"] for x in rev.get("removed_species") or []],
        "sound_events": keep(rev.get("sound_events") if rev else bn.get("sound_events")),
        "month": month,
        "recording_start": (report.get("input") or {}).get("recording_start"),
        "gbif_state_province_overlap": [{k: r.get(k) for k in ("name", "country", "coverage", "typicality")}
                                        for r in regs[:15]],
        "gbif_country_overlap": [{k: c.get(k) for k in ("country", "coverage")} for c in combo[:10]],
        "mains_grid_hz": enf.get("nominal_frequency"),
    }


def species_judgement(report: dict, model: str | None = None, backend: str | None = None, timeout=None) -> dict:
    ev = species_evidence(report)
    if not ev["kept_species"] and not ev["manual_species"]:
        return {"status": "skipped", "reason": "No species left to judge."}
    res = _ask_claude(SPECIES_PROMPT + json.dumps(ev, indent=1), model=model, backend=backend, timeout=timeout)
    if res.get("status") == "ok":
        res["based_on"] = [x["common_name"] for x in ev["kept_species"]] + ev["manual_species"]
    return res


def _ask_claude(payload: str, model: str | None = None, backend: str | None = None, timeout=None) -> dict:
    backend = backend or claude_backend()
    if backend == "api":
        key = os.environ["ANTHROPIC_API_KEY"]
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=timeout or CLAUDE_API_TIMEOUT,
                       headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                       json={"model": model or DEFAULT_MODEL, "max_tokens": 2000,
                             "messages": [{"role": "user", "content": payload}]})
        r.raise_for_status()
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
        return {"status": "ok", "backend": "anthropic-api", "model": model or DEFAULT_MODEL, **_parse_json(text)}
    if backend == "cli":
        text = run_claude_cli(payload, model=model, timeout=timeout)
        return {"status": "ok", "backend": "claude-cli", **_parse_json(text)}
    return {"status": "skipped",
            "reason": "No Claude backend: install the `claude` CLI or set ANTHROPIC_API_KEY."}
