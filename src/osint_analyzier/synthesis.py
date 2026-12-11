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
    combo = ((bio.get("gbif") or {}).get("combined_countries")) or []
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
    if (bio.get("birdnet") or {}).get("detections"):
        bio["birdnet"]["detections"] = bio["birdnet"]["detections"][:40]
    sp = r.get("detectors", {}).get("speech") or {}
    sp.pop("segments", None)
    if sp.get("transcript") and len(sp["transcript"]) > 6000:
        sp["transcript"] = sp["transcript"][:6000] + "…"
    r.pop("spectrograms", None)
    return r


PROMPT = """You are an OSINT geolocation analyst. Below are structured findings extracted from the AUDIO of a video
(ENF mains-hum analysis, BirdNET/GBIF bioacoustics, speech/transcript clues, aircraft Doppler + ADS-B). Combine them
into ranked geolocation hypotheses. Weigh reliability (ENF grid classification is strong evidence for broad region;
species ranges narrow by country; transcript clues can be specific but noisy). Note contradictions and what extra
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
    backend = backend or claude_backend()
    payload = PROMPT + json.dumps(_slim(report), indent=1)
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
