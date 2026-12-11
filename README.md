# osint-analyzier

Audio geolocation OSINT toolkit. Drop in a video or audio file and it pulls out audio clues about where (and sometimes when) it was recorded:

| Detector | What it does | Ready out of the box? |
|---|---|---|
| **ENF mains hum** | Welch PSD + harmonic-weighted SNR at 50/100/150/200 Hz vs 60/120/180/240 Hz → grid classification (50 / 60 / inconclusive) with a confidence score, a second-by-second ENF track, broad grid regions, and sliding-window Pearson correlation against a reference ENF CSV | ✅ |
| **Aircraft + open ADS-B** | Removes stationary hum, tracks moving narrowband harmonics in 30–500 Hz, flags downward Doppler sweeps (approach → recede), and estimates closest-approach time, Δf and source speed. Optionally queries **airplanes.live** and **OpenSky** near a candidate lat/lon and ranks nearby aircraft against each pass | ✅ (network needed for ADS-B) |
| **Bioacoustics** | **BirdNET** species detection (optional extra), a spectral bird-band fallback that always runs, and **GBIF** occurrence-by-country range lookups (cached) to see where the detected species overlap | ✅ fallback + GBIF · BirdNET is optional |
| **Speech / accent** | Local Whisper transcription (faster-whisper or openai-whisper), detected language + probability, timestamped segments, and heuristic clue extraction (places, currencies, regional slang, phone/address/postcode patterns) | optional extra |
| **Claude synthesis** | Sends the **structured findings only (never audio)** to Claude for ranked geolocation hypotheses. Uses `ANTHROPIC_API_KEY`, or the local `claude` CLI if you opt in with `OSINT_ALLOW_CLAUDE_CLI=1` | optional |

An offline rule-based summary (for example ENF grid ∩ species range) always runs, with or without Claude.

## Install

```bash
cd ~/dev/osint-analyzier
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e '.[dev]'          # core + tests
osint-analyzier doctor              # shows which detectors are ready
```

`ffmpeg` is required for video and compressed audio (`brew install ffmpeg`). Without it, plain `.wav` input still works.

### Optional extras

```bash
uv pip install -e '.[speech]'                    # faster-whisper
osint-analyzier setup-models --whisper base      # pre-download weights once (tiny/base/small/medium/large-v3)

uv pip install -e '.[birdnet]'                   # birdnetlib + TensorFlow (macOS) / tflite-runtime (Linux)

export ANTHROPIC_API_KEY=sk-ant-...              # enables --claude / the UI toggle
export OSINT_ALLOW_CLAUDE_CLI=1                  # alternative: use the local `claude -p` CLI (must work non-interactively)
export OSINT_CLAUDE_MODEL=claude-sonnet-4-5      # optional model override
export OPENSKY_CLIENT_ID=... OPENSKY_CLIENT_SECRET=...   # optional: historical OpenSky lookups
```

## CLI

```bash
osint-analyzier analyze video.mp4 --out report.json --html report.html
osint-analyzier analyze video.mp4 --lat 47.45 --lon -122.31 --radius-km 30 --adsb     # + live ADS-B correlation
osint-analyzier analyze clip.mov --species "Turdus merula" --month 5                   # manual GBIF range check
osint-analyzier analyze clip.mov --enf-reference grid_log.csv                           # ENF timestamp matching
osint-analyzier analyze clip.mov --claude                                               # Claude hypotheses
osint-analyzier analyze clip.mov --detectors enf,aircraft --offline                     # subset, no downloads

osint-analyzier web --port 8765          # local web UI at http://127.0.0.1:8765
osint-analyzier gbif "Turdus merula" "Corvus corax"
osint-analyzier adsb --lat 51.47 --lon -0.45 --radius-km 25
osint-analyzier enf-correlate runs/<run>/report.json reference.csv
osint-analyzier demo demo.wav            # synthetic 60 Hz hum + Doppler aircraft pass + chirps
osint-analyzier doctor
```

Each run writes `audio.wav`, `report.json`, and spectrogram PNGs to `runs/<name>-<timestamp>/` (or `--work-dir`):
`spectrogram_full.png`, `spectrogram_enf.png` (4×2 harmonic zoom grid), `enf_track.png`, `spectrogram_aircraft.png` (20–500 Hz, with detected passes marked), and `spectrogram_bird.png`.

### Reference ENF CSV format

Two columns, `timestamp,frequency`. Timestamps can be ISO-8601 (`2026-06-01T12:00:00Z`) or seconds. Public grid-frequency logs include national grid operators, UK National Grid ESO historic frequency data, and the FNET/GridEye data from the University of Tennessee. Resample to 1 Hz for best results.

## Web UI

`osint-analyzier web` opens a single-page app with:
- drag-and-drop upload and all of the CLI options
- a zoomable, pannable high-res spectrogram viewer (full / ENF zoom / ENF track / aircraft band / bird band) with a time/frequency cursor readout and aircraft-pass markers. Click a pass to zoom to it.
- a panel for each detector: ENF KPIs, track chart and reference-CSV upload; aircraft passes with an on-demand ADS-B query; BirdNET/GBIF with an ad-hoc species lookup; transcript and clues
- the combined geolocation summary, an "Ask Claude" button, and HTML/JSON report links

## How the detectors work and their limits

- **ENF**: a strong 50 or 60 Hz hum is solid evidence for the broad grid region. Battery-powered phones outdoors often capture no hum, so expect *inconclusive* in that case. To pin an exact time you need a reference log from the same synchronous grid that covers the recording window.
- **Aircraft**: Doppler ratio *r = f_approach / f_recede* gives *v ≈ c·(r−1)/(r+1)*. Live ADS-B snapshots only describe current traffic. They help with recent or live footage, or with learning typical traffic, aircraft types and approach paths over a candidate site.
- **Bioacoustics**: GBIF occurrence counts carry observer bias (lots of records from the US and Europe). Treat them as a range filter, not a probability.
- **Speech**: the clue extraction is heuristic. Always verify by hand.

## Development

```bash
pytest                 # unit + end-to-end tests (synthetic 60 Hz hum + Doppler pass)
pytest -m network      # live GBIF / airplanes.live smoke tests
```

Layout:

```
src/osint_analyzier/
  audio.py            ffmpeg extraction, WAV I/O, ffprobe metadata
  spectrogram.py      full / ENF / aircraft / bird spectrogram PNGs (+ axis metadata for the UI)
  synthetic.py        synthetic test signals
  pipeline.py         orchestration -> report.json
  synthesis.py        rule-based summary + optional Claude synthesis
  report.py           standalone HTML report
  cli.py              click CLI
  detectors/
    enf.py            grid classification, ENF track, reference correlation
    aircraft.py       Doppler pass detection
    adsb.py           airplanes.live / OpenSky clients + correlation
    bioacoustics.py   BirdNET wrapper + bird-band fallback
    gbif.py           GBIF species match + country facets (cached)
    speech.py         Whisper backends + geographic clue extraction
  web/app.py          FastAPI backend
  web/static/         single-page frontend (index.html, app.js, style.css)
tests/                pytest suite
```
