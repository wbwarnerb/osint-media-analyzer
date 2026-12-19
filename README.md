# osint-analyzier

Audio and visual geolocation OSINT toolkit. Drop in a video, an audio file, screengrabs, or a YouTube or Instagram link, and it pulls out clues about where (and sometimes when) it was recorded. It runs as a local web app or from the command line.

![Results dashboard with Codex CLI selected, a 50 Hz mains hum detection and a map of candidate regions](docs/dashboard.jpg)

*The dashboard compares electrical hum with places mentioned in a synthetic recording. The 100% score applies to the 50 Hz signal. It does not establish which country the recording came from.*

**Quick start** (after [installing](#install)):

```bash
osint-analyzier web            # opens http://127.0.0.1:8765 in your browser
```

**Choose Claude, OpenAI API or Codex CLI** in the header. Claude remains the default. See the [backend and detector guide](docs/analysis.md) for installation, offline processing, privacy, evaluation and reference data.

## What it looks for

| Detector | What it does | Ready out of the box? |
|---|---|---|
| **ENF mains hum** | Welch PSD + harmonic-weighted SNR at 50/100/150/200 Hz vs 60/120/180/240 Hz → grid classification (50 / 60 / inconclusive) with a confidence score, a second-by-second ENF track combined from every strong harmonic, then **which grid and when**: the track is matched against public second-by-second grid logs (Great Britain from NESO, Nordic from Fingrid) to give the grid and the recording's start time, or against any reference CSV you supply | ✅ (network for grid logs) |
| **Aircraft + open ADS-B** | Removes stationary hum, tracks moving narrowband harmonics in 30–500 Hz, flags downward Doppler sweeps (approach → recede), and estimates closest-approach time, Δf and source speed. Optionally queries **airplanes.live** and **OpenSky** near a candidate lat/lon and ranks nearby aircraft against each pass | ✅ (network needed for ADS-B) |
| **Bioacoustics** | **BirdNET** species detection (optional extra), a spectral bird-band fallback that always runs, and **GBIF** occurrence-by-country range lookups (cached) to see where the detected species overlap | ✅ fallback + GBIF · BirdNET is optional |
| **Environmental sounds** | Local YAMNet timeline and optional reference WAV matching | Requires local model or references |
| **Continuity and context** | Repeated audio, abrupt changes, stream timing, high-rate lighting flicker, candidate sun and weather checks | Some checks need coordinates, dates or observations |
| **Lip reading** | Experimental English visual transcription of video, including silent clips. Compare with Whisper and replay individual face tracks with a magnified mouth view. | [Optional setup](#lip-reading) · non-commercial research only |
| **Speech / dialect terms** | Local Whisper transcription (faster-whisper or openai-whisper), detected language + probability, timestamped segments, and heuristic clue extraction (places, currencies, regional slang, phone/address/postcode patterns) | optional extra |
| **Sirens & phone tones** | Finds steady, pure tones and matches their frequencies and on/off cadence to national telephone tone plans (ITU-T E.180: NANP, UK double-ring, CEPT 425 Hz, French, Russian, Japanese, Chinese, Indian). Tracks the dominant pitch in 300–2500 Hz to classify sirens as hi-lo two-tone (with an interval hint) or wail / yelp / phaser sweeps | ✅ |
| **Visuals (screengrabs / video frames)** | Web UI *Visuals* tab, or an images-only run from the *Screengrabs* input tab. Adds images by upload or grabs frames from the run's video (at given times, every N s, or on scene changes; YouTube runs download the ≤720p video stream on first use). Then: EXIF GPS/time → OCR (tesseract, if installed) → AI vision clue extraction (text, businesses, road-sign conventions, plates, architecture, vegetation, driving side → country / region / place guess) → business location (the selected model is asked, text only, where in the assumed city the businesses seen together are, with coordinates; runs automatically after the analysis) and an OpenStreetMap lookup to pin the place guess → Street View / Mapillary / OSM links to verify. People are never identified | ✅ (AI + network for steps 3–4) |
| **AI synthesis** | Sends the **structured findings only (never audio)** to the selected backend for ranked geolocation hypotheses. Claude uses `ANTHROPIC_API_KEY` if set, otherwise the local `claude` CLI (Claude Code) automatically whenever it is on `PATH` | ✅ when a backend is configured |

An offline rule-based summary (for example ENF grid ∩ species range) always runs, with or without AI.

## Install

```bash
git clone https://github.com/wbwarnerb/osint-media-analyzer.git
cd osint-media-analyzer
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

export ANTHROPIC_API_KEY=sk-ant-...              # optional: use the API instead of the CLI
# no variable needed for the local `claude` CLI: it is used automatically when on PATH and no API key is set
export OSINT_DISABLE_CLAUDE_CLI=1                # optional: ignore the CLI even if installed
export OSINT_CLAUDE_CLI_TIMEOUT=90               # optional: seconds to wait for `claude -p` (default 240)
export OSINT_CLAUDE_MODEL=claude-sonnet-4-5      # optional model override
export OPENSKY_CLIENT_ID=... OPENSKY_CLIENT_SECRET=...   # optional: historical OpenSky lookups
```

### Lip reading

Lip reading estimates spoken English from mouth movements, even in silent video. It runs locally and starts **off**. The [Auto-AVSR model weights](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) are restricted to **non-commercial research**.

#### Set up the local model

Run these commands from the project directory. The installer uses `uv` to create a separate Python 3.12 environment and verifies the downloaded files. If you start the app elsewhere, set `OSINT_LIPREADING_DIR` to the same absolute path for setup and analysis.

```bash
osint-analyzier setup-lipreading
osint-analyzier doctor
osint-analyzier web
```

#### Choose a mode

In **New analysis**, select a video file or link. Start with a short, well-lit clip where the speaker faces the camera. Below **3 · What to listen for**, find the amber **4 · Lip reading** panel and turn on **Read lips in video**. Keep **Speech** enabled for Whisper comparisons or audio hints.

![Lip reading switched on with Compare with audio selected and Local model ready displayed](docs/lip-reading.jpg)

| Lip reading mode | When to use it | CLI value |
|---|---|---|
| **Automatic** | Use Whisper hints when available, compare transcripts when only text is available, or use video alone for silent clips. | `auto` |
| **Visual only** | Read lips without audio hints, even if the soundtrack is dubbed. Other enabled audio detectors still run. | `visual` |
| **Compare with audio** | Check the independent visual guess against Whisper for the same time window. | `compare` |
| **Audio-assisted** | See the original guess alongside a second version guided by timed Whisper words when available. | `assisted` |

Select **Analyze**. For YouTube links, the app downloads the video stream when lip reading needs it. You can leave frame grabbing set to **No frames**.

#### Review the result

In **Visible speech**, choose a face track and select a timestamp to replay that segment with a magnified view of the mouth. Replay starts at half speed and requires a browser that supports the video codec. Track numbers apply only to that run and can change across camera cuts.

![A 4.6-second segment for Face 1 showing partial agreement between the visual guess and overlapping audio](docs/lip-comparison.jpg)

*The app reports 87% word overlap, but only Whisper picked up “Disneyland.” The percentage measures how closely the word sequences match. Transcript accuracy and recording location both need separate verification.*

Verify names, numbers and places independently. An audio-assisted guess uses Whisper as input, so agreement with Whisper adds no independent evidence. See [privacy and limitations](docs/analysis.md#lip-reading) before sharing results.

#### Command-line examples

```bash
osint-analyzier analyze interview.mp4 --detectors speech --lipreading compare --duration 30
osint-analyzier analyze silent.mp4 --lipreading visual --duration 30 --offline
```

## CLI

```bash
osint-analyzier analyze video.mp4 --out report.json --html report.html --pdf report.pdf
osint-analyzier report runs/<run-id> --pdf share.pdf   # re-render the report for a saved run
osint-analyzier analyze video.mp4 --lat 47.45 --lon -122.31 --radius-km 30 --adsb     # + live ADS-B correlation
osint-analyzier analyze clip.mov --species "Turdus merula" --month 5                   # manual GBIF range check
osint-analyzier analyze clip.mov --enf-reference grid_log.csv                           # ENF timestamp matching
osint-analyzier analyze clip.mov --claude                                               # Claude hypotheses
osint-analyzier analyze --url 'https://youtu.be/VIDEO_ID' --start 30 --duration 60   # YouTube audio (yt-dlp + ffmpeg)
osint-analyzier analyze clip.mov --detectors enf,aircraft --offline                     # subset, no downloads

osint-analyzier web --port 8765          # local web UI at http://127.0.0.1:8765
osint-analyzier gbif "Turdus merula" "Corvus corax"
osint-analyzier adsb --lat 51.47 --lon -0.45 --radius-km 25
osint-analyzier enf-match runs/<run> --from 2026-09-01 --to 2026-09-30   # search GB/Nordic grid logs for a saved run
osint-analyzier enf-correlate runs/<run>/report.json reference.csv
osint-analyzier demo demo.wav            # synthetic 60 Hz hum + Doppler aircraft pass + chirps
osint-analyzier doctor
```

Each run writes `audio.wav`, `report.json`, and spectrogram PNGs to `runs/<name>-<timestamp>/` (or `--work-dir`):
`spectrogram_full.png`, `spectrogram_enf.png` (4×2 harmonic zoom grid), `enf_track.png`, `spectrogram_aircraft.png` (20–500 Hz, with detected passes marked), and `spectrogram_bird.png`.

### When and where from the mains hum (grid-log matching)

Every synchronous grid's frequency wanders by a few hundredths of a hertz, and at any moment the wander is identical everywhere on that grid. A recording that picked up mains hum carries a copy of that wander, so comparing it with published grid logs can tell you which grid it came from and when it was recorded.

When the hum is 50 Hz, each analysis automatically searches the grids that publish free second-by-second logs:

| Grid | Covers | Source | Published |
|---|---|---|---|
| Great Britain | England, Scotland, Wales | [NESO system frequency](https://www.neso.energy/data-portal/system-frequency-data) (1 s, UTC) | about a month after the month ends |
| Nordic | Norway, Sweden, Finland, eastern Denmark | [Fingrid dataset 339](https://data.fingrid.fi/en/datasets/339) (10 Hz) | about 2-3 months after |

- **Search window:** by default the 30 days before a YouTube/Instagram upload, or ±2 days around a file's recorded time. Set it yourself with *Grid-log search from/to* in the web app, `--enf-from/--enf-to` on `analyze`, or `--from/--to` on `enf-match` (up to 92 days).
- **Downloads:** about 70 MB per grid per month, cached day by day in `~/.cache/osint-analyzier/enf` (`OSINT_ENF_CACHE` to move it). Only the month is requested; nothing about the recording is sent. `--offline` or `--no-enf-match` turns it off. The Nordic archives are `.7z`: macOS `tar` opens them; elsewhere install 7-Zip or `py7zr`.
- **How a match is judged:** every second in the window is scored by how far the clip's frequencies are from the log's. A real match sits within the measurement noise (a few mHz). What separates it from luck is that the *next-best* time, at least a clip-length away, fits clearly worse. The result is one of:
  - **Match**: fits within noise, the next-best time fits at least 1.8× worse, and at least 3 minutes of hum.
  - **Possible**: the same with 1.5× and 90 s or more. Treat the time as a lead.
  - **Ambiguous**: fits closely at several times.
  - **Too short**: under 60 s of hum. Grid frequency wanders like a random walk, so short clips fit many moments by chance. It still says if nothing in a grid even comes close, which counts against that grid.
  - **Too noisy**, **No match** (wrong grid or outside the dates) and **No data** (the month isn't published yet).
- **Calibration:** on real GB and Nordic logs, planted 75-240 s clips were found to the exact second on the right grid, and the other grid came back as no match. Time-reversed decoys, which can't be real matches, never reached the match threshold.
- **Not covered:** Continental Europe, Ireland, the Baltic/Russian grid, India, China, Australia, Japan and every 60 Hz grid have no free second-by-second log we can fetch. Upload a reference CSV for those (below).

### Reference ENF CSV format

Two columns, `timestamp,frequency`. Timestamps can be ISO-8601 (`2026-06-01T12:00:00Z`) or seconds. Public grid-frequency logs include national grid operators, UK National Grid ESO historic frequency data, and the FNET/GridEye data from the University of Tennessee. Resample to 1 Hz for best results.

## Web app

The web app is the easiest way to use the toolkit. It runs entirely on your machine and serves its own assets, so it works offline (only YouTube/Instagram downloads, ADS-B, GBIF, OpenStreetMap and AI providers need the network).

### Run it

```bash
cd osint-media-analyzer                # the folder you cloned into
source .venv/bin/activate              # or prefix the commands below with `uv run`
osint-analyzier web                    # http://127.0.0.1:8765, opens your browser
```

| Option | Default | What it does |
|---|---|---|
| `--port` | `8765` | Port to listen on. Pick another if 8765 is taken, e.g. `osint-analyzier web --port 8766` |
| `--host` | `127.0.0.1` | Address to bind. The default keeps the app reachable only from this computer. Use `0.0.0.0` only on a network you trust: there is no login |
| `--open / --no-open` | `--open` | Open the browser automatically |

Stop it with **Ctrl+C**. Runs are saved to `./runs/` (set `OSINT_ANALYZIER_RUNS` to use another folder), so they are still there next time you start the app.

### Using it

![New analysis screen with Claude selected, three media sources, frame sampling options, seven audio detector switches and the optional lip reading panel](docs/new-analysis.jpg)

*Choose a source, select the frames to capture and turn individual detectors on or off. The optional [Lip reading](#lip-reading) panel sits below the audio detectors. The **Analysis backend** menu switches between Claude, OpenAI API and Codex CLI.*

1. **Pick an input** from the three tabs:
   - **⬆ Upload audio / video**: drag and drop or browse (.wav .mp3 .m4a .aac .ogg .opus .flac .mp4 .mov .webm .mkv …).
   - **▶ Video link**: a YouTube link (watch, youtu.be, Shorts, live) or an Instagram post or reel (see [Instagram links](#instagram-links)). Links are strictly validated and rebuilt from the video id, so playlists and other sites are refused.
   - **🖼 Screengrabs**: images only, for a run that is purely visual geolocation.
2. **Set options** if you need them: which detectors to run, clip start and duration, a candidate lat/lon/radius for ADS-B, the recording time, a species list, the Whisper model, an ENF reference CSV, and whether to request AI synthesis.
3. **Watch it run**: the job moves through queued → downloading → analysing, with a live progress log.
4. **Read the results**. For [lip reading](#review-the-result), check **Visible speech** above the timeline. The two tabs provide more detail.
   - **🔊 Audio**: an audio player where every ▶ timestamp (aircraft passes, bird detections, transcript lines) jumps there and plays. The spectrogram viewer (full band, ENF zoom, ENF track, aircraft 20–500 Hz, bird band) has scroll-zoom, drag-pan and a time/frequency readout, and clicking it also seeks. Panels cover the geolocation summary, AI synthesis, ENF, aircraft + ADS-B, bioacoustics + GBIF, speech with translation, sirens and phone tones, and the YouTube or Instagram metadata (labelled as poster-supplied, not derived from the analysis).
   - **🖼 Visuals**: add screengrabs or **Grab frames** from the run's video, at chosen times (e.g. `27 28 29`), every N seconds, or on scene changes. **Analyse** reads EXIF, runs OCR, asks the selected model for clues and searches OpenStreetMap for places where the visible businesses sit together, with Street View and Mapillary links to check them. People in images are never identified.
5. **Share it**: **📄 Open report**, **⬇ PDF**, **⬇ HTML** or **⬇ JSON** (see [Shareable report](#shareable-report) and [example reports](samples/)).

![Aircraft spectrogram showing three frequency traces bending downward near the 30-second mark](docs/aircraft-spectrogram.jpg)

*In the **Aircraft 20–500 Hz** view, the three curves drop in pitch as the simulated aircraft passes the microphone. Click a point on the spectrogram to hear that moment.*

The **Past runs** sidebar lists everything in `runs/`, including runs made with the CLI, with badges for the source (Instagram, YouTube), the ENF result and the number of images. Click one to reopen it, or re-run AI on it.

### Instagram links

The **▶ Video link** tab (and `analyze --url`) also takes a single Instagram post or reel: `instagram.com/reel/…`, `/p/…` or `/tv/…`. Profiles and stories aren't supported.

- **Reel or video post:** the video is downloaded with its audio and goes through every audio detector. The file is kept, so **Grab frames** in Visuals works without another download.
- **Photo or carousel post:** the images, up to 20, are added straight to Visuals as an images-only run. In a mixed carousel, the first video is analysed and the photos go to Visuals.
- **Video with no sound track:** it becomes a frames-only run, and the report says why.
- The caption, account and date are shown as poster-supplied metadata. Treat them as claims, not findings.

Downloads are **anonymous by default**, which works for many public posts. Instagram often asks for a login, especially after several anonymous requests. To use your own Instagram session, opt in when you start the app:

```bash
OSINT_INSTAGRAM_COOKIES_FROM_BROWSER=chrome uv run osint-analyzier web --open     # read the cookies from Chrome
OSINT_INSTAGRAM_COOKIES=~/insta-cookies.txt uv run osint-analyzier web --open    # or use a Netscape cookies.txt file
```

Either way, the requests are made as your account. Images are only fetched from Instagram's own CDN hosts.

### Shareable report

The report is a single self-contained HTML file: spectrograms, the ENF track and every screengrab or video frame are embedded, so it can be emailed or attached as one file. It opens with a bottom-line summary and headline tiles, then the ranked hypotheses, AI synthesis, visual geolocation (images, clues, OSM candidates with Street View/Mapillary links), speech, wildlife, tones/sirens, aircraft, ENF, the full spectrogram and the source, with the transcript (plus English translation) and methods in appendices. Large spectrograms are re-encoded as JPEG to keep the file to a few MB. PDF export prints the same page with a local headless Chrome, Chromium or Edge using a throwaway profile; set `OSINT_CHROME` to choose the browser. Without one, use the report's **Print / Save as PDF** button.

### Web API

Web API (all under `/api`): `POST /analyze` (multipart file), `POST /analyze-url` (form `url`), `GET /runs`, `/runs/{id}`, `/runs/{id}/status`, `/runs/{id}/audio`, `/runs/{id}/report.html` (`?download=1` to save), `/runs/{id}/report.pdf`, `/runs/{id}/files/{name}`, `POST /runs/{id}/claude`, `/capabilities`.

## How the detectors work and their limits

- **ENF**: a strong 50 or 60 Hz hum is solid evidence for the broad grid region. Battery-powered phones outdoors often capture no hum, so expect *inconclusive* in that case. To pin the grid and the time, the hum is matched against grid logs (see *When and where from the mains hum*); clips under a minute cannot be timestamped. A tone near 50/60 Hz is rejected as mains hum if it sits more than 0.2 Hz off nominal, its harmonics disagree, or its track is erratic, so motors and fans no longer pass as a grid. Reference matching is skipped for unreliable tracks (`enf-correlate --force` overrides) and reports distinct candidate times with `margin_r`, the lead of the best over the runner-up. Treat a small margin or a clip under about 2 minutes as ambiguous.
- **Aircraft**: Doppler ratio *r = f_approach / f_recede* gives *v ≈ c·(r−1)/(r+1)*. Live ADS-B snapshots only describe current traffic. They help with recent or live footage, or with learning typical traffic, aircraft types and approach paths over a candidate site.
- **Bioacoustics**: GBIF occurrence counts carry observer bias (lots of records from the US and Europe). Treat them as a range filter, not a probability.
- **Speech**: the clue extraction is heuristic. Always verify by hand.
- **Visuals**: business locations come from the selected model’s knowledge, not a live map search, so treat them as leads and verify each spot in Street View or Mapillary; chains present in many places only help in combination. Images go to the selected provider only when you click *Analyse*; the business lookup sends only the city, the names and the text read from signs, and the place-guess lookup sends only the place text to OpenStreetMap.
- **Translation**: non-English transcripts get a *Translate to English* button in the speech card (selected AI, segment by segment). Hover a line for its translation or click ▸ EN to expand it; the English text is also passed to AI synthesis.
- **Claude CLI**: calls run as a plain completion (no tools except Read for images, no MCP servers, no project context) at `OSINT_CLAUDE_EFFORT` (default `medium`) with a `OSINT_CLAUDE_CLI_TIMEOUT` of 240 s.
- **Sirens & phone tones**: a matched tone plan is a strong clue for which phone network generated the tone. That can be the far end of an international call, and films, TV and games reuse these sounds. Siren styles are only weak regional hints: wail/yelp is common far beyond North America, and the hi-lo interval hints (fourth ≈ German Martinhorn, whole tone ≈ French "pin-pon") vary by service. Tones too quiet to read the cadence are reported as nothing rather than a guess, and single engine revs are not counted as sirens. In synthetic tests a ringback was still read correctly at about −9 dB broadband SNR, and below that it drops out instead of being mislabelled.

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
  synthesis.py        rule-based summary + optional AI synthesis
  instagram.py        Instagram post/reel ingestion (yt-dlp, opt-in cookies)
  report.py           shareable HTML report + PDF via headless Chrome
  cli.py              click CLI
  detectors/
    enf.py            grid classification, multi-harmonic ENF track, reference CSV correlation
    enf_grids.py      GB (NESO) / Nordic (Fingrid) grid-log download + per-day cache
    enf_match.py      grid-log search: which grid and when, with calibrated verdicts
    aircraft.py       Doppler pass detection
    adsb.py           airplanes.live / OpenSky clients + correlation
    bioacoustics.py   BirdNET wrapper + bird-band fallback
    gbif.py           GBIF species match + country facets (cached)
    speech.py         Whisper backends + geographic clue extraction
  web/app.py          FastAPI backend
  web/static/         single-page frontend (index.html, app.js, style.css)
tests/                pytest suite
```
