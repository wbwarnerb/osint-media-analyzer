# Choosing an AI backend

Use **Analysis backend** at the top of the web app. The choice applies to new analyses and actions on saved runs, including vision, business lookup, species interpretation, translation and evidence synthesis. Reloading restores Claude. The tool checks configuration locally. An installed CLI still needs a working login.

| Choice | Setup | Model override |
|---|---|---|
| Claude (default) | Set ANTHROPIC_API_KEY or sign in with the Claude CLI | OSINT_CLAUDE_MODEL for API or --ai-model |
| OpenAI API | Set OPENAI_API_KEY in the server environment | OSINT_OPENAI_MODEL defaults to gpt-5.4-mini |
| Codex CLI | Install a recent codex with exec, --image, --ignore-user-config and --ephemeral, then run codex login | OSINT_CODEX_MODEL, otherwise CLI default |

Restart the server after changing environment variables. The OpenAI adapter uses the [Responses API](https://developers.openai.com/api/docs/guides/images-vision) with store disabled. [Codex CLI](https://developers.openai.com/codex/cli/reference) runs in a temporary directory with a read-only sandbox, no approval requests, shell disabled and web search disabled. Use a trusted installation. All three choices involve external services. No provider failover occurs.

```bash
osint-analyzier doctor
osint-analyzier web
osint-analyzier analyze film.mp4 --ai --ai-backend codex
osint-analyzier analyze film.mp4 --ai --ai-backend openai --ai-model gpt-5.4-mini
```

The CLI examples send structured analysis only. Use the web Visuals tab to select images. **Rank locally + OCR** scores text, sharpness, proximity to events and diversity. The initial review selects up to six images. On the Visuals tab, explicit larger selections generate one request per six images plus a consolidation request. A business lookup may follow. Each request may incur charges. Geocoding may send a place description to OpenStreetMap.

Structured findings can include entire transcripts, place names, phone numbers, source metadata, OCR, GPS and analyst notes. No raw audio is attached. Very large reports can exceed the provider context limit. Use a shorter clip if needed. A synthesis requested during ingestion precedes later frame selection. Run AI again after vision or after changing the evidence. The API keeps the legacy `claude` result key, `--claude` alias and `/claude` endpoint for compatibility. Use form field `ai_backend` for ingestion and query parameter `provider` for subsequent AI actions. Valid values are claude, openai and codex.

## Local analysis

The example below uses downloaded weights and disables remote enrichments. The offline flag controls model and grid downloads. GBIF, ADS-B, AI, web media inputs and geocoding have separate network behavior.

```bash
osint-analyzier analyze file.mp4 --offline --no-gbif --no-enf-match --no-adsb --enhance --multilingual --local-translation
```

Quick uses Whisper base, Standard uses medium and Deep uses large-v3. The default remains base pending evaluation. Set --whisper-model to change it. The speech extra supplies faster-whisper. Use setup-models --whisper medium before offline use. English translation is a second Whisper pass aligned by overlap. Translation, language-switch detection, word timings and scores require faster-whisper. Word color flags scores below 0.55. Click a word to listen. Speaker labels are anonymous and can be wrong during overlap. The enhanced pass uses FFmpeg filtering. Left, right and difference tracks require stereo input. The original mono analysis remains the source for hum and other detectors.

Optional integrations read trusted local files. Run commands from the repository root. Model weights and indexes under .models are excluded from Git.

| Integration | Local setup |
|---|---|
| [YAMNet](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio) | Install the environment extra or use an existing TensorFlow installation. Extract the [model archive](https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed) into .models/yamnet or set OSINT_YAMNET_DIR to the folder containing saved_model.pb and assets. |
| [GeoNames](https://www.geonames.org/export/) and GTFS | Build the SQLite index below. OSINT_PLACES_DB overrides .models/cities.sqlite. GeoNames data © GeoNames contributors, CC BY 4.0. Preserve attribution when sharing derived results. |
| Place entities and dialing regions | Install the places extra. Set OSINT_NER_MODEL to a local spaCy pipeline with named entity recognition. International numbers use phonenumbers when installed. |
| [Speaker separation](https://huggingface.co/pyannote/speaker-diarization-community-1) | Install the speakers extra on supported Python versions. Obtain the gated model under its terms and point OSINT_DIARIZATION_MODEL at the local directory. Enable --diarize. |
| OCR and QR | Install Tesseract with desired language packs. OSINT_OCR_LANGS accepts eng+spa or other installed combinations. Alternatively install the ocr extra and set OSINT_EASYOCR_LANGS to comma-separated codes with weights already cached. The vision extra enables QR decoding during local ranking. QR contents are treated as text. |
| Reference sounds | Set OSINT_SOUND_LIBRARY to a directory of labeled mono WAV files between 0.5 and 60 seconds. The strongest normalized waveform match above 0.75 per file appears in the timeline. Document provenance separately. A reused jingle cannot establish a location. |
| Additional grids | Point OSINT_ENF_REFERENCES at a directory of timestamp,frequency CSVs or reference WAV recordings. Results appear in detectors.enf.library. Drift trials on tracks of at least 600 seconds remain exploratory. |
| Weather and sun | Supply candidate coordinates and recording time. OSINT_WEATHER_CSV accepts utc,lat,lon,description columns. The check uses one nearby observation within 25 km and an hour of clip start. Shadow estimates assume level ground and a vertical object. |

```bash
mkdir -p .models
# Unzip a GeoNames city file and optionally a transit agency's GTFS feed first.
python -m osint_analyzier.detectors.places .models/cities.sqlite --geonames cities15000.txt
python -m osint_analyzier.detectors.places .models/cities.sqlite --stops stops.txt
```

## Interpreting results

- The evidence timeline uses clip-relative time. Provide the start of the full recording in UTC. Container creation times may reflect export. Historical aircraft comparison checks up to 30 snapshots, approximate sound delay and time residuals. Without event timing the tool provides a snapshot only.
- BirdNET discovery ignores candidate coordinates. Use --verify-birds for a constrained check. The summary excludes filtered birds from independent location ranking. Occurrence data reflects reporting effort and species counts can be biased.
- OCR and speech may agree because of subtitles. Transit and broadcast mentions are text patterns. Geographic matches are alternatives to verify. Language and dialect terms are weak clues.
- Repeated blocks, abrupt levels, hum jumps and stream duration differences are review markers. Compression, silence, narration or recording conditions can cause them. The flicker check requires over 240 fps. Neither a marker nor its absence authenticates a recording.
- Scores rank leads. They have not been calibrated as probabilities. The app does not identify speakers, infer nationality from accent, authenticate synthetic voices or supply a curated library of local sounds.

## Evaluation

Run `python docs/benchmark.py labels.jsonl` on independently labeled reports. One example row follows.

```json
{"report":"trial/report.json","transcript":"We are in London","places":["London"],"city":"London","country":"United Kingdom"}
```

Paths are relative to the manifest. Omit unavailable annotations. Place precision and recall compare distinct transcript mentions. Word error uses case-folded word tokens, so numeric spelling and languages without spaces need additional review. Top-three matching uses literal place names from AI location strings or flattened local candidates. Keep model comparisons on identical, independently sourced media. Include negatives, silent clips, noise, code switching, edits and misleading place mentions.

## Lip reading

The detector runs locally on CPU with FFmpeg, MediaPipe Face Landmarker and [Auto-AVSR visual CTC](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). The English weights are for non-commercial research only. They are installed separately in `.models/lipreading` by default. Setup needs internet access. Once installed, local video inference works offline.

| `--lipreading` | What you get |
|---|---|
| `off` | Default. No face processing. |
| `visual` | English guesses from the video alone, including silent or dubbed material. Independently enabled audio detectors still run on files with sound. |
| `compare` | Independent visual guesses alongside overlapping Whisper text, with word overlap and a timing hint where possible. |
| `assisted` | Adds a second decode biased toward high-scoring Whisper words near their timestamps. This guess depends on the audio. |
| `auto` | Uses hints if available, otherwise falls back to comparison or visual only. |

Enable Speech with faster-whisper to supply word timings. Assisted mode falls back like auto if timestamps are unavailable. Except in visual mode, a known non-English audio language skips analysis. Silent or unidentified speech can still produce plausible English guesses in the wrong language.

The worker samples 25 frames per second, tracks up to four faces at once and processes windows of up to ten seconds. Small, tilted, blurred, intermittent or nearly motionless mouths can yield no text. Track numbers are temporary and may switch when faces cross or the camera cuts. Word overlap measures sequence similarity. Token scores describe the decoder output. Neither measures transcription accuracy. A positive timing hint means sound energy followed mouth movement. Music, editing and other speakers can distort it. Disagreement alone cannot establish dubbing or manipulation.

The web app retains the source media in the run directory. The JSON report includes timestamps, tentative text and sampled mouth positions for replay. Mouth crops stay in memory. Browser zoom uses the original video. Optional AI synthesis receives structured findings including text guesses, with mouth positions removed. Visual frame analysis is a separate action. Lip-reading guesses never contribute to the local place scoring or speech/OCR cross-checks.
