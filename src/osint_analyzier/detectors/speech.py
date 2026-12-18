"""Detector 3: speech / language / ambient transcription + geographic clue extraction.

Backends (auto-detected, all optional): faster-whisper (preferred) -> openai-whisper.
Clue extraction works on any transcript text, so it is testable without models.
"""
from __future__ import annotations

import importlib.util
import os
import re
from collections import Counter

from . import places, listening

INSTALL_HINT = ("Speech transcription is optional. Enable it with:  uv pip install -e '.[speech]'  then "
                "pre-download weights with:  osint-analyzier setup-models --whisper base")

LANGUAGE_REGIONS = {
    "en": "US, UK, Canada, Australia, NZ, Ireland, India, South Africa, Nigeria, Philippines…",
    "es": "Spain, Mexico, Central & South America, US Hispanic communities",
    "pt": "Brazil, Portugal, Angola, Mozambique", "fr": "France, Belgium, Switzerland, Quebec, West/Central Africa",
    "de": "Germany, Austria, Switzerland", "it": "Italy, Switzerland (Ticino)", "nl": "Netherlands, Belgium (Flanders)",
    "ru": "Russia, Belarus, Kazakhstan, Central Asia, Baltic minorities", "uk": "Ukraine", "pl": "Poland",
    "ar": "Middle East & North Africa", "fa": "Iran, Afghanistan (Dari), Tajikistan", "tr": "Turkey, Cyprus",
    "he": "Israel", "hi": "India", "ur": "Pakistan, India", "bn": "Bangladesh, West Bengal",
    "zh": "China, Taiwan, Singapore, Malaysia", "ja": "Japan", "ko": "South Korea, North Korea",
    "vi": "Vietnam", "th": "Thailand", "id": "Indonesia", "ms": "Malaysia, Brunei, Singapore",
    "tl": "Philippines", "sw": "Kenya, Tanzania, Uganda", "el": "Greece, Cyprus", "sv": "Sweden, Finland",
    "no": "Norway", "da": "Denmark", "fi": "Finland", "cs": "Czechia", "hu": "Hungary", "ro": "Romania, Moldova",
}

CURRENCIES = [
    (r"\$\s?\d|\bdollars?\b|\bbucks\b", "dollar (US/CA/AU/NZ/SG/HK…)"),
    (r"£\s?\d|\bpounds?\b(?!\s+of)|\bquid\b|\bpence\b|\bquids\b", "pound sterling (UK)"),
    (r"€\s?\d|\beuros?\b|\bcents?\b(?=.*€)", "euro (Eurozone)"),
    (r"¥\s?\d|\byen\b", "yen (Japan)"), (r"\byuan\b|\brenminbi\b|\bRMB\b", "yuan (China)"),
    (r"₹\s?\d|\brupees?\b|\blakhs?\b|\bcrores?\b", "rupee (India/Pakistan/Sri Lanka/Nepal)"),
    (r"\bpesos?\b", "peso (Mexico/Argentina/Colombia/Chile/Philippines…)"), (r"\breais\b|\breal\b(?=\s+\d)", "real (Brazil)"),
    (r"\brand\b(?=\s|$)", "rand (South Africa)"), (r"\bfrancs?\b", "franc (Switzerland/West-Central Africa)"),
    (r"\broubles?\b|\brubles?\b", "ruble (Russia/Belarus)"), (r"\bhryvnias?\b", "hryvnia (Ukraine)"),
    (r"\bzloty\b|\bzłoty\b", "złoty (Poland)"), (r"\bkronor\b|\bkroner\b|\bkrona\b|\bkrone\b", "krona/krone (Nordics)"),
    (r"₩\s*\d+|\b\d+\s+won\b", "won (Korea)"), (r"\bbaht\b", "baht (Thailand)"), (r"\bdirhams?\b", "dirham (UAE/Morocco)"),
    (r"\briyals?\b", "riyal (Saudi Arabia/Qatar/Oman/Iran)"), (r"\bshekels?\b", "shekel (Israel)"),
    (r"\bnaira\b", "naira (Nigeria)"), (r"\bshillings?\b", "shilling (Kenya/Uganda/Tanzania)"),
    (r"\blira\b", "lira (Turkey)"),
]

REGIONAL_TERMS = {
    r"\by'?all\b": "US South", r"\bfixin'? to\b": "US South", r"\bwicked\b(?= \w+)": "New England (US)",
    r"\byinz\b": "Pittsburgh (US)", r"\byou guys\b": "North America", r"\bbodega\b": "New York City",
    r"\bthe 4[0-9]{2}\b": "US/Canada area-code reference", r"\bpop\b(?= machine| can)": "US Midwest/Canada",
    r"\beh\b": "Canada", r"\btoque\b|\btuque\b": "Canada", r"\bloonie\b|\btoonie\b": "Canada",
    r"\bkeen as\b|\bsweet as\b|\bchur\b": "New Zealand", r"\barvo\b|\bservo\b|\bbottle-?o\b|\bfair dinkum\b|\bstrewth\b": "Australia",
    r"\bmate\b": "UK/Ireland/Australia/NZ", r"\bbloody\b": "UK/Australia/NZ", r"\bcheers\b": "UK/Ireland/Commonwealth",
    r"\bloo\b|\bbrolly\b|\bknackered\b|\bchuffed\b|\bgobsmacked\b|\binnit\b": "United Kingdom",
    r"\bwee\b|\baye\b|\bdinnae\b|\bken\b(?= what)": "Scotland / N. Ireland", r"\bgrand\b(?= so)|\bcraic\b|\beejit\b": "Ireland",
    r"\bbraai\b|\bhowzit\b|\brobot\b(?= at the)": "South Africa", r"\blakh\b|\bcrore\b|\bprepone\b|\bdo the needful\b": "India",
    r"\blah\b|\bleh\b|\bshiok\b": "Singapore/Malaysia", r"\bwagwan\b|\bbredren\b": "Jamaica / London",
    r"\bmotorway\b|\bpetrol\b|\blorry\b|\bqueue\b|\bpostcode\b": "UK/Commonwealth usage",
    r"\bfreeway\b|\bgas station\b|\bzip ?code\b|\bsidewalk\b|\bparking lot\b": "US usage",
    r"\bcelsius\b": "metric country", r"\bfahrenheit\b": "US (Fahrenheit)",
    r"\bkilometres?\b|\bkilometers?\b|\bkm\b": "metric distances (not US/UK road signs)", r"\bmiles\b": "US/UK (miles)",
}

PHONE_PATTERNS = [
    (r"\(\d{3}\)\s?\d{3}-\d{4}|\b\d{3}-\d{3}-\d{4}\b", "North American phone number (NANP)"),
    (r"\+44\s?\d{2,4}\s?\d{3,4}\s?\d{3,4}|\b0\d{3,4}\s\d{6,7}\b", "UK phone number"),
    (r"\+(\d{1,3})[\s-]\d", "International phone number (+country code)"),
]
ADDRESS_PATTERNS = [
    (r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct|Place|Pl)\b",
     "street address"),
    (r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b", "UK postcode"),
    (r"\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b", "Canadian postal code"),
    (r"\b(?:Route|Highway|Interstate|I-)\s?\d{1,3}\b", "road/route number"),
]

COUNTRIES = ["Afghanistan", "Albania", "Algeria", "Argentina", "Armenia", "Australia", "Austria", "Bangladesh",
             "Belgium", "Bolivia", "Brazil", "Bulgaria", "Cambodia", "Canada", "Chile", "China", "Colombia",
             "Croatia", "Cuba", "Czech Republic", "Czechia", "Denmark", "Ecuador", "Egypt", "England", "Estonia",
             "Ethiopia", "Finland", "France", "Georgia", "Germany", "Ghana", "Greece", "Guatemala", "Hungary",
             "Iceland", "India", "Indonesia", "Iran", "Iraq", "Ireland", "Israel", "Italy", "Jamaica", "Japan",
             "Jordan", "Kazakhstan", "Kenya", "Korea", "Latvia", "Lebanon", "Lithuania", "Malaysia", "Mexico",
             "Morocco", "Nepal", "Netherlands", "New Zealand", "Nigeria", "Norway", "Pakistan", "Peru",
             "Philippines", "Poland", "Portugal", "Romania", "Russia", "Saudi Arabia", "Scotland", "Serbia",
             "Singapore", "Slovakia", "South Africa", "Spain", "Sri Lanka", "Sweden", "Switzerland", "Syria",
             "Taiwan", "Thailand", "Turkey", "Uganda", "Ukraine", "United Kingdom", "United States", "America",
             "Uruguay", "Venezuela", "Vietnam", "Wales", "Yemen", "Zimbabwe"]
US_STATES = ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
             "Florida", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
             "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana",
             "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
             "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
             "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
             "Wisconsin", "Wyoming"]
CITIES = ["東京駅", "Louvre", "London", "Paris", "Berlin", "Madrid", "Rome", "Amsterdam", "Dublin", "Lisbon", "Vienna", "Prague",
          "Warsaw", "Moscow", "Kyiv", "Kiev", "Istanbul", "Dubai", "Cairo", "Lagos", "Nairobi", "Johannesburg",
          "Cape Town", "Mumbai", "Delhi", "Bangalore", "Karachi", "Dhaka", "Beijing", "Shanghai", "Hong Kong",
          "Tokyo", "Osaka", "Seoul", "Bangkok", "Manila", "Jakarta", "Singapore", "Sydney", "Melbourne",
          "Brisbane", "Perth", "Auckland", "Toronto", "Vancouver", "Montreal", "Calgary", "Ottawa", "Mexico City",
          "Bogota", "Lima", "Santiago", "Buenos Aires", "Sao Paulo", "Rio", "Havana", "New York", "Los Angeles",
          "Chicago", "Houston", "Phoenix", "Philadelphia", "San Antonio", "San Diego", "Dallas", "Austin",
          "San Francisco", "Seattle", "Portland", "Denver", "Boston", "Atlanta", "Miami", "Las Vegas", "Detroit",
          "Nashville", "New Orleans", "Minneapolis", "Salt Lake City", "Sacramento", "Pittsburgh", "Baltimore",
          "Manchester", "Liverpool", "Birmingham", "Glasgow", "Edinburgh", "Belfast", "Munich", "Hamburg",
          "Barcelona", "Milan", "Naples", "Athens", "Stockholm", "Oslo", "Copenhagen", "Helsinki", "Brussels",
          "Zurich", "Geneva", "Tel Aviv", "Jerusalem", "Tehran", "Baghdad", "Riyadh", "Doha"]
CONTEXT_PLACE = re.compile(r"\b(?:in|at|from|near|to|visiting|downtown|outside)\s+((?:[A-Z][a-zA-Z'\-]+)(?:\s+[A-Z][a-zA-Z'\-]+){0,2})")
STOP = {"Platform", "Gate", "Terminal", "Track", "Station", "Airport", "I", "The", "A", "We", "You", "He", "She", "They", "It", "This", "That", "Monday", "Tuesday",
        "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May",
        "June", "July", "August", "September", "October", "November", "December", "God", "Christmas"}


def extract_clues(text: str) -> dict:
    clues = {"places": [], "currencies": [], "regional_terms": [], "phones": [], "addresses": []}
    if not text:
        return clues
    lower = text.lower()
    found = Counter()
    roles = {}
    for name in dict.fromkeys(COUNTRIES + US_STATES + CITIES):
        pattern = re.escape(name) if name == "東京駅" else rf"\b{re.escape(name)}\b"
        for m in re.finditer(pattern, text, re.I):
            if name in ("Turkey", "Reading", "Nice", "Jordan", "Georgia") and m.group().islower():
                continue
            roles.setdefault(name, set()).add(places.role(text[:m.start()]))
            found[name] += 1
    for m in CONTEXT_PLACE.finditer(text):
        cand = m.group(1).strip()
        if cand.split()[0] not in STOP and cand.casefold() not in {n.casefold() for n in found}:
            roles[cand] = {places.role(text[:m.start(1)])}
            found[cand] += 1
    kinds = {**{c: "country" for c in COUNTRIES}, **{s: "US state" for s in US_STATES}, **{c: "city" for c in CITIES}}
    kinds.update({"Georgia": "country or US state", "New York": "city or US state", "Singapore": "city-state", "Louvre": "landmark", "東京駅": "station"})
    clues["places"] = [{"name": n, "roles": sorted(roles.get(n, [])), "count": c, "kind": kinds.get(n, "contextual mention")} for n, c in found.most_common(25)]
    for pat, label in CURRENCIES:
        hits = re.findall(pat, text, flags=re.I)
        if hits:
            clues["currencies"].append({"currency": label, "count": len(hits)})
    for pat, label in REGIONAL_TERMS.items():
        hits = re.findall(pat, lower)
        if hits:
            clues["regional_terms"].append({"term": hits[0] if isinstance(hits[0], str) else pat, "region": label,
                                            "count": len(hits)})
    for pat, label in PHONE_PATTERNS:
        for m in re.finditer(pat, text):
            clues["phones"].append({"match": m.group(0), "kind": label})
    for pat, label in ADDRESS_PATTERNS:
        for m in re.finditer(pat, text):
            clues["addresses"].append({"match": m.group(0), "kind": label})
    return clues


def backend_available() -> str | None:
    if importlib.util.find_spec("faster_whisper"):
        return "faster-whisper"
    if importlib.util.find_spec("whisper"):
        return "openai-whisper"
    return None


def transcribe(wav_path, model_size="base", language=None, allow_download=True, local_translation=False, multilingual=False) -> dict:
    backend = backend_available()
    if backend == "faster-whisper":
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(model_size, device="auto", compute_type="int8",
                             local_files_only=not allow_download,
                             download_root=os.getenv("OSINT_WHISPER_DIR"))
        # Decode ourselves (16 kHz float32) instead of letting faster-whisper use PyAV: avoids PyAV
        # version incompatibilities and works with any WAV we produced.
        from ..audio import decimate_to, load_wav

        y, sr = load_wav(wav_path)
        y, _ = decimate_to(y, sr, 16000)
        segs, info = model.transcribe(y, language=language, vad_filter=True, beam_size=5,
                                      word_timestamps=True, multilingual=multilingual and not language)
        segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                     "avg_logprob": round(s.avg_logprob, 4), "no_speech_prob": round(s.no_speech_prob, 4),
                     "words": [{"start": round(w.start, 2), "end": round(w.end, 2),
                                "word": w.word, "probability": round(w.probability, 4)} for w in s.words or []]}
                    for s in segs if s.text.strip()]
        result = {"backend": backend, "model": model_size, "language": info.language if segments else None,
                  "language_probability": round(float(info.language_probability), 4) if segments and not language else None,
                  "forced_language": language, "segments": segments}
        if multilingual and not language:
            for seg in segments:
                if seg["end"] - seg["start"] >= 2:
                    sample = y[int(seg["start"]*16000):int(seg["end"]*16000)]
                    code, prob, _ = model.detect_language(audio=sample)
                    seg.update(language=code, language_probability=round(float(prob), 4))
        if local_translation and segments and (info.language != "en" or multilingual):
            try:
                result["translation"] = listening.translate(model, y, info.language, segments)
            except Exception as exc:
                result["translation"] = {"status": "error", "error": str(exc)}
        return result
    if backend == "openai-whisper":
        import whisper  # type: ignore

        if not allow_download:
            from pathlib import Path
            path = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper" / Path(whisper._MODELS[model_size]).name
            if not path.is_file():
                raise RuntimeError("Whisper weights missing in offline mode")
            model_size = str(path)
        model = whisper.load_model(model_size)
        r = model.transcribe(str(wav_path), language=language, fp16=False)
        segments = [{"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip()}
                    for s in r.get("segments", [])]
        return {"backend": backend, "model": model_size, "language": r.get("language"),
                "language_probability": None, "segments": segments}
    raise RuntimeError("No transcription backend installed")


def analyze(wav_path, model_size="base", language=None, allow_download=True, transcript_text=None, local_translation=False, diarize=False, multilingual=False) -> dict:
    out = {"status": "ok", "backend": backend_available()}
    if transcript_text is None:
        if not out["backend"]:
            return {"status": "not_installed", "backend": None, "install_hint": INSTALL_HINT,
                    "clues": extract_clues(""), "interpretation": "Transcription backend not installed."}
        try:
            out.update(transcribe(wav_path, model_size=model_size, language=language, allow_download=allow_download,
                                  local_translation=local_translation, multilingual=multilingual))
        except Exception as e:
            return {"status": "error", "backend": out["backend"], "error": str(e),
                    "hint": "Model weights may not be downloaded yet: run `osint-analyzier setup-models --whisper "
                            f"{model_size}` (needs internet once).", "clues": extract_clues("")}
        text = " ".join(s["text"] for s in out["segments"])
    else:
        text = transcript_text
        out.update(backend="provided-text", segments=[{"start": 0, "end": 0, "text": text}], language=language,
                   language_probability=None)
    if not text.strip():
        out.update(language=None, language_probability=None)
    if diarize and out["segments"]:
        try:
            out["speakers"] = listening.speakers(wav_path, out["segments"])
        except Exception as exc:
            out["diarization_error"] = str(exc)
    for segment in out["segments"]:
        try:
            places.enrich(segment)
        except Exception as exc:
            out["place_error"] = str(exc)
    out["transcript"] = text
    out["clues"] = extract_clues(text)
    if out.get("translation", {}).get("status") == "ok":
        out["translation"]["clues"] = extract_clues(" ".join(out["translation"]["segments"]))
    lang = out.get("language")
    out["language_regions"] = LANGUAGE_REGIONS.get(lang) if lang else None
    bits = []
    if lang:
        p = out.get("language_probability")
        bits.append(f"Language: {lang}" + (f" (p={p:.2f})" if p else "") +
                    (f" → {out['language_regions']}" if out["language_regions"] else ""))
    c = out["clues"]
    if c["places"]:
        bits.append("Places mentioned: " + ", ".join(p["name"] for p in c["places"][:6]))
    if c["currencies"]:
        bits.append("Currency: " + ", ".join(x["currency"] for x in c["currencies"]))
    if c["regional_terms"]:
        bits.append("Regional terms: " + ", ".join(f"{x['term']}→{x['region']}" for x in c["regional_terms"][:6]))
    if not text.strip():
        bits.append("No intelligible speech found.")
    out["interpretation"] = ". ".join(bits)
    return out


def setup_models(model_size="base") -> str:
    backend = backend_available()
    if backend == "faster-whisper":
        from faster_whisper import WhisperModel  # type: ignore

        WhisperModel(model_size, device="auto", compute_type="int8", download_root=os.getenv("OSINT_WHISPER_DIR"))
        return f"faster-whisper model '{model_size}' downloaded/cached."
    if backend == "openai-whisper":
        import whisper  # type: ignore

        whisper.load_model(model_size)
        return f"openai-whisper model '{model_size}' downloaded/cached."
    return INSTALL_HINT
