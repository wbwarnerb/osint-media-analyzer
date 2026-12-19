"""Command-line interface: `osint-analyzier analyze|web|doctor|gbif|adsb|enf-correlate|enf-match|report|setup-models|demo`."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click

from . import __version__
from .detectors import lipreading as lips
from .pipeline import DETECTORS, Options, analyze as run_analysis, analyze_url, capabilities


def _echo_summary(report: dict):
    d = report["detectors"]
    src = report.get("source") or {}
    if src.get("type") == "youtube":
        click.secho(f"\nSource (YouTube metadata, not audio-derived): {src.get('title')} · {src.get('uploader')} · "
                    f"uploaded {src.get('upload_date')} · {src.get('webpage_url')}", fg="bright_black")
    inp = report["input"]
    rate = f"{inp['sample_rate']} Hz" if inp.get("sample_rate") else "no audio"
    click.secho(f"\n== {inp['file']}  ({inp['duration_s']} s · {rate})", bold=True)
    for name in (*DETECTORS, "adsb", "flicker", "speech_retry", "lipreading"):
        if name in d:
            body = d[name] or {}
            st = body.get("status", "?")
            color = "green" if st == "ok" else ("yellow" if st in ("not_installed", "skipped") else "red")
            click.secho(f"[{name}] {st}", fg=color, bold=True)
            msg = body.get("interpretation") or body.get("error") or body.get("install_hint") or body.get("reason") or body.get("note")
            if msg:
                click.echo("   " + str(msg))
            if name == "lipreading":
                for row in body.get("segments", []):
                    click.echo(f"   {row['start']:.2f}s {row['track']} · tentative · {row['text'] or 'No readable speech'}")
            if name == "enf" and body.get("grid_match"):
                _echo_grid_match(body["grid_match"])
    s = report.get("summary", {})
    click.secho("\nSummary: " + s.get("headline", ""), fg="cyan", bold=True)
    for h in s.get("hypotheses", [])[:5]:
        click.echo(f"  - {h['region']} [{h['basis']}, conf {h['confidence']}]: {', '.join(map(str, h['candidates'][:8]))}")
    cl = report.get("claude")
    if cl:
        if cl.get("hypotheses"):
            click.secho("\nAI hypotheses:", fg="magenta", bold=True)
            for h in cl["hypotheses"]:
                click.echo(f"  {h.get('rank')}. {h.get('location')} (conf {h.get('confidence')}): {h.get('reasoning')}")
        else:
            click.echo(f"\nAI: {cl.get('status')} {cl.get('reason') or cl.get('error') or cl.get('raw', '')[:300]}")
    if report.get("errors"):
        click.secho(f"\nDetector errors: {report['errors']}", fg="red")


def _echo_grid_match(gm: dict):
    st = gm.get("status")
    color = {"match": "green", "possible": "green"}.get(st, "yellow")
    click.secho(f"   Grid logs: {gm.get('headline') or gm.get('message') or st}", fg=color)
    if gm.get("window_start"):
        click.echo(f"     searched {gm['window_start'][:16]} → {gm['window_end'][:16]} UTC ({gm.get('window_reason')})")
    for g in gm.get("grids") or []:
        b = g.get("best") or {}
        fit = f"best {b['start_utc'][:19]} UTC, off by {b['rmse_mhz']} mHz, next-best ×{g.get('uniqueness')}" if b else ""
        click.echo(f"     {g['grid_name']}: {g.get('verdict')}  {fit}")
        if g.get("explanation"):
            click.secho(f"       {g['explanation']}", fg="bright_black")


def _parse_day(v, end=False):
    if not v:
        return None
    dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    if len(v) == 10 and end:
        dt += timedelta(days=1)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@click.group()
@click.version_option(__version__)
def main():
    """Audio geolocation OSINT toolkit (ENF, bioacoustics, speech, aircraft/ADS-B, sirens/phone tones)."""


@main.command()
@click.argument("media", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option("--url", help="YouTube link (watch / youtu.be / shorts) or Instagram post/reel link: downloaded with yt-dlp and analysed.")
@click.option("--start", "start_s", type=float, help="Analyse from this offset (seconds).")
@click.option("--duration", "duration_s", type=float, help="Analyse only this many seconds.")
@click.option("--out", "out_json", type=click.Path(dir_okay=False), help="Write report JSON here.")
@click.option("--html", "out_html", type=click.Path(dir_okay=False), help="Write standalone HTML report here.")
@click.option("--pdf", "out_pdf", type=click.Path(dir_okay=False), help="Write the report as PDF here (needs Chrome/Chromium/Edge).")
@click.option("--work-dir", type=click.Path(file_okay=False), help="Where to put audio.wav + spectrogram PNGs "
              "(default: runs/<name>-<timestamp>).")
@click.option("--detectors", default=",".join(DETECTORS), show_default=True, help="Comma-separated subset.")
@click.option("--sr", default=32000, show_default=True, help="Extraction sample rate (Hz).")
@click.option("--lat", type=float, help="Candidate latitude (ADS-B and optional BirdNET verification).")
@click.option("--lon", type=float, help="Candidate longitude.")
@click.option("--radius-km", default=40.0, show_default=True)
@click.option("--adsb/--no-adsb", default=False, help="Query airplanes.live/OpenSky near --lat/--lon.")
@click.option("--adsb-time", type=int, help="Unix time for historical OpenSky snapshot (needs OpenSky account).")
@click.option("--recorded-at", help="Recording start time ISO-8601 (overrides container creation_time).")
@click.option("--species", multiple=True, help="Species to range-check on GBIF (repeatable), e.g. 'Turdus merula'.")
@click.option("--month", type=int, help="Restrict GBIF occurrences to this month (1-12).")
@click.option("--no-birdnet", is_flag=True, help="Skip BirdNET even if installed.")
@click.option("--no-gbif", is_flag=True, help="Skip GBIF network lookups.")
@click.option("--whisper-model", default="base", show_default=True, help="tiny/base/small/medium/large-v3")
@click.option("--language", help="Force transcription language code (e.g. en).")
@click.option("--offline", is_flag=True, help="Never download models (use cached weights only).")
@click.option("--enf-reference", type=click.Path(exists=True, dir_okay=False),
              help="Reference ENF CSV (timestamp,frequency) to cross-correlate against.")
@click.option("--enf-match/--no-enf-match", default=True, show_default=True,
              help="Search public grid frequency logs (GB, Nordic) for when and where the hum matches. Downloads ~70 MB a month, cached.")
@click.option("--enf-grid", "enf_grids", multiple=True, type=click.Choice(["gb", "nordic"]),
              help="Only search these grids (repeatable). Default: every grid with the hum's nominal frequency.")
@click.option("--enf-from", help="Start of the date range to search (YYYY-MM-DD or ISO time, UTC). "
              "Default: 30 days before the upload date, or ±2 days around the file's recording time.")
@click.option("--enf-to", help="End of the date range to search (inclusive day, UTC).")
@click.option("--verify-birds", is_flag=True, help="Filter BirdNET by candidate coordinates (verification only)")
@click.option("--local-translation", is_flag=True, help="Translate speech to English locally")
@click.option("--diarize", is_flag=True, help="Separate speakers (local pyannote model)")
@click.option("--multilingual", is_flag=True, help="Detect language changes")
@click.option("--lipreading", type=click.Choice(["off", "auto", "visual", "assisted", "compare"]),
              default="off", help="Experimental English visual speech (non-commercial research only).")
@click.option("--enhance", is_flag=True, help="Extract enhanced and stereo tracks and retry speech")
@click.option("--ai-backend", type=click.Choice(["claude", "openai", "codex"]), default="claude")
@click.option("--claude", "--ai", is_flag=True, help="Send structured findings (never audio) to the selected AI for ranked hypotheses.")
@click.option("--claude-model", "--ai-model", help="Override AI model id.")
@click.option("--quiet", is_flag=True)
def analyze(media, url, start_s, duration_s, out_json, out_html, out_pdf, work_dir, detectors, sr, lat, lon, radius_km, adsb, adsb_time, recorded_at,
            species, month, no_birdnet, no_gbif, whisper_model, language, offline, enf_reference, enf_match,
            enf_grids, enf_from, enf_to, claude, claude_model, ai_backend, verify_birds, local_translation, diarize, multilingual, enhance, lipreading, quiet):
    """Analyse a video or audio file for geolocation clues."""
    if bool(media) == bool(url):
        raise click.UsageError("Give exactly one input: a MEDIA file path or --url <YouTube or Instagram link>.")
    if url:
        from .instagram import is_instagram_url, parse_instagram_url
        from .youtube import YouTubeError, parse_youtube_url

        try:
            vid = ("ig-" + parse_instagram_url(url)["shortcode"]) if is_instagram_url(url) else parse_youtube_url(url)["video_id"]
        except YouTubeError as e:
            raise click.ClickException(str(e))
        stem = vid if vid.startswith("ig-") else f"youtube-{vid}"
    else:
        media = Path(media)
        stem = media.stem
    if work_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        work_dir = Path("runs") / f"{stem}-{stamp}"
    rec = datetime.fromisoformat(recorded_at.replace("Z", "+00:00")) if recorded_at else None
    if rec and rec.tzinfo is None:
        rec = rec.replace(tzinfo=timezone.utc)
    opts = Options(sr=sr, detectors=tuple(x.strip() for x in detectors.split(",") if x.strip()), lat=lat, lon=lon,
                   radius_km=radius_km, adsb=adsb, adsb_time=adsb_time, recording_start=rec, species=list(species),
                   month=month, use_birdnet=not no_birdnet, gbif=not no_gbif, whisper_model=whisper_model,
                   language=language, allow_model_download=not offline, enf_reference_csv=enf_reference,
                   verify_birds=verify_birds, local_translation=local_translation, diarize=diarize, multilingual=multilingual, enhance=enhance, lipreading=lipreading,
                   ai_backend=ai_backend, claude=claude, claude_model=claude_model, start_s=start_s, duration_s=duration_s,
                   enf_grid_match=enf_match, enf_grids=list(enf_grids), enf_from=_parse_day(enf_from),
                   enf_to=_parse_day(enf_to, end=True))
    if bool(opts.enf_from) != bool(opts.enf_to):
        raise click.UsageError("Give both --enf-from and --enf-to, or neither.")
    progress = None if quiet else (lambda m: click.secho(f"… {m}", fg="bright_black", err=True))
    try:
        from .instagram import is_instagram_url
        from .pipeline import analyze_instagram

        report = (analyze_instagram if is_instagram_url(url) else analyze_url)(url, work_dir, opts, progress=progress) if url else \
            run_analysis(media, work_dir, opts, progress=progress)
    except Exception as e:
        from .audio import AudioError
        from .youtube import YouTubeError

        if isinstance(e, (AudioError, YouTubeError)):
            raise click.ClickException(str(e))
        raise
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=2, default=str))
    if out_html or out_pdf:
        from .report import render_html, render_pdf

        html_path = render_html(report, work_dir, out_html or Path(work_dir) / "report.html")
        if out_pdf:
            try:
                render_pdf(html_path, out_pdf)
            except RuntimeError as e:
                click.secho(f"PDF not written: {e}", fg="yellow")
                out_pdf = None
    if not quiet:
        _echo_summary(report)
        click.echo(f"\nArtifacts: {Path(work_dir).resolve()}")
        if out_json:
            click.echo(f"JSON: {Path(out_json).resolve()}")
        if out_html:
            click.echo(f"HTML: {Path(out_html).resolve()}")
        if out_pdf:
            click.echo(f"PDF:  {Path(out_pdf).resolve()}")


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, show_default=True)
@click.option("--open/--no-open", "open_browser", default=True, help="Open the browser automatically.")
def web(host, port, open_browser):
    """Launch the local web UI."""
    import uvicorn

    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    click.secho(f"osint-analyzier web UI → http://{host}:{port}  (Ctrl+C to stop)", fg="cyan", bold=True)
    uvicorn.run("osint_analyzier.web.app:app", host=host, port=port, log_level="info")


@main.command()
def doctor():
    """Show which detectors/backends are ready."""
    caps = capabilities()
    ok = lambda b: click.style("ready", fg="green") if b else click.style("missing", fg="yellow")  # noqa: E731
    click.echo(f"lipreading     {ok(caps['lipreading'])}  English, non-commercial research only")
    click.echo(f"python         {sys.version.split()[0]}")
    click.echo(f"ffmpeg         {ok(caps['ffmpeg'])}  {shutil.which('ffmpeg') or 'brew install ffmpeg'}")
    from .youtube import ytdlp_status

    yt = ytdlp_status()
    click.echo(f"yt-dlp         {ok(yt['installed'])}  {('v' + yt['version']) if yt['installed'] else 'uv pip install yt-dlp'}")
    click.echo(f"ENF            {ok(True)}")
    click.echo(f"Aircraft/ADS-B {ok(True)}  (network needed for ADS-B)")
    click.echo(f"GBIF lookup    {ok(True)}  (network)")
    bn_hint = "" if caps["birdnet"] else "uv pip install -e '.[birdnet]'"
    sp_hint = caps["speech_backend"] or "uv pip install -e '.[speech]'"
    click.echo(f"YAMNet         {ok(caps['yamnet'])}")
    for name in ("openai", "codex"):
        click.echo(f"{name:14} {ok(caps['providers'][name]['ready'])}")
    cl = caps["claude"]
    cl_hint = (("via ANTHROPIC_API_KEY" if cl["backend"] == "api" else f"via claude CLI ({cl['detail']})")
               if cl["ready"] else "install the claude CLI or: export ANTHROPIC_API_KEY=...")
    click.echo(f"BirdNET        {ok(caps['birdnet'])}  {bn_hint}")
    click.echo(f"Whisper        {ok(caps['speech_backend'])}  {sp_hint}")
    click.echo(f"Claude         {ok(caps['claude_backend'])}  {cl_hint}")


@main.command("report")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--html", "out_html", type=click.Path(dir_okay=False), help="HTML output (default: RUN_DIR/report.html).")
@click.option("--pdf", "out_pdf", type=click.Path(dir_okay=False), help="Also write a PDF here.")
def report_cmd(run_dir, out_html, out_pdf):
    """Re-render the shareable report for an existing run folder (one containing report.json)."""
    from .report import render_html, render_pdf

    rp = Path(run_dir) / "report.json"
    if not rp.exists():
        raise click.ClickException(f"No report.json in {run_dir}")
    rep = json.loads(rp.read_text())
    html_path = render_html(rep, run_dir, out_html or Path(run_dir) / "report.html")
    click.echo(f"HTML: {Path(html_path).resolve()}")
    if out_pdf:
        try:
            click.echo(f"PDF:  {render_pdf(html_path, out_pdf)}")
        except RuntimeError as e:
            raise click.ClickException(str(e))


@main.command("setup-lipreading")
def setup_lipreading():
    """Install the English visual speech model for non-commercial research only."""
    click.echo(lips.MODEL)
    try:
        lips.setup()
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Installed in {lips.folder()}")


@main.command("setup-models")
@click.option("--whisper", "whisper_model", default="base", show_default=True)
def setup_models(whisper_model):
    """Pre-download Whisper weights (BirdNET weights ship inside birdnetlib)."""
    from .detectors import speech

    click.echo(speech.setup_models(whisper_model))


@main.command()
@click.argument("species", nargs=-1, required=True)
@click.option("--month", type=int)
def gbif(species, month):
    """GBIF range/country lookup for one or more species names."""
    from .detectors import gbif as g

    res = g.lookup_many(list(species), month=month)
    for r in res["ranges"]:
        click.secho(f"\n{r['species']}  [{r['status']}]  {r.get('match', {}).get('scientificName', '')}", bold=True)
        for c in r.get("countries", [])[:10]:
            click.echo(f"  {c['country']}  {c['count']:>9}  {c['share'] * 100:5.1f}%")
    if len(res["ranges"]) > 1:
        click.secho("\nCombined (co-occurrence):", fg="cyan", bold=True)
        for c in res["combined_countries"][:10]:
            click.echo(f"  {c['country']}  coverage {c['coverage']:.2f}  score {c['score']:.3f}")
    if res["errors"]:
        click.secho(f"errors: {res['errors']}", fg="red")


@main.command()
@click.option("--lat", type=float, required=True)
@click.option("--lon", type=float, required=True)
@click.option("--radius-km", default=40.0, show_default=True)
@click.option("--time", "when", type=int, help="Unix time (OpenSky historical, needs credentials).")
def adsb(lat, lon, radius_km, when):
    """List aircraft currently (or at --time) near a point via airplanes.live + OpenSky."""
    from .detectors import adsb as a

    res = a.fetch_aircraft(lat, lon, radius_km, when=when)
    click.echo(f"{len(res['aircraft'])} aircraft within {radius_km} km")
    for ac in res["aircraft"][:40]:
        click.echo(f"  {ac.get('callsign') or '-':9} {ac.get('icao24') or '':7} {ac.get('type') or '':5} "
                   f"alt {ac.get('alt_ft')} ft  gs {ac.get('gs_kts')} kt  {ac['distance_km']} km  [{ac['source']}]")
    if res["errors"]:
        click.secho(f"errors: {res['errors']}", fg="yellow")


@main.command("enf-correlate")
@click.argument("report_json", type=click.Path(exists=True, dir_okay=False))
@click.argument("reference_csv", type=click.Path(exists=True, dir_okay=False))
@click.option("--force", is_flag=True, help="Correlate even if the ENF track does not look like real mains hum.")
def enf_correlate(report_json, reference_csv, force):
    """Correlate the ENF track from a saved report against a reference ENF CSV."""
    from .detectors import enf

    rep = json.loads(Path(report_json).read_text())
    tr = (rep.get("detectors", {}).get("enf") or {}).get("track")
    if not tr:
        raise click.ClickException("Report has no ENF track")
    click.echo(json.dumps(enf.correlate_reference_csv(tr, reference_csv, force=force), indent=2))


@main.command("enf-match")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--from", "date_from", help="Start date (YYYY-MM-DD or ISO time, UTC). Default: from the run's dates.")
@click.option("--to", "date_to", help="End date (inclusive day, UTC).")
@click.option("--grid", "grids", multiple=True, type=click.Choice(["gb", "nordic"]), help="Grids to search (repeatable).")
@click.option("--offline", is_flag=True, help="Only use grid logs already cached; never download.")
def enf_match_cmd(run_dir, date_from, date_to, grids, offline):
    """Search GB/Nordic grid frequency logs for a saved run's mains hum, and save the result to the run."""
    from .pipeline import run_grid_match
    from .synthesis import heuristic_summary

    run = Path(run_dir)
    rep = json.loads((run / "report.json").read_text())
    if not ((rep.get("detectors") or {}).get("enf") or {}).get("track"):
        raise click.ClickException("This run has no ENF track (no mains hum was analysed).")
    start, end = _parse_day(date_from), _parse_day(date_to, end=True)
    if bool(start) != bool(end):
        raise click.UsageError("Give both --from and --to, or neither.")
    res = run_grid_match(rep, run, grids=list(grids) or None, start=start, end=end,
                         progress=lambda m: click.secho(f"… {m}", fg="bright_black", err=True),
                         allow_download=not offline)
    rep["detectors"]["enf"]["grid_match"] = res
    rep["summary"] = heuristic_summary(rep)
    (run / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    _echo_grid_match(res)
    click.echo(f"Saved to {run / 'report.json'}. Re-render the report with: osint-analyzier report {run}")


@main.command()
@click.argument("dst", type=click.Path(dir_okay=False), default="demo_60hz_aircraft.wav")
@click.option("--grid", type=click.Choice(["50", "60"]), default="60")
@click.option("--seconds", default=60.0)
def demo(dst, grid, seconds):
    """Generate a synthetic test WAV (mains hum + harmonics + Doppler aircraft pass + chirps)."""
    from .synthetic import make_test_signal
    from .audio import write_wav

    y, sr = make_test_signal(duration=seconds, grid=int(grid))
    write_wav(dst, y, sr)
    click.echo(f"wrote {dst}")


if __name__ == "__main__":
    main()
