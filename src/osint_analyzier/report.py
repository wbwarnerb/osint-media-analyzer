"""Shareable report: one self-contained HTML file (all images embedded), printable, and PDF via headless Chrome.

`render_html(report, run_dir, dst)` writes the HTML. `render_pdf(html_path, pdf_path)` prints it with a
locally installed Chrome/Chromium/Edge (a throwaway profile, so it never touches the user's browser).
"""
from __future__ import annotations

import base64
import html
import io
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from . import __version__

EMBED_MAX_PX = 1400   # images are downscaled to this before embedding, to keep the file shareable
PNG_KEEP_BYTES = 600_000


# ----------------------------------------------------------------------------- small helpers

def e(x) -> str:
    return html.escape("" if x is None else str(x))


def _num(x, d=1):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "–"


def _pct(x):
    try:
        return f"{float(x) * 100:.0f}%"
    except (TypeError, ValueError):
        return "–"


def _t(s):
    try:
        s = max(0.0, float(s))
    except (TypeError, ValueError):
        return "–"
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _date(iso):
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M %Z").strip(", ")
    except (TypeError, ValueError):
        return e(iso)


def _img(path: Path, max_px: int = EMBED_MAX_PX) -> str:
    """data: URI for an image file, downscaled for embedding."""
    path = Path(path)
    if not path.exists():
        return ""
    try:
        from PIL import Image

        with Image.open(path) as im:
            if max(im.size) > max_px:
                im = im.copy()
                im.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            # Spectrograms are noisy, photo-like PNGs (2-4 MB): JPEG them. Small line charts stay PNG for crisp lines.
            if path.suffix.lower() == ".png" and path.stat().st_size <= PNG_KEEP_BYTES:
                im.save(buf, "PNG", optimize=True)
                mime = "image/png"
            else:
                im.convert("RGB").save(buf, "JPEG", quality=84, optimize=True)
                mime = "image/jpeg"
            data = buf.getvalue()
    except Exception:
        data = path.read_bytes()
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def meter(c) -> str:
    try:
        v = max(0.0, min(1.0, float(c)))
    except (TypeError, ValueError):
        v = 0.0
    tone = "hi" if v >= 0.6 else "mid" if v >= 0.35 else "lo"
    return (f'<span class="mwrap"><span class="meter {tone}" title="{v:.2f}"><i style="width:{v * 100:.0f}%"></i></span>'
            f'<span class="mnum">{v * 100:.0f}%</span></span>')


def table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    if not rows:
        return ""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def figure(uri: str, caption: str, cls: str = "") -> str:
    if not uri:
        return ""
    return f'<figure class="{cls}"><img src="{uri}" alt="{e(caption)}"><figcaption>{caption}</figcaption></figure>'


def section(sid: str, title: str, body: str, lead: str = "") -> str:
    if not body.strip():
        return ""
    return (f'<section id="{sid}"><h2>{title}</h2>' + (f'<p class="lead">{lead}</p>' if lead else "")
            + body + "</section>")


def note(text: str, kind: str = "") -> str:
    return f'<div class="note {kind}">{text}</div>' if text else ""


def tile(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return f'<div class="tile {tone}"><div class="tl">{e(label)}</div><div class="tv">{value}</div><div class="ts">{sub}</div></div>'


def _spec(report, out_dir, key):
    meta = (report.get("spectrograms") or {}).get(key)
    if isinstance(meta, dict) and meta.get("file"):
        return _img(Path(out_dir) / meta["file"], max_px=1800)
    return ""


# ----------------------------------------------------------------------------- sections

def _bottom_line(report, d) -> str:
    s = report.get("summary") or {}
    hyps = s.get("hypotheses") or []
    cl = report.get("claude") or {}
    head = s.get("headline") or "Insufficient evidence for a location hypothesis."
    out = [f'<div class="bottomline"><div class="bl-label">Bottom line</div>'
           f'<div class="bl-head">{e(head)}</div>']
    if not cl.get("stale") and cl.get("status") == "ok" and cl.get("hypotheses"):
        h = cl["hypotheses"][0]
        out.append(f'<div class="bl-claude"><b>AI synthesis, top hypothesis:</b> {e(h.get("location"))} '
                   f'{meter(h.get("confidence"))}</div>')
    if hyps:
        out.append('<ol class="bl-hyps">')
        for h in hyps[:3]:
            out.append(f'<li><div class="hrow"><b>{e(h["region"])}</b>{meter(h.get("confidence"))}</div>'
                       f'<div class="hc">{e(", ".join(map(str, (h.get("candidates") or [])[:8])))}</div>'
                       f'<div class="hb">Basis: {e(h.get("basis"))}</div></li>')
        out.append("</ol>")
    out.append("</div>")
    return "".join(out)


def _tiles(report, d) -> str:
    enf, sp, bio, ac, tn = (d.get(k) or {} for k in ("enf", "speech", "bioacoustics", "aircraft", "tones"))
    vis = report.get("visuals") or {}
    t = []
    if enf:
        g = enf.get("nominal_frequency")
        gm = enf.get("grid_match") or {}
        top = next((x for x in gm.get("grids") or [] if x.get("verdict") in ("match", "possible")), None)
        if gm.get("status") in ("match", "possible") and top:
            b = top["best"]
            t.append(tile("Mains grid (ENF)", e(top["grid_name"]),
                          f"{e(b['start_utc'][:16].replace('T', ' '))} UTC" + (" (possible)" if top["verdict"] == "possible" else ""),
                          "good"))
        else:
            t.append(tile("Mains grid (ENF)", f"{g} Hz" if g in (50, 60) else e(str(g or "–").capitalize()),
                          f"confidence {_pct(enf.get('confidence'))}" if g in (50, 60) else "no usable hum",
                          "good" if g in (50, 60) else "muted"))
    if sp.get("status") == "ok":
        t.append(tile("Spoken language", e((sp.get("language") or "–").upper()),
                      f"p = {_num(sp.get('language_probability'), 2)}" if sp.get("language_probability") else ""))
    if bio:
        rev = bio.get("review") or {}
        kept = rev.get("kept_species") if rev else (bio.get("birdnet") or {}).get("species")
        t.append(tile("Species", e(len(kept or [])), "analyst-reviewed" if rev else "BirdNET, unreviewed"))
    if ac.get("status") == "ok":
        t.append(tile("Aircraft passes", e(len(ac.get("events") or [])), "Doppler candidates"))
    if tn.get("status") == "ok":
        n = len([x for x in tn.get("phone_tones") or [] if x.get("best")]) + len(tn.get("sirens") or [])
        t.append(tile("Phone tones / sirens", e(n), "matched patterns", "good" if n else "muted"))
    if vis.get("images"):
        gps = sum(1 for x in vis["images"] if (x.get("exif") or {}).get("gps"))
        t.append(tile("Images", e(len(vis["images"])), f"{gps} with GPS" if gps else "no EXIF GPS"))
    return f'<div class="tiles">{"".join(t)}</div>' if t else ""


def _assessment(report) -> str:
    s = report.get("summary") or {}
    rows = [[str(i + 1), f"<b>{e(h['region'])}</b><div class='sub'>{e(h.get('basis'))}</div>", meter(h.get("confidence")),
             e(", ".join(map(str, (h.get("candidates") or [])[:10])))] for i, h in enumerate(s.get("hypotheses") or [])]
    ev = s.get("evidence") or []
    groups: dict[str, list] = {}
    for x in ev:
        groups.setdefault(x.get("detector", "other"), []).append(x)
    evhtml = "".join(f'<div class="evgroup"><h4>{e(k)}</h4><ul>' + "".join(
        f"<li>{e(x['finding'])}" + (f"<div class='sub'>{e(x.get('detail'))}</div>" if x.get("detail") else "") + "</li>"
        for x in v) + "</ul></div>" for k, v in groups.items())
    return (table(["#", "Hypothesis", "Confidence", "Candidates"], rows, "hyps")
            + (f"<h3>Evidence by detector</h3><div class='evgrid'>{evhtml}</div>" if evhtml else ""))


def _claude(report) -> str:
    cl = report.get("claude") or {}
    if cl.get("status") != "ok" or not cl.get("hypotheses"):
        return ""
    out = [note("Evidence changed after this analysis. Re-run synthesis to update.", "warn")] if cl.get("stale") else []
    for h in cl["hypotheses"]:
        sup = "".join(f"<li>{e(x)}</li>" for x in h.get("supporting_evidence") or [])
        con = "".join(f"<li>{e(x)}</li>" for x in h.get("conflicting_evidence") or [])
        out.append(f'<div class="card"><div class="hrow"><b>{e(h.get("rank"))}. {e(h.get("location"))}</b>'
                   f'<span class="chip">{e(h.get("granularity"))}</span>{meter(h.get("confidence"))}</div>'
                   f'<p>{e(h.get("reasoning"))}</p>'
                   + ("<div class='cols2'>" + (f"<div><h4>Supporting</h4><ul>{sup}</ul></div>" if sup else "<div></div>")
                      + (f"<div><h4>Conflicting</h4><ul>{con}</ul></div>" if con else "<div></div>") + "</div>" if sup or con else "")
                   + "</div>")
    if cl.get("overall_assessment"):
        out.append(f"<h3>Overall assessment</h3><p>{e(cl['overall_assessment'])}</p>")
    if cl.get("recommended_next_steps"):
        out.append("<h3>Recommended next steps</h3><ol>" + "".join(f"<li>{e(x)}</li>" for x in cl["recommended_next_steps"]) + "</ol>")
    out.append(note(f"Produced by AI ({e(cl.get('backend'))}) from the structured findings only, never the raw audio."))
    return "".join(out)


def _visuals(report, out_dir) -> str:
    v = report.get("visuals") or {}
    imgs = v.get("images") or []
    if not imgs:
        return ""
    vdir = Path(out_dir) / "visuals"
    figs = []
    for x in imgs:
        cap = [f"<b>{e(x['id'])}</b>"]
        if x.get("t") is not None:
            cap.append(f"video {_t(x['t'])}")
        elif x.get("original_name"):
            cap.append(e(x["original_name"]))
        ex = x.get("exif") or {}
        if ex.get("gps"):
            g = ex["gps"]
            cap.append(f"<span class='chip good'>GPS {g['lat']}, {g['lon']}</span>")
        if ex.get("datetime"):
            cap.append(e(ex["datetime"]))
        if ex.get("make") or ex.get("model"):
            cap.append(e(" ".join(filter(None, (ex.get("make"), ex.get("model"))))))
        figs.append(figure(_img(vdir / x["file"]), " · ".join(cap), "vimg"))
    out = [f'<div class="gallery">{"".join(figs)}</div>']
    a = v.get("analysis") or {}
    if a.get("status") == "ok":
        pg = a.get("place_guess") or {}
        if pg.get("description"):
            out.append(f'<div class="callout"><div class="hrow"><b>{e(pg["description"])}</b>{meter(pg.get("confidence"))}</div>'
                       f'<p>{e(pg.get("why"))}</p></div>')
        rows = [[f"<b>{e(r.get('name'))}</b>", meter(r.get("confidence")), e(r.get("why"))]
                for r in (a.get("country") or []) + (a.get("region") or [])]
        out.append("<h3>Country and region</h3>" + table(["Place", "Confidence", "Why"], rows))
        ob = a.get("observations") or {}
        obs = []
        if ob.get("text"):
            obs.append(["Text seen", e(" · ".join(f"“{t}”" for t in ob["text"][:20]))])
        if ob.get("businesses"):
            obs.append(["Businesses", "<br>".join(f"<b>{e(b.get('name'))}</b>{' (chain)' if b.get('chain') else ''} "
                                                  f"<span class='sub'>{e(b.get('where_it_operates'))}</span>" for b in ob["businesses"])])
        if ob.get("signs_and_markings"):
            obs.append(["Signs & markings", "<br>".join(f"{e(s.get('what'))} → <span class='sub'>{e(s.get('implies'))}</span>"
                                                        for s in ob["signs_and_markings"])])
        for k in ("vehicles_and_plates",):
            if ob.get(k):
                obs.append(["Vehicles & plates", e("; ".join(ob[k]))])
        for k, label in (("architecture", "Architecture"), ("infrastructure", "Infrastructure"),
                         ("vegetation_and_climate", "Vegetation & climate"), ("driving_side", "Driving side"),
                         ("season_and_time", "Season & time"), ("language_and_script", "Language & script")):
            if ob.get(k):
                obs.append([label, e(ob[k])])
        if obs:
            out.append("<h3>Observations</h3>" + table(["Clue", "Detail"], obs, "kv"))
        if a.get("verification_steps"):
            out.append("<h3>Verification steps</h3><ol>" + "".join(f"<li>{e(s)}</li>" for s in a["verification_steps"]) + "</ol>")
        if a.get("caveats"):
            out.append(note("<b>Caveats:</b> " + e(" · ".join(a["caveats"])), "warn"))
    z = v.get("business") or {}
    if z.get("status") == "ok":
        rows = []
        for i, c in enumerate(z.get("candidates") or []):
            L = c.get("links") or {}
            rows.append([str(i + 1), f"<b>{e(c['description'])}</b><div class='sub'>{c['matched']} of {c['of']} placed</div>"
                         f"<div class='sub'>{e(c.get('why'))}</div>",
                         meter(c.get("confidence")),
                         "<br>".join(f"<b>{e(m['name'])}</b>" + (f" <span class='sub'>{e(m['address'])}</span>" if m.get("address") else "")
                                     for m in c["members"]),
                         f"<span class='mono'>{c['lat']:.5f}, {c['lon']:.5f}</span>",
                         " · ".join(f'<a href="{e(L[k])}">{lbl}</a>' for k, lbl in
                                    (("street_view", "Street View"), ("mapillary", "Mapillary"), ("osm", "OSM"), ("google_maps", "Maps")) if L.get(k))])
        out.append(f"<h3>Where the businesses are (AI)</h3><p class='sub'>Asked where in <b>{e(z.get('area'))}</b> "
                   f"these sit together: {e(', '.join(z.get('names') or []))}.</p>"
                   + (table(["#", "Spot", "Confidence", "Businesses", "Lat, lon", "Verify"], rows) or "<p>AI could not place them together.</p>")
                   + (note("Not placed: " + e(", ".join(z["not_found"]))) if z.get("not_found") else "")
                   + note(e(z.get("note"))))
    elif z.get("status"):
        out.append("<h3>Where the businesses are (AI)</h3>" + note(e(z.get("error") or z.get("reason") or z.get("status")), "warn"))
    o = v.get("osm") or {}
    if o.get("status") == "ok":
        rows = []
        for i, c in enumerate(o.get("candidates") or []):
            L = c.get("links") or {}
            rows.append([str(i + 1), f"<b>{c['matched']} of {c['of']}</b><div class='sub'>within {c.get('spread_m')} m</div>",
                         "<br>".join(f"{e(m.get('label') or m.get('name'))}" + (f" <span class='sub'>({e(m['street'])})</span>" if m.get("street") else "")
                                     + f" <span class='sub'>· {m.get('distance_m')} m</span>" for m in c["members"]),
                         f"<span class='mono'>{c['lat']:.5f}, {c['lon']:.5f}</span>",
                         " · ".join(f'<a href="{e(L[k])}">{lbl}</a>' for k, lbl in
                                    (("street_view", "Street View"), ("mapillary", "Mapillary"), ("osm", "OSM"), ("google_maps", "Maps")) if L.get(k))])
        hits = ", ".join(f"{e(k)}: {n}" for k, n in (o.get("hits") or {}).items())
        out.append(f"<h3>OpenStreetMap brand co-location</h3><p class='sub'>Searched <b>{e((o.get('area') or {}).get('name'))}</b> "
                   f"for {e(', '.join(o.get('names') or []))} within {e(o.get('radius_m'))} m. Matches per name: {hits}.</p>"
                   + (table(["#", "Names together", "OSM features", "Lat, lon", "Verify"], rows) or "<p>No co-located spots found.</p>")
                   + note(e(o.get("note"))))
    return "".join(out)


def _enf(report, d, out_dir) -> str:
    x = d.get("enf") or {}
    if not x:
        return ""
    if x.get("status") != "ok":
        return note(e(x.get("error") or x.get("status")), "warn")
    g = x.get("nominal_frequency")
    kp = (f"<div class='kv-inline'><span><b>Result:</b> {e(f'{g} Hz grid' if g in (50, 60) else str(g).capitalize())}</span>"
          f"<span><b>Confidence:</b> {meter(x.get('confidence'))}</span>"
          f"<span><b>50 Hz score:</b> {_num((x.get('snr_db') or {}).get('50'))} dB</span>"
          f"<span><b>60 Hz score:</b> {_num((x.get('snr_db') or {}).get('60'))} dB</span></div>")
    out = [kp, f"<p>{e(x.get('interpretation'))}</p>"]
    for w in x.get("warnings") or []:
        out.append(note(e(w), "warn"))
    hrows = []
    for fam in ("50", "60"):
        for h in (x.get("harmonics") or {}).get(fam) or []:
            hrows.append([f"{fam} Hz family", f"{h.get('frequency')} Hz", _num(h.get("snr_db")) + " dB", _num(h.get("peak_hz"), 3) + " Hz"])
    if hrows:
        out.append("<details open><summary>Harmonic scores</summary>" + table(["Family", "Harmonic", "SNR", "Peak"], hrows, "compact") + "</details>")
    tr = x.get("track") or {}
    if tr.get("mean_hz"):
        q = tr.get("quality") or {}
        out.append(f"<p class='sub'>ENF track: mean {_num(tr.get('mean_hz'), 3)} Hz, σ {_num(tr.get('std_hz'), 4)} Hz, "
                   f"range {_num(tr.get('min_hz'), 3)}–{_num(tr.get('max_hz'), 3)} Hz"
                   + (f", {'reliable' if q.get('reliable') else 'unreliable'}" if q else "") + ".</p>")
    out.append(_grid_match(x.get("grid_match"), report, out_dir))
    rc = x.get("reference_correlation") or {}
    if rc.get("status") == "ok" or rc.get("best_r") is not None:
        out.append(f"<h3>Reference correlation</h3><p>Best r = <b>{_num(rc.get('best_r'), 3)}</b>"
                   f" (margin over runner-up {_num(rc.get('margin_r'), 3)}) at {e(rc.get('best_time') or rc.get('best_offset_s'))}.</p>")
    out.append(figure(_spec(report, out_dir, "enf"), "ENF zoom: spectrum around the mains frequencies"))
    out.append(figure(_spec(report, out_dir, "enf_track"), "ENF track over time"))
    return "".join(out)


VERDICT_LABEL = {"match": "Match", "possible": "Possible", "ambiguous": "Ambiguous", "too_short": "Too short",
                 "too_noisy": "Too noisy", "no_match": "No match", "no_data": "No data"}


def _grid_match(gm, report, out_dir) -> str:
    """'When and where' from public grid frequency logs."""
    if not gm:
        return ""
    out = ["<h3>When and where: grid frequency logs</h3>"]
    if not gm.get("grids"):
        return "".join(out) + f"<p class='sub'>{e(gm.get('message') or gm.get('headline') or gm.get('status'))}</p>"
    out.append(f"<p><b>{e(gm.get('headline'))}</b></p>")
    out.append(f"<p class='sub'>Searched {e((gm.get('window_start') or '')[:16].replace('T', ' '))} to "
               f"{e((gm.get('window_end') or '')[:16].replace('T', ' '))} UTC ({e(gm.get('window_reason'))}), "
               f"{e(gm.get('seconds_of_hum'))} s of hum.</p>")
    rows = []
    for g in gm["grids"]:
        b = g.get("best") or {}
        when = (f"{e(b['start_utc'][:19].replace('T', ' '))} UTC<br><span class='sub'>{e(b.get('start_local', '')[11:16])} local</span>"
                if b.get("start_utc") else "–")
        rows.append([f"<b>{e(g['grid_name'])}</b><br><span class='sub'>{e(g.get('covers'))}</span>",
                     e(VERDICT_LABEL.get(g.get("verdict"), g.get("verdict"))), when,
                     f"{_num(b.get('rmse_mhz'))} mHz" if b else "–",
                     f"×{_num(g.get('uniqueness'), 2)}" if g.get("uniqueness") is not None else "–"])
    out.append(table(["Grid", "Verdict", "Best-fitting start", "Off by", "Next-best fits"], rows))
    for g in gm["grids"]:
        if g.get("explanation"):
            out.append(f"<p class='sub'><b>{e(g['grid_name'])}:</b> {e(g['explanation'])}</p>")
    fig = _spec(report, out_dir, "enf_match")
    if fig:
        out.append(figure(fig, "The recording's hum (pink) over the grid log (grey) at the best-fitting time"))
    if gm.get("not_covered"):
        out.append(note("Only grids with free second-by-second logs are searched (Great Britain via NESO, Nordic via "
                        "Fingrid). Not covered: " + e(", ".join(gm["not_covered"])) + "."))
    return "".join(out)


def _aircraft(report, d, out_dir) -> str:
    x, ad = d.get("aircraft") or {}, d.get("adsb") or {}
    if not x:
        return ""
    if x.get("status") != "ok":
        return note(e(x.get("error") or x.get("status")), "warn")
    evs = sorted(x.get("events") or [], key=lambda v: -v.get("confidence", 0))
    rows = [[f"#{v['id']}", _t(v.get("center")), f"{_num(v.get('f_approach_hz'))} → {_num(v.get('f_recede_hz'))} Hz",
             f"{_num(v.get('est_speed_kts'), 0)} kt", e(v.get("classification")), meter(v.get("confidence"))] for v in evs[:15]]
    out = [f"<p>{e(x.get('interpretation'))}</p>",
           table(["Pass", "Closest approach", "Doppler", "Speed", "Type", "Confidence"], rows)]
    if len(evs) > 15:
        out.append(f"<p class='sub'>Showing the 15 most confident of {len(evs)} passes.</p>")
    if x.get("broadband_events"):
        out.append(f"<p class='sub'>{len(x['broadband_events'])} broadband low-frequency swell(s) (possible jets or distant helicopters).</p>")
    if ad.get("correlations"):
        arows = []
        for c in ad["correlations"]:
            for cand in (c.get("candidates") or [])[:1]:
                arows.append([f"#{c.get('event_id', c.get('id', ''))}", e(cand.get("callsign") or cand.get("icao24")), e(cand.get("type")),
                              f"{_num(cand.get('distance_km'))} km", f"{e(cand.get('alt_ft'))} ft"])
        out.append("<h3>ADS-B candidates</h3>" + table(["Pass", "Aircraft", "Type", "Distance", "Altitude"], arows))
    out.append(figure(_spec(report, out_dir, "aircraft"), "Aircraft band (20–500 Hz): downward sweeps are Doppler passes"))
    return "".join(out)


def _tones(d) -> str:
    x = d.get("tones") or {}
    if not x or x.get("status") != "ok":
        return ""
    out = [f"<p>{e(x.get('interpretation'))}</p>"]
    prow = [[_t(p.get("start")), " + ".join(f"{f:g}" for f in p.get("freqs_hz") or []) + " Hz",
             "continuous" if p.get("continuous") else e(", ".join(f"{c[0]:g}/{c[1]:g}" for c in (p.get("cycles_s") or [])[:3])),
             f"<b>{e(p.get('best') or 'no plan matched')}</b><div class='sub'>{e(p.get('regions'))}</div>", meter(p.get("confidence"))]
            for p in x.get("phone_tones") or []]
    if prow:
        out.append("<h3>Telephone tones</h3>" + table(["Start", "Frequencies", "On/off (s)", "Tone plan", "Confidence"], prow))
    srow = [[_t(s.get("start")), f"<b>{e(s.get('type'))}</b>",
             (f"{s['tones_hz'][0]:g}/{s['tones_hz'][1]:g} Hz, ratio {s.get('interval_ratio')}" if s.get("type") == "hi-lo"
              else f"{_num(s.get('f_low_hz'), 0)}–{_num(s.get('f_high_hz'), 0)} Hz, period {_num(s.get('period_s'), 2)} s"),
             f"{e(s.get('interval_hint') or '')}<div class='sub'>{e(s.get('regions'))}</div>", meter(s.get("confidence"))]
            for s in x.get("sirens") or []]
    if srow:
        out.append("<h3>Sirens</h3>" + table(["Start", "Style", "Pattern", "Suggests", "Confidence"], srow))
    if prow or srow:
        out.append(note(e(x.get("caveat")), "warn"))
    return "".join(out)


def _bio(report, d, out_dir) -> str:
    x = d.get("bioacoustics") or {}
    if not x:
        return ""
    if x.get("status") != "ok":
        return note(e(x.get("error") or x.get("install_hint") or x.get("status")), "warn")
    rev = x.get("review") or {}
    kept = rev.get("kept_species") if rev else (x.get("birdnet") or {}).get("species") or []
    out = [f"<p>{e(rev.get('interpretation') if rev else x.get('interpretation'))}</p>"]
    if rev:
        out.append(note(f"Analyst review applied: {len(rev.get('removed_species') or [])} species dismissed as out of place, "
                        f"{len(rev.get('sound_events') or [])} non-species sound classes set aside"
                        + (f", month {rev['month']}" if rev.get("month") else "") + "."))
    rows = [[f"<b>{e(s.get('common_name'))}</b><div class='sub'><i>{e(s.get('scientific_name'))}</i></div>",
             e(s.get("detections")), meter(s.get("max_confidence")),
             e(", ".join(_t(t) for t in (s.get("times") or [])[:6]))] for s in kept or []]
    out.append("<h3>Species</h3>" + table(["Species", "Detections", "Best score", "Heard at"], rows))
    if rev.get("removed_species"):
        out.append("<p class='sub'><b>Dismissed by analyst:</b> " + e(", ".join(s["common_name"] for s in rev["removed_species"])) + "</p>")
    if rev.get("sound_events"):
        out.append("<p class='sub'><b>Other sounds (not species):</b> " + e(", ".join(
            f"{s['common_name']} ×{s['detections']}" for s in rev["sound_events"])) + "</p>")
    regs = (rev.get("regions") or {}).get("combined_regions") or []
    if regs:
        rrows = [[f"<b>{e(r.get('name'))}</b>", e(r.get("country")), f"{r.get('species_present')}/{(rev.get('regions') or {}).get('species_checked', '?')}",
                  meter(r.get("coverage")), meter(r.get("typicality"))] for r in regs[:12]]
        out.append("<h3>Where these species occur together (GBIF, states/provinces)</h3>"
                   + table(["Region", "Country", "Species present", "Coverage", "Typicality"], rrows))
    else:
        cc = ((rev.get("gbif") if rev else x.get("gbif")) or {}).get("combined_countries") or []
        if cc:
            out.append("<h3>Species range overlap (GBIF, countries)</h3>" + table(
                ["Country", "Species present", "Coverage"], [[e(c["country"]), e(c.get("species_present")), meter(c.get("coverage"))] for c in cc[:12]]))
    j = x.get("judgement") or {}
    if j.get("status") == "ok":
        ml = j.get("most_likely") or {}
        out.append(f"<h3>AI's judgement from the species</h3><div class='callout'><div class='hrow'><b>{e(ml.get('location'))}</b>"
                   f"{meter(ml.get('confidence'))}</div><p>{e(ml.get('reasoning'))}</p></div>")
        if j.get("alternatives"):
            out.append(table(["Alternative", "Confidence", "Why"], [[e(a.get("location")), meter(a.get("confidence")), e(a.get("reasoning"))]
                                                                     for a in j["alternatives"]]))
        extra = [f"<b>Season:</b> {e(j['season'])}" if j.get("season") else "", f"<b>Habitat:</b> {e(j['habitat'])}" if j.get("habitat") else ""]
        if any(extra):
            out.append("<p>" + "<br>".join(x for x in extra if x) + "</p>")
        if j.get("stale"):
            out.append(note("This judgement predates the latest species review.", "warn"))
    out.append(figure(_spec(report, out_dir, "bird"), "Bird band spectrogram"))
    return "".join(out)


def _lipreading(d):
    x = d.get("lipreading")
    if not x:
        return ""
    if x.get("status") != "ok":
        return note(e(x.get("reason") or x.get("error") or x.get("status")), "warn")
    rows = []
    for r in x["segments"]:
        rows.append([f"{_t(r['start'])}–{_t(r['end'])}", e(r["track"]), e(r["text"] or "No readable speech"),
                     e(r.get("audio") or "—"), e(r.get("assisted") or "—"), e(r["comparison"])])
    return (note(e(x["note"]), "warn") + e(f"{x['model']} · {x['mode']} · {x['interpretation']}")
            + table(["Time", "Track", "Tentative visual", "Audio", "Audio-assisted", "Comparison"], rows))


def _speech(d) -> str:
    x = d.get("speech") or {}
    if not x:
        return ""
    if x.get("status") != "ok":
        return note(e(x.get("install_hint") or x.get("error") or x.get("status")), "warn")
    c = x.get("clues") or {}
    rows = []
    rows.append(["Language", f"<b>{e(x.get('language'))}</b> (p = {_num(x.get('language_probability'), 2)})"
                 + (f"<div class='sub'>{e(x.get('language_regions'))}</div>" if x.get("language_regions") else "")])
    for k, label, f in (("places", "Places mentioned", lambda p: f"{p['name']} ({p.get('kind')})"),
                        ("currencies", "Currency", lambda p: p["currency"]),
                        ("regional_terms", "Regional terms", lambda p: f"“{p['term']}” → {p['region']}"),
                        ("phones", "Phone numbers", lambda p: f"{p['match']} ({p.get('kind')})"),
                        ("addresses", "Addresses", lambda p: f"{p['match']} ({p.get('kind')})")):
        if c.get(k):
            rows.append([label, e("; ".join(f(p) for p in c[k][:12]))])
    out = [table(["Clue", "Detail"], rows, "kv")]
    tr = x.get("translation") or {}
    if tr.get("status") == "ok":
        out.append(note("An English translation of the transcript is in the appendix (machine translation; verify important passages)."))
    return "".join(out)


def _transcript(d) -> str:
    x = d.get("speech") or {}
    segs = x.get("segments") or []
    if not segs:
        return ""
    tr = (x.get("translation") or {}).get("segments") if (x.get("translation") or {}).get("status") == "ok" else None
    rows = []
    for i, s in enumerate(segs):
        r = [f"<span class='mono'>{_t(s.get('start'))}</span>", e(((s["speaker"] + " · ") if s.get("speaker") else "") + (s.get("text") or ""))]
        if tr is not None:
            r.append(e(tr[i] if i < len(tr) and tr[i] else ""))
        rows.append(r)
    head = ["Time", f"Transcript ({e(x.get('language'))})"] + (["English"] if tr is not None else [])
    return table(head, rows, "transcript")


def _source(report) -> str:
    src, inp = report.get("source") or {}, report.get("input") or {}
    rows = []
    if src.get("type") in ("youtube", "instagram"):
        ig = src.get("type") == "instagram"
        fields = ((("caption", "Caption"), ("uploader", "Account"), ("upload_date", "Posted"), ("webpage_url", "URL")) if ig
                  else (("title", "Title"), ("uploader", "Channel"), ("upload_date", "Uploaded"), ("webpage_url", "URL")))
        for k, label in fields:
            if src.get(k):
                v = f"@{src[k]}" if ig and k == "uploader" else src[k]
                rows.append([label, f'<a href="{e(v)}">{e(v)}</a>' if k == "webpage_url" else e(v)])
        if ig and src.get("media"):
            rows.append(["Post contains", e(f"{src['media'].get('videos', 0)} video(s), {src['media'].get('images', 0)} image(s)")])
    else:
        rows.append(["File", e(src.get("filename") or inp.get("file"))])
    if inp.get("duration_s"):
        rows.append(["Duration analysed", _t(inp["duration_s"]) + (f" (clip from {e((src.get('clip') or {}).get('start_s'))} s)" if src.get("clip") else "")])
    if inp.get("sample_rate"):
        rows.append(["Sample rate", f"{inp['sample_rate']} Hz"])
    if inp.get("recording_start"):
        rows.append(["Recording start (metadata)", e(inp["recording_start"])])
    md = inp.get("metadata") or {}
    if md.get("format_name"):
        rows.append(["Container", e(md.get("format_name")) + (" · has video" if md.get("has_video") else "")])
    who = {"youtube": "YouTube metadata is supplied by the uploader", "instagram": "The Instagram caption and account details are supplied by the poster"}
    return (table(["", ""], rows, "kv") + (note(f"{who[src['type']]} and are not derived from the analysis. They can be wrong or "
                                               "misleading about where the media was recorded.", "warn")
                                          if src.get("type") in who else ""))


METHODS = [
    ("ENF mains hum", "Scores the 50 Hz and 60 Hz harmonic families, and rejects tones that are off-nominal, have inconsistent harmonics or an erratic track. A clear grid result narrows the location to the 50 Hz or 60 Hz world. The hum is then matched against public second-by-second grid logs (Great Britain, Nordic): a match within measurement noise that clearly beats every other time gives the grid and the recording's start time. Clips under about 1 minute cannot be timestamped, because grid frequency wanders like a random walk and short stretches fit many moments by chance."),
    ("Aircraft", "Tracks moving narrowband harmonics in 30–500 Hz. A falling frequency is a Doppler pass, and speed ≈ c·(r−1)/(r+1). ADS-B lookups only describe traffic at the time queried."),
    ("Phone tones & sirens", "Matches tone frequencies and on/off cadence to ITU-T E.180 national plans, and classifies siren sweeps and two-tone patterns. Films, TV and international calls can carry foreign tones."),
    ("Bioacoustics", "BirdNET detections, reviewed by the analyst, then GBIF occurrence records by state/province. GBIF has strong observer bias: treat it as a range filter, not a probability."),
    ("Speech", "Local Whisper transcription with heuristic clue extraction (places, currency, regional terms). Translations are machine-made. Verify both by hand."),
    ("Visuals", "EXIF metadata, OCR, AI vision clue extraction, and OpenStreetMap brand co-location (Nominatim + Overpass). OSM coverage of shops is uneven. Verify every candidate on street-level imagery."),
    ("Summary", "The rule-based summary combines detector outputs offline. AI synthesis, when run, sees only the structured findings, never the raw media."),
]


CSS = """
:root{--ink:#1b2330;--sub:#5b6577;--line:#e3e7ee;--soft:#f5f7fa;--acc:#1f6feb;--good:#1a7f4b;--warn:#9a6700;--bad:#c62828}
*{box-sizing:border-box}
html{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{margin:0;background:#eef1f5;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
.page{max-width:1000px;margin:24px auto;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}
header.cover{background:linear-gradient(120deg,#0f2440,#1f4f8a);color:#fff;padding:28px 36px 24px}
header.cover .kicker{text-transform:uppercase;letter-spacing:.12em;font-size:11px;opacity:.75}
header.cover h1{margin:.25rem 0 .4rem;font-size:26px;line-height:1.25}
header.cover .meta{font-size:12.5px;opacity:.85;display:flex;flex-wrap:wrap;gap:.3rem 1.2rem}
.toolbar{display:flex;gap:.5rem;justify-content:flex-end;padding:10px 36px;border-bottom:1px solid var(--line);background:var(--soft)}
.toolbar button{font:inherit;font-size:12.5px;padding:.35rem .8rem;border-radius:6px;border:1px solid #c9d1dd;background:#fff;cursor:pointer}
main{padding:8px 36px 28px}
section{padding-top:14px;margin-top:14px;border-top:1px solid var(--line)}
section:first-of-type{border-top:0}
h2{font-size:18px;margin:.2rem 0 .6rem;color:#0f2440}
h3{font-size:14.5px;margin:1.1rem 0 .45rem;color:#24344d}
h4{font-size:12px;margin:.6rem 0 .3rem;text-transform:uppercase;letter-spacing:.05em;color:var(--sub)}
p{margin:.4rem 0}.lead{color:var(--sub);margin-top:-.2rem}
.sub{color:var(--sub);font-size:12.5px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.bottomline{margin:18px 0 6px;border:1px solid #cfe0f7;background:#f4f8ff;border-left:5px solid var(--acc);border-radius:8px;padding:14px 18px}
.bl-label{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--acc);font-weight:700}
.bl-head{font-size:17px;font-weight:650;margin:.2rem 0 .5rem}
.bl-claude{margin:.3rem 0 .6rem}
.bl-hyps{margin:.4rem 0 0;padding-left:1.2rem}.bl-hyps li{margin:.35rem 0}
.hrow{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.hc{font-size:13px}.hb{font-size:12px;color:var(--sub)}
.meter{display:inline-block;width:90px;height:8px;border-radius:99px;background:#e6eaf0;vertical-align:middle;overflow:hidden}
.meter i{display:block;height:100%;border-radius:99px}
.meter.hi i{background:var(--good)}.meter.mid i{background:#d29922}.meter.lo i{background:#9aa5b5}
.mwrap{white-space:nowrap}
.mnum{font-size:12px;color:var(--sub);margin-left:.35rem;font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:14px 0 4px}
.tile{border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:#fff}
.tile .tl{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--sub)}
.tile .tv{font-size:22px;font-weight:700;margin-top:2px}.tile .ts{font-size:12px;color:var(--sub)}
.tile.good .tv{color:var(--good)}.tile.muted .tv{color:#8a94a6}
table{width:100%;border-collapse:collapse;margin:.4rem 0 .8rem;font-size:13px}
th{text-align:left;font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--sub);border-bottom:2px solid var(--line);padding:6px 8px}
td{border-bottom:1px solid var(--line);padding:6px 8px;vertical-align:top}
tbody tr:nth-child(even) td{background:#fafbfd}
table.kv td:first-child{width:190px;color:var(--sub);font-weight:600}
table.kv thead{display:none}
table.compact td{padding:3px 8px}
table.transcript td:first-child{width:64px;white-space:nowrap}
table.transcript td{font-size:12.5px}
.evgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:4px 18px}
.evgroup ul{margin:.2rem 0;padding-left:1.1rem}.evgroup li{margin:.2rem 0}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:.6rem 0}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:12px}.cols2 ul{margin:.2rem 0;padding-left:1.1rem}
.chip{display:inline-block;font-size:11px;padding:.05rem .5rem;border-radius:99px;border:1px solid var(--line);color:var(--sub);background:var(--soft)}
.chip.good{color:var(--good);border-color:#b7e1c9;background:#effaf3}
.callout{border:1px solid var(--line);background:var(--soft);border-radius:8px;padding:10px 14px;margin:.6rem 0}
.note{font-size:12.5px;color:var(--sub);background:var(--soft);border-radius:6px;padding:8px 10px;margin:.5rem 0}
.note.warn{background:#fff8e6;color:#6b4e00;border:1px solid #f0dca4}
.kv-inline{display:flex;flex-wrap:wrap;gap:.4rem 1.4rem;margin:.3rem 0 .4rem}
figure{margin:.8rem 0;break-inside:avoid}
figure img{display:block;width:100%;border:1px solid var(--line);border-radius:6px}
figcaption{font-size:12px;color:var(--sub);margin-top:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.gallery figure{margin:0}.gallery img{max-height:340px;object-fit:contain;background:#111}
details summary{cursor:pointer;color:var(--sub);font-size:12.5px;margin:.3rem 0}
.toc{columns:2;font-size:13px;margin:.4rem 0 0;padding-left:1.1rem}
footer{padding:14px 36px;border-top:1px solid var(--line);font-size:11.5px;color:var(--sub);background:var(--soft)}
@page{size:A4;margin:14mm 12mm 16mm}
@media print{
  body{background:#fff;font-size:10.5pt}
  .page{margin:0;border:0;border-radius:0;max-width:none}
  .toolbar,.noprint{display:none!important}
  header.cover{padding:18px 4px 16px;border-radius:0}
  main,footer{padding-left:4px;padding-right:4px}
  section.pb{break-before:page}
  h2,h3{break-after:avoid}
  tr,figure,.callout,.tile,.bottomline,.evgroup li{break-inside:avoid}
  .card{break-inside:auto}
  .evgrid{display:block}.evgroup{break-inside:auto}
  details{display:block}details>summary{display:none}
  a{color:var(--ink)}
}
"""


def render_html(report: dict, out_dir: str | Path, dst: str | Path) -> Path:
    out_dir = Path(out_dir)
    d = report.get("detectors") or {}
    src, inp = report.get("source") or {}, report.get("input") or {}
    title = src.get("title") or inp.get("file") or "Untitled media"
    kind = {"youtube": "YouTube video", "instagram": "Instagram post", "images": "Image set",
            "file": "Uploaded media"}.get(src.get("type"), "Media")
    meta = [f"<span>{e(kind)}</span>"]
    if inp.get("duration_s"):
        meta.append(f"<span>{_t(inp['duration_s'])} analysed</span>")
    meta.append(f"<span>Report generated {e(datetime.now().astimezone().strftime('%d %b %Y, %H:%M %Z'))}</span>")
    if report.get("generated_at"):
        meta.append(f"<span>Analysis run {_date(report['generated_at'])}</span>")

    secs = [
        ("assessment", "Assessment", _assessment(report), "Ranked location hypotheses from all detectors, with the evidence behind them."),
        ("timeline", "Evidence timeline", table(["ID", "Time", "Source", "Observation", "Score"],
            [[e(row["id"]), _t(row["start"]) if row.get("start") is not None else "–", e(row["source"]),
              e(row["label"]), e(row.get("confidence") or "–")] for row in report.get("summary", {}).get("timeline", [])]),
            "Review markers and scores are not calibrated probabilities."),
        ("claude", "AI synthesis", _claude(report), ""),
        ("visuals", "Visual geolocation", _visuals(report, out_dir), "Screengrabs and video frames, the clues read from them, and candidate locations."),
        ("lipreading", "Visible speech", _lipreading(d), ""),
        ("speech", "Speech & language", _speech(d), ""),
        ("bio", "Wildlife sounds", _bio(report, d, out_dir), ""),
        ("tones", "Phone tones & sirens", _tones(d), ""),
        ("aircraft", "Aircraft", _aircraft(report, d, out_dir), ""),
        ("enf", "Electrical network frequency (mains hum)", _enf(report, d, out_dir), ""),
        ("overview", "Audio overview", figure(_spec(report, out_dir, "full"), "Full-band spectrogram of the analysed audio"), ""),
        ("source", "Source", _source(report), ""),
        ("transcript", "Appendix A · Transcript", _transcript(d), ""),
        ("methods", "Appendix B · Methods & limits", "<dl>" + "".join(f"<dt><b>{e(k)}</b></dt><dd class='sub'>{e(v)}</dd>" for k, v in METHODS) + "</dl>", ""),
    ]
    present = [(sid, t) for sid, t, body, _ in secs if body.strip()]
    toc = "<ol class='toc'>" + "".join(f'<li><a href="#{sid}">{e(t)}</a></li>' for sid, t in present) + "</ol>"
    body = "".join(section(sid, t, b, lead) for sid, t, b, lead in secs)
    for sid in ("assessment", "visuals", "transcript"):   # page 1 = executive summary; big image sections start fresh
        body = body.replace(f'<section id="{sid}">', f'<section id="{sid}" class="pb">', 1)
    errs = report.get("errors") or {}
    err_note = note("Some detectors failed: " + e("; ".join(f"{k}: {v}" for k, v in errs.items())), "warn") if errs else ""
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Geolocation report: {e(title)}</title><style>{CSS}</style></head>
<body><div class="page">
<header class="cover"><div class="kicker">Audio &amp; visual geolocation report</div><h1>{e(title)}</h1>
<div class="meta">{''.join(meta)}</div></header>
<div class="toolbar noprint"><button onclick="window.print()">Print / Save as PDF</button></div>
<main>
{_bottom_line(report, d)}
{_tiles(report, d)}
{err_note}
<details class="noprint" open><summary>Contents</summary>{toc}</details>
{body}
</main>
<footer>Generated by osint-analyzier {e(report.get('version') or __version__)} · run {e(Path(out_dir).name)}.
Findings are investigative leads, not proof: verify before relying on them.</footer>
</div></body></html>"""
    dst = Path(dst)
    dst.write_text(doc)
    return dst


# ----------------------------------------------------------------------------- PDF

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
]


def find_chrome() -> str | None:
    env = os.getenv("OSINT_CHROME")
    if env and Path(env).exists():
        return env
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "chrome"):
        if p := shutil.which(name):
            return p
    return next((p for p in CHROME_CANDIDATES if Path(p).exists()), None)


def pdf_available() -> bool:
    return find_chrome() is not None


def render_pdf(html_path: str | Path, pdf_path: str | Path, timeout: float = 180) -> Path:
    """Print the HTML report to PDF with headless Chrome (throwaway profile, no header/footer)."""
    exe = find_chrome()
    if not exe:
        raise RuntimeError("No Chrome/Chromium/Edge found for PDF export. Open the HTML report and use "
                           "Print → Save as PDF, or set OSINT_CHROME to a Chromium-based browser.")
    html_path, pdf_path = Path(html_path).resolve(), Path(pdf_path).resolve()
    if pdf_path.exists():
        pdf_path.unlink()
    with tempfile.TemporaryDirectory(prefix="osint-chrome-") as prof:
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               f"--user-data-dir={prof}", "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
               "--virtual-time-budget=5000", f"--print-to-pdf={pdf_path}", html_path.as_uri()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Chrome did not finish the PDF within {timeout:.0f}s") from None
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Chrome did not produce a PDF (exit {proc.returncode}): {(proc.stderr or '')[-300:]}")
    return pdf_path
