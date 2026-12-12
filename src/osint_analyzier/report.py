"""Standalone HTML report (spectrograms embedded as base64)."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path


def _img(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _kv(d: dict) -> str:
    return "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in d.items())


def render_html(report: dict, out_dir: str | Path, dst: str | Path) -> Path:
    out_dir = Path(out_dir)
    d = report.get("detectors", {})
    s = report.get("summary", {})
    parts = [f"<h1>Audio geolocation report — {html.escape(report['input']['file'])}</h1>",
             f"<p class=muted>Generated {report['generated_at']} · duration {report['input']['duration_s']} s · "
             f"{report['input']['sample_rate']} Hz</p>",
             f"<div class=card><h2>Summary</h2><p class=headline>{html.escape(s.get('headline', ''))}</p><ol>"]
    for h in s.get("hypotheses", []):
        parts.append(f"<li><b>{html.escape(h['region'])}</b> ({h['basis']}, conf {h['confidence']}): "
                     f"{html.escape(', '.join(map(str, h['candidates'][:12])))}</li>")
    parts.append("</ol><ul>")
    for e in s.get("evidence", []):
        parts.append(f"<li>[{e['detector']}] {html.escape(e['finding'])}</li>")
    parts.append("</ul></div>")
    src = report.get("source") or {}
    if src.get("type") == "youtube":
        parts.append("<div class=card><h2>Source: YouTube metadata</h2><p class=muted>Supplied by YouTube — "
                     "not derived from the audio analysis.</p><table>" + _kv({k: src.get(k) for k in (
                         "title", "uploader", "upload_date", "duration", "webpage_url") if src.get(k) is not None})
                     + "</table></div>")
    cl = report.get("claude")
    if cl and cl.get("hypotheses"):
        parts.append("<div class=card><h2>Claude synthesis</h2><ol>")
        for h in cl["hypotheses"]:
            parts.append(f"<li><b>{html.escape(str(h.get('location')))}</b> (conf {h.get('confidence')}): "
                         f"{html.escape(str(h.get('reasoning')))}</li>")
        parts.append(f"</ol><p>{html.escape(str(cl.get('overall_assessment', '')))}</p></div>")
    for name, label in (("full", "Full spectrum"), ("enf", "ENF zoom"), ("enf_track", "ENF track"),
                        ("aircraft", "Aircraft band"), ("bird", "Bird band")):
        meta = (report.get("spectrograms") or {}).get(name)
        if isinstance(meta, dict) and meta.get("file"):
            parts.append(f"<div class=card><h2>{label}</h2><img src='{_img(out_dir / meta['file'])}'></div>")
    vis = report.get("visuals") or {}
    if vis.get("images"):
        a, o = vis.get("analysis") or {}, vis.get("osm") or {}
        parts.append(f"<div class=card><h2>Visuals</h2><p>{len(vis['images'])} image(s).</p>")
        if a.get("status") == "ok":
            pg = a.get("place_guess") or {}
            parts.append(f"<p><b>{html.escape(str(pg.get('description') or ''))}</b></p><ul>")
            for r in (a.get("region") or a.get("country") or [])[:6]:
                parts.append(f"<li>{html.escape(str(r.get('name')))} ({r.get('confidence')}): {html.escape(str(r.get('why') or ''))}</li>")
            parts.append("</ul>")
        if o.get("status") == "ok":
            parts.append("<p>OpenStreetMap co-location candidates:</p><ol>")
            for c in o.get("candidates", [])[:8]:
                names = ", ".join(m["label"] or m["name"] for m in c["members"])
                parts.append(f"<li>{c['lat']}, {c['lon']} — {c['matched']}/{c['of']}: {html.escape(names)} "
                             f"(<a href='{html.escape(c['links']['street_view'])}'>Street View</a>)</li>")
            parts.append("</ol>")
        parts.append("</div>")
    for name in ("enf", "aircraft", "adsb", "tones", "bioacoustics", "speech"):
        if name in d:
            body = d[name]
            interp = body.get("interpretation") or body.get("note") or ""
            slim = {k: v for k, v in body.items() if k not in ("track", "trace")}
            parts.append(f"<div class=card><h2>{name}</h2><p>{html.escape(str(interp))}</p>"
                         f"<details><summary>raw</summary><pre>{html.escape(json.dumps(slim, indent=1, default=str)[:20000])}</pre></details></div>")
    css = ("body{font-family:-apple-system,system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;"
           "background:#0f1115;color:#e6e6e6}.card{background:#171a21;border:1px solid #262b36;border-radius:10px;"
           "padding:1rem 1.25rem;margin:1rem 0}img{width:100%}pre{white-space:pre-wrap;font-size:12px}"
           ".muted{color:#8a93a6}.headline{font-size:1.2rem;color:#7cc4ff}th{text-align:left;padding-right:1rem}")
    doc = f"<!doctype html><html><head><meta charset=utf-8><title>osint-analyzier report</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
    dst = Path(dst)
    dst.write_text(doc)
    return dst
