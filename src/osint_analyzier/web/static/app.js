const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let FILE = null, JOB = null, REPORT = null, CURRENT = null;
const view = { s: 1, x: 0, y: 0 };

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

// ---------------------------------------------------------------- capabilities
async function loadCaps() {
  try {
    const c = await api("/api/capabilities");
    const pill = (label, ok, warn) => `<span class="pill ${ok ? "ok" : warn ? "warn" : "bad"}">${label}</span>`;
    $("#caps").innerHTML = [
      pill("ffmpeg", c.ffmpeg), pill("ENF", true), pill("Aircraft/ADS-B", true),
      pill(c.birdnet ? "BirdNET" : "BirdNET (fallback)", c.birdnet, true),
      pill(c.speech_backend ? `Whisper: ${c.speech_backend}` : "Whisper (not installed)", !!c.speech_backend, true),
      pill(c.claude_backend ? `Claude: ${c.claude_backend}` : "Claude (off)", !!c.claude_backend, true),
    ].join("");
    if (!c.claude_backend) { $("#claude").disabled = true; $("#claudebtn").disabled = true; }
  } catch (e) { $("#caps").textContent = "backend unreachable"; }
  try {
    const jobs = await api("/api/jobs");
    $("#history").innerHTML = `<option value="">Previous runs…</option>` +
      jobs.map((j) => `<option value="${esc(j.id)}">${esc(j.id)} ${esc(j.file || "")}</option>`).join("");
  } catch (e) {}
}

// ---------------------------------------------------------------- upload
const drop = $("#drop"), fileIn = $("#file");
const setFile = (f) => { FILE = f; $("#filename").textContent = f ? `${f.name} · ${(f.size / 1e6).toFixed(1)} MB` : ""; $("#go").disabled = !f; };
drop.addEventListener("click", () => fileIn.click());
$("#browse").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); fileIn.click(); });
fileIn.addEventListener("change", () => setFile(fileIn.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("hover"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

$("#go").addEventListener("click", async () => {
  if (!FILE) return;
  const fd = new FormData();
  fd.append("file", FILE);
  fd.append("detectors", [...document.querySelectorAll("input[name=det]:checked")].map((x) => x.value).join(","));
  fd.append("lat", $("#lat").value); fd.append("lon", $("#lon").value); fd.append("radius_km", $("#radius").value);
  fd.append("recorded_at", $("#recorded").value); fd.append("species", $("#species").value); fd.append("month", $("#month").value);
  fd.append("whisper_model", $("#wmodel").value); fd.append("language", $("#lang").value);
  fd.append("adsb", $("#adsb").checked); fd.append("use_birdnet", $("#birdnet").checked);
  fd.append("gbif", $("#gbif").checked); fd.append("claude", $("#claude").checked);
  $("#go").disabled = true; $("#status").textContent = "Uploading…"; $("#log").innerHTML = "";
  try {
    const { job_id } = await api("/api/analyze", { method: "POST", body: fd });
    poll(job_id);
  } catch (e) { $("#status").textContent = "Error: " + e.message; $("#go").disabled = false; }
});
$("#history").addEventListener("change", (e) => e.target.value && poll(e.target.value));

async function poll(id) {
  JOB = id;
  const j = await api(`/api/jobs/${id}`);
  $("#log").innerHTML = (j.log || []).map((l) => `<div>[${l.t.toFixed(1)}s] ${esc(l.msg)}</div>`).join("");
  $("#log").scrollTop = 1e9;
  if (j.status === "running") { $("#status").textContent = "Analyzing…"; return setTimeout(() => poll(id), 800); }
  $("#go").disabled = !FILE;
  if (j.status === "error") { $("#status").textContent = "Failed: " + j.error; return; }
  $("#status").textContent = `Done · job ${id}`;
  render(j.report);
}

// ---------------------------------------------------------------- results
const fileUrl = (name) => `/api/jobs/${JOB}/files/${name}`;
const confBar = (c) => `<span class="conf" style="width:${Math.round((c || 0) * 80)}px"></span> ${(c ?? 0).toFixed ? (c ?? 0).toFixed(2) : c}`;
const statusBadge = (s) => `<span class="badge ${s === "ok" ? "ok" : s === "error" ? "bad" : "warn"}">${esc(s)}</span>`;

function render(rep) {
  REPORT = rep;
  $("#results").hidden = false;
  $("#htmlreport").href = `/api/jobs/${JOB}/report.html`;
  $("#jsonreport").href = fileUrl("report.json");
  renderSummary(rep);
  renderSpecTabs(rep);
  const d = rep.detectors || {};
  renderENF(d.enf); renderAircraft(d.aircraft, d.adsb); renderBio(d.bioacoustics); renderSpeech(d.speech);
}

function renderSummary(rep) {
  const s = rep.summary || {};
  $("#headline").textContent = s.headline || "";
  $("#hyps").innerHTML = (s.hypotheses || []).map((h, i) => `<div class="hyp"><b>${i + 1}. ${esc(h.region)}</b>
    <span class="muted">(${esc(h.basis)})</span> ${confBar(h.confidence)}<div>${esc((h.candidates || []).slice(0, 14).join(", "))}</div></div>`).join("");
  $("#evidence").innerHTML = (s.evidence || []).length ? `<h2 style="margin-top:1rem">Evidence</h2><ul>` +
    s.evidence.map((e) => `<li><span class="badge">${esc(e.detector)}</span> ${esc(e.finding)} <span class="muted">${esc(e.detail || "")}</span></li>`).join("") + "</ul>" : "";
  renderClaude(rep.claude);
}

function renderClaude(c) {
  if (!c) { $("#claudeout").innerHTML = ""; return; }
  if (!c.hypotheses) { $("#claudeout").innerHTML = `<p class="muted">Claude: ${esc(c.status)} ${esc(c.reason || c.error || c.raw || "")}</p>`; return; }
  $("#claudeout").innerHTML = `<h2 style="margin-top:1rem">🧠 Claude synthesis <span class="muted small">${esc(c.backend || "")}</span></h2>` +
    c.hypotheses.map((h) => `<div class="hyp"><b>${esc(h.rank)}. ${esc(h.location)}</b> <span class="muted">${esc(h.granularity || "")}</span> ${confBar(h.confidence)}
      <div>${esc(h.reasoning)}</div></div>`).join("") +
    `<p>${esc(c.overall_assessment || "")}</p>` + ((c.recommended_next_steps || []).length ? "<ul>" + c.recommended_next_steps.map((x) => `<li>${esc(x)}</li>`).join("") + "</ul>" : "");
}
$("#claudebtn").addEventListener("click", async () => {
  $("#claudeout").innerHTML = `<p class="muted">Asking Claude (structured findings only, no audio)…</p>`;
  try { const c = await api(`/api/jobs/${JOB}/claude`, { method: "POST" }); REPORT.claude = c; renderClaude(c); }
  catch (e) { $("#claudeout").innerHTML = `<p class="muted">Claude error: ${esc(e.message)}</p>`; }
});

// ---------------------------------------------------------------- spectrogram viewer
const TABS = [["full", "Full"], ["enf", "ENF zoom"], ["enf_track", "ENF track"], ["aircraft", "Aircraft 20–500 Hz"], ["bird", "Bird band"]];
function renderSpecTabs(rep) {
  const specs = rep.spectrograms || {};
  $("#spectabs").innerHTML = TABS.filter(([k]) => specs[k] && specs[k].file)
    .map(([k, l]) => `<div class="tab" data-k="${k}">${l}</div>`).join("");
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showSpec(t.dataset.k)));
  const first = specs.aircraft ? "full" : Object.keys(specs)[0];
  if (first && specs[first]) showSpec(first);
}
function showSpec(k) {
  CURRENT = { key: k, meta: REPORT.spectrograms[k] };
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.k === k));
  const img = $("#specimg");
  img.onload = () => resetView();
  img.src = fileUrl(CURRENT.meta.file);
  drawMarkers();
}
function tToFrac(t) {
  const m = CURRENT.meta;
  return m.plot_left + ((t - m.t_min) / (m.t_max - m.t_min)) * (m.plot_right - m.plot_left);
}
function drawMarkers() {
  const ov = $("#overlay"); ov.innerHTML = "";
  if (!CURRENT || CURRENT.meta.plot_left === undefined) return;
  const evs = ((REPORT.detectors || {}).aircraft || {}).events || [];
  if (!["full", "aircraft"].includes(CURRENT.key)) return;
  evs.forEach((e) => {
    const l = tToFrac(e.start) * 100, r = tToFrac(e.end) * 100;
    ov.insertAdjacentHTML("beforeend", `<div class="mark" style="left:${l}%;width:${r - l}%"><span>✈ #${e.id}</span></div>`);
  });
}
function apply() { $("#stage").style.transform = `translate(${view.x}px,${view.y}px) scale(${view.s})`; }
function resetView() {
  const v = $("#viewer"), st = $("#stage");
  st.style.width = v.clientWidth + "px";
  const h = $("#specimg").clientHeight;
  view.s = 1; view.x = 0; view.y = Math.max(0, (v.clientHeight - h) / 2); apply();
}
function zoomAt(f, cx, cy) {
  const ns = Math.min(40, Math.max(1, view.s * f));
  view.x = cx - ((cx - view.x) * ns) / view.s; view.y = cy - ((cy - view.y) * ns) / view.s; view.s = ns; apply();
}
function zoomToTime(t0, t1) {
  const k = REPORT.spectrograms.aircraft ? "aircraft" : "full";
  if (CURRENT.key !== k) showSpec(k);
  setTimeout(() => {
    const v = $("#viewer"), W = v.clientWidth;
    const a = tToFrac(Math.max(CURRENT.meta.t_min, t0 - 2)), b = tToFrac(Math.min(CURRENT.meta.t_max, t1 + 2));
    view.s = Math.min(40, Math.max(1, 1 / (b - a))); view.x = -a * W * view.s; view.y = 0; apply();
    v.scrollIntoView({ behavior: "smooth", block: "center" });
  }, 150);
}
(() => {
  const v = $("#viewer"); let drag = null;
  v.addEventListener("wheel", (e) => { e.preventDefault(); const r = v.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  v.addEventListener("mousedown", (e) => { drag = { x: e.clientX - view.x, y: e.clientY - view.y }; v.classList.add("drag"); });
  window.addEventListener("mouseup", () => { drag = null; v.classList.remove("drag"); });
  v.addEventListener("mousemove", (e) => {
    if (drag) { view.x = e.clientX - drag.x; view.y = e.clientY - drag.y; apply(); }
    if (!CURRENT || CURRENT.meta.plot_left === undefined) { $("#readout").textContent = ""; return; }
    const r = v.getBoundingClientRect(), img = $("#specimg");
    const fx = ((e.clientX - r.left - view.x) / view.s) / img.clientWidth, fy = ((e.clientY - r.top - view.y) / view.s) / img.clientHeight;
    const m = CURRENT.meta;
    const tx = (fx - m.plot_left) / (m.plot_right - m.plot_left), ty = (fy - m.plot_top) / (m.plot_bottom - m.plot_top);
    if (tx < 0 || tx > 1 || ty < 0 || ty > 1) { $("#readout").textContent = ""; return; }
    const t = m.t_min + tx * (m.t_max - m.t_min), f = m.f_max - ty * (m.f_max - m.f_min);
    $("#readout").textContent = `t=${t.toFixed(2)} s   f=${f.toFixed(f < 100 ? 3 : 1)} ${CURRENT.key === "enf_track" ? "Hz (ENF)" : "Hz"}`;
  });
  v.addEventListener("dblclick", resetView);
  $("#zin").onclick = () => zoomAt(1.5, v.clientWidth / 2, v.clientHeight / 2);
  $("#zout").onclick = () => zoomAt(1 / 1.5, v.clientWidth / 2, v.clientHeight / 2);
  $("#zreset").onclick = resetView;
  window.addEventListener("resize", () => CURRENT && resetView());
})();

// ---------------------------------------------------------------- detector panels
function renderENF(e) {
  const b = $("#enfcard .body");
  if (!e) { b.innerHTML = `<p class="muted">Not run.</p>`; return; }
  if (e.status !== "ok") { b.innerHTML = `${statusBadge(e.status)} <pre>${esc(e.error)}</pre>`; return; }
  const tr = e.track || {};
  const hrow = (fam) => (e.harmonics[fam] || []).map((h) => `<tr><td>${fam} Hz</td><td>${h.harmonic}</td><td>${h.frequency}</td><td>${h.peak_hz}</td><td>${h.snr_db}</td></tr>`).join("");
  b.innerHTML = `<div class="kpi"><div><small>Grid</small><b>${esc(e.nominal_frequency)}${e.nominal_frequency === "inconclusive" ? "" : " Hz"}</b></div>
    <div><small>Confidence</small><b>${(e.confidence * 100).toFixed(0)}%</b></div>
    <div><small>SNR 50 / 60</small><b>${e.snr_db["50"]} / ${e.snr_db["60"]} dB</b></div>
    <div><small>ENF mean ± sd</small><b>${tr.mean_hz ?? "–"} ± ${tr.std_hz ?? "–"}</b></div></div>
    <p>${esc(e.interpretation)}</p>
    <canvas id="enfcanvas" width="1000" height="200"></canvas>
    <details><summary>Harmonic table</summary><table><tr><th>Family</th><th>k</th><th>Hz</th><th>Peak</th><th>SNR dB</th></tr>${hrow("50")}${hrow("60")}</table></details>
    <div class="inline"><span class="muted">Reference ENF CSV (timestamp,frequency):</span><input type="file" id="enfref" accept=".csv"></div>
    <div id="enfrefout">${e.reference_correlation ? refHtml(e.reference_correlation) : ""}</div>`;
  if (tr.times) drawLine($("#enfcanvas"), tr.times, tr.freqs, tr.nominal);
  $("#enfref").addEventListener("change", async (ev) => {
    const fd = new FormData(); fd.append("file", ev.target.files[0]);
    try { const r = await api(`/api/jobs/${JOB}/enf-reference`, { method: "POST", body: fd }); $("#enfrefout").innerHTML = refHtml(r); }
    catch (err) { $("#enfrefout").innerHTML = `<p class="muted">${esc(err.message)}</p>`; }
  });
}
const refHtml = (r) => r.status !== "ok" ? `<p class="muted">${esc(r.message || r.error)}</p>` :
  `<table><tr><th>#</th><th>Reference start</th><th>Pearson r</th></tr>${r.top_matches.map((m, i) => `<tr><td>${i + 1}</td><td>${esc(m.reference_start_utc || m.reference_start)}</td><td>${m.pearson_r}</td></tr>`).join("")}</table>`;

function drawLine(cv, xs, ys, ref) {
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, p = 34;
  ctx.clearRect(0, 0, W, H);
  const x0 = xs[0], x1 = xs[xs.length - 1]; let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y1 - y0 < 1e-3) { y0 -= 0.01; y1 += 0.01; }
  const X = (x) => p + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * p), Y = (y) => H - p / 1.5 - ((y - y0) / (y1 - y0)) * (H - 1.5 * p);
  ctx.strokeStyle = "#2a3242"; ctx.fillStyle = "#8a94a8"; ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) { const yy = y0 + (i / 4) * (y1 - y0); ctx.beginPath(); ctx.moveTo(p, Y(yy)); ctx.lineTo(W - p, Y(yy)); ctx.stroke(); ctx.fillText(yy.toFixed(3), 0, Y(yy) + 3); }
  ctx.strokeStyle = "#5fb4ff"; ctx.lineWidth = 1.6; ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i])))); ctx.stroke();
  ctx.fillText(`${x0.toFixed(0)} s`, p, H - 4); ctx.fillText(`${x1.toFixed(0)} s`, W - p - 30, H - 4);
}

function renderAircraft(a, adsb) {
  const b = $("#aircard .body");
  if (!a) { b.innerHTML = `<p class="muted">Not run.</p>`; return; }
  if (a.status !== "ok") { b.innerHTML = `${statusBadge(a.status)} <pre>${esc(a.error)}</pre>`; return; }
  const rows = (a.events || []).map((e) => `<tr class="click" data-s="${e.start}" data-e="${e.end}"><td>#${e.id}</td><td>${e.center}s</td>
    <td>${e.f_approach_hz}→${e.f_recede_hz}</td><td>${e.doppler_shift_hz}</td><td>${e.est_speed_kts} kt</td><td>${e.harmonic_tracks}</td><td>${(e.confidence * 100).toFixed(0)}%</td></tr>`).join("");
  b.innerHTML = `<p>${esc(a.interpretation)}</p>
    ${rows ? `<table><tr><th>Event</th><th>CPA</th><th>Hz approach→recede</th><th>Δf</th><th>Speed</th><th>Harm.</th><th>Conf</th></tr>${rows}</table><p class="small muted">Click a row to zoom the spectrogram.</p>` : ""}
    ${(a.broadband_events || []).length ? `<p class="small">Broadband swells: ${a.broadband_events.map((x) => `${x.center}s (+${x.rise_db} dB)`).join(", ")}</p>` : ""}
    <h2 style="margin-top:.8rem">Open ADS-B correlation</h2>
    <div class="inline"><input id="alat" placeholder="lat" value="${esc($("#lat").value)}"><input id="alon" placeholder="lon" value="${esc($("#lon").value)}">
      <input id="arad" placeholder="km" value="${esc($("#radius").value || 40)}"><input id="atime" placeholder="unix time (opt)"><button id="adsbbtn" class="btn">Query aircraft</button></div>
    <div id="adsbout">${adsb ? adsbHtml(adsb) : ""}</div>`;
  b.querySelectorAll("tr.click").forEach((tr) => tr.addEventListener("click", () => zoomToTime(+tr.dataset.s, +tr.dataset.e)));
  $("#adsbbtn").addEventListener("click", async () => {
    $("#adsbout").innerHTML = `<p class="muted">Querying airplanes.live / OpenSky…</p>`;
    try {
      const body = { lat: +$("#alat").value, lon: +$("#alon").value, radius_km: +$("#arad").value || 40, job_id: JOB };
      if ($("#atime").value) body.time = +$("#atime").value;
      const r = await api("/api/adsb", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      $("#adsbout").innerHTML = adsbHtml(r);
    } catch (e) { $("#adsbout").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
  });
}
function adsbHtml(r) {
  const errs = Object.entries(r.errors || {}).map(([k, v]) => `<div class="small muted">${esc(k)}: ${esc(v)}</div>`).join("");
  const ac = (r.aircraft || []).slice(0, 15).map((a) => `<tr><td>${esc(a.callsign || "-")}</td><td>${esc(a.icao24)}</td><td>${esc(a.type || "")}</td>
    <td>${a.alt_ft ?? ""}</td><td>${a.gs_kts ?? ""}</td><td>${a.distance_km}</td><td>${esc(a.source)}</td></tr>`).join("");
  const corr = (r.correlations || []).map((c) => `<li>Event #${c.event_id} → ${c.candidates.slice(0, 3).map((x) => `${esc(x.callsign || x.icao24)} (${esc(x.type || "?")}, ${x.slant_km} km, score ${x.score})`).join("; ") || "no airborne candidates"}</li>`).join("");
  return `<p class="small">${r.aircraft_count} aircraft found · <span class="muted">${esc(r.note)}</span></p>${errs}
    ${corr ? `<ul>${corr}</ul>` : ""}${ac ? `<table><tr><th>Callsign</th><th>ICAO</th><th>Type</th><th>Alt ft</th><th>GS kt</th><th>km</th><th>Src</th></tr>${ac}</table>` : ""}`;
}

function renderBio(bio) {
  const b = $("#biocard .body");
  if (!bio) { b.innerHTML = `<p class="muted">Not run.</p>`; return; }
  if (bio.status !== "ok") { b.innerHTML = `${statusBadge(bio.status)} <pre>${esc(bio.error)}</pre>`; return; }
  const bn = bio.birdnet || {}, fb = bio.fallback || {};
  const sp = (bn.species || []).map((s) => `<tr><td>${esc(s.common_name)}</td><td><i>${esc(s.scientific_name)}</i></td><td>${s.detections}</td><td>${s.max_confidence}</td></tr>`).join("");
  const combo = ((bio.gbif || {}).combined_countries || []).slice(0, 12).map((c) => `<tr><td>${esc(c.country)}</td><td>${c.species_present}</td><td>${c.coverage}</td><td>${c.score}</td></tr>`).join("");
  b.innerHTML = `<p>${esc(bio.interpretation)}</p>
    <p>BirdNET: ${statusBadge(bn.status || "n/a")} ${bn.install_hint ? `<span class="small muted">${esc(bn.install_hint)}</span>` : ""} ${bn.error ? `<pre>${esc(bn.error)}</pre>` : ""}</p>
    ${sp ? `<table><tr><th>Species</th><th>Scientific</th><th>Hits</th><th>Max conf</th></tr>${sp}</table>` : ""}
    ${fb.available ? `<div class="kpi"><div><small>Bird-band activity</small><b>${(fb.activity_ratio * 100).toFixed(1)}%</b></div><div><small>Chirp events</small><b>${fb.events}</b></div><div><small>Median peak</small><b>${fb.peak_hz_median ?? "–"} Hz</b></div><div><small>Likely birdsong</small><b>${fb.likely_birdsong ? "yes" : "no"}</b></div></div>` : ""}
    ${combo ? `<h2>GBIF range overlap</h2><table><tr><th>Country</th><th>Species</th><th>Coverage</th><th>Score</th></tr>${combo}</table>` : ""}
    <div class="inline"><input id="gbifsp" style="width:260px" placeholder="Species, comma-separated"><button class="btn" id="gbifbtn">GBIF lookup</button></div><div id="gbifout"></div>`;
  $("#gbifbtn").addEventListener("click", async () => {
    $("#gbifout").innerHTML = `<p class="muted">Querying GBIF…</p>`;
    try {
      const r = await api("/api/gbif", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ species: $("#gbifsp").value.split(",").map((s) => s.trim()).filter(Boolean) }) });
      $("#gbifout").innerHTML = r.ranges.map((g) => `<p><b>${esc(g.species)}</b> ${statusBadge(g.status)} ${esc(((g.match || {}).scientificName) || "")}<br><span class="small">${(g.countries || []).slice(0, 10).map((c) => `${esc(c.country)} ${(c.share * 100).toFixed(1)}%`).join(" · ")}</span></p>`).join("") +
        (r.combined_countries.length > 0 && r.ranges.length > 1 ? `<p><b>Combined:</b> ${r.combined_countries.slice(0, 10).map((c) => esc(c.country)).join(", ")}</p>` : "");
    } catch (e) { $("#gbifout").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
  });
}

function renderSpeech(s) {
  const b = $("#speechcard .body");
  if (!s) { b.innerHTML = `<p class="muted">Not run.</p>`; return; }
  if (s.status !== "ok") { b.innerHTML = `${statusBadge(s.status)} <p class="small muted">${esc(s.install_hint || s.hint || "")}</p>${s.error ? `<pre>${esc(s.error)}</pre>` : ""}`; return; }
  const c = s.clues || {};
  const list = (arr, f) => (arr || []).length ? arr.map(f).join(", ") : "<span class='muted'>none</span>";
  b.innerHTML = `<div class="kpi"><div><small>Language</small><b>${esc(s.language || "?")}</b></div><div><small>Probability</small><b>${s.language_probability ?? "–"}</b></div><div><small>Backend</small><b>${esc(s.backend)}</b></div></div>
    <p class="small muted">${esc(s.language_regions || "")}</p>
    <table><tr><th>Places</th><td>${list(c.places, (p) => `${esc(p.name)} <span class="muted">(${esc(p.kind)})</span>`)}</td></tr>
    <tr><th>Currency</th><td>${list(c.currencies, (x) => esc(x.currency))}</td></tr>
    <tr><th>Regional terms</th><td>${list(c.regional_terms, (x) => `${esc(x.term)} → ${esc(x.region)}`)}</td></tr>
    <tr><th>Phones</th><td>${list(c.phones, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr>
    <tr><th>Addresses</th><td>${list(c.addresses, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr></table>
    <h2 style="margin-top:.8rem">Transcript</h2><pre>${(s.segments || []).map((g) => `[${g.start.toFixed(1)}–${g.end.toFixed(1)}] ${esc(g.text)}`).join("\n") || "(no speech)"}</pre>`;
}

loadCaps();
