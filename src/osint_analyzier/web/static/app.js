"use strict";
// osint-analyzier web UI — no external dependencies, works fully offline.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = (s) => { s = Math.max(0, +s || 0); const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
const tsLink = (t, label) => `<a href="#" class="ts" data-t="${+t || 0}" title="Play from ${fmtT(t)}">▶ ${esc(label ?? fmtT(t))}</a>`;
const num = (x, d = 2) => (x === null || x === undefined || x === "" || isNaN(+x)) ? "–" : (+x).toFixed(d);

let FILE = null, TAB = "file", RUN = null, REPORT = null, CURRENT = null, POLL = null;
const view = { s: 1, x: 0, y: 0 };

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = await r.text();
    try { const j = JSON.parse(msg); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j); } catch (e) {}
    throw new Error(msg || ("HTTP " + r.status));
  }
  return r.json();
}
const runUrl = (suffix = "") => `/api/runs/${encodeURIComponent(RUN)}${suffix}`;
const fileUrl = (name) => runUrl("/files/" + encodeURIComponent(name));

// ---------------------------------------------------------------- capabilities
async function loadCaps() {
  try {
    const c = await api("/api/capabilities");
    const pill = (label, ok, warn) => `<span class="pill ${ok ? "ok" : warn ? "warn" : "bad"}">${esc(label)}</span>`;
    const cl = c.claude || {};
    $("#caps").innerHTML = [
      pill("ffmpeg", c.ffmpeg),
      pill(c.yt_dlp && c.yt_dlp.installed ? `yt-dlp ${c.yt_dlp.version}` : "yt-dlp (missing)", c.yt_dlp && c.yt_dlp.installed),
      pill("ENF", true), pill("Aircraft/ADS-B", true),
      pill(c.birdnet ? "BirdNET" : "BirdNET (fallback)", c.birdnet, true),
      pill(c.speech_backend ? `Whisper: ${c.speech_backend}` : "Whisper (not installed)", !!c.speech_backend, true),
      pill(cl.ready ? `Claude: ${cl.backend === "cli" ? "CLI" : "API"} ready` : "Claude (not available)", !!cl.ready, true),
    ].join("");
    if (!cl.ready) { $("#claude").disabled = true; $("#claude").checked = false; $("#claudebtn").disabled = true; $("#claudebtn").title = "Install the claude CLI or set ANTHROPIC_API_KEY"; }
    if (!(c.yt_dlp && c.yt_dlp.installed)) $("[data-tab=yt]").title = "yt-dlp is not installed (uv pip install yt-dlp)";
  } catch (e) { $("#caps").innerHTML = '<span class="pill bad">backend unreachable</span>'; }
}

// ---------------------------------------------------------------- input panel
const ytRe = /^https?:\/\/((www|m|music)\.)?(youtube\.com|youtube-nocookie\.com|youtu\.be)\//i;
function ytValid() { const v = $("#yturl").value.trim(); return ytRe.test(v); }
function updateGo() { $("#go").disabled = TAB === "file" ? !FILE : !ytValid(); }
function setTab(t) {
  TAB = t;
  $$(".tabs.big .tab").forEach((x) => x.classList.toggle("active", x.dataset.tab === t));
  $("#pane-file").hidden = t !== "file"; $("#pane-yt").hidden = t !== "yt";
  updateGo();
}
$$(".tabs.big .tab").forEach((t) => t.addEventListener("click", () => setTab(t.dataset.tab)));
const drop = $("#drop"), fileIn = $("#file");
const setFile = (f) => { FILE = f || null; $("#filename").textContent = f ? `${f.name} · ${(f.size / 1e6).toFixed(1)} MB` : ""; updateGo(); };
drop.addEventListener("click", () => fileIn.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileIn.click(); } });
$("#browse").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); fileIn.click(); });
fileIn.addEventListener("change", () => setFile(fileIn.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("hover"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("#yturl").addEventListener("input", () => {
  const v = $("#yturl").value.trim();
  $("#yturl").classList.toggle("bad", !!v && !ytValid());
  $("#yturlmsg").classList.toggle("err", !!v && !ytValid());
  if (v && !ytValid()) $("#yturlmsg").textContent = "That doesn't look like a YouTube link (youtube.com/watch?v=…, youtu.be/…, /shorts/…).";
  updateGo();
});

function buildForm() {
  const fd = new FormData();
  fd.append("detectors", $$("input[name=det]:checked").map((x) => x.value).join(",") || "enf,bioacoustics,speech,aircraft");
  const add = (k, id) => fd.append(k, $(id).value.trim());
  add("lat", "#lat"); add("lon", "#lon"); add("radius_km", "#radius"); add("recorded_at", "#recorded");
  add("species", "#species"); add("whisper_model", "#wmodel"); add("start_s", "#start_s"); add("duration_s", "#duration_s");
  fd.append("adsb", $("#adsb").checked); fd.append("use_birdnet", $("#birdnet").checked);
  fd.append("gbif", $("#gbif").checked); fd.append("claude", $("#claude").checked);
  const ref = $("#enfref").files[0]; if (ref) fd.append("enf_reference", ref);
  return fd;
}

$("#go").addEventListener("click", async () => {
  const fd = buildForm();
  let endpoint;
  if (TAB === "file") { if (!FILE) return; fd.append("file", FILE); endpoint = "/api/analyze"; }
  else { if (!ytValid()) return; fd.append("url", $("#yturl").value.trim()); endpoint = "/api/analyze-url"; }
  $("#go").disabled = true; $("#status").className = "muted";
  $("#status").textContent = TAB === "file" ? "Uploading…" : "Starting…";
  $("#log").hidden = false; $("#log").innerHTML = ""; $("#progress").hidden = false;
  try {
    const { run_id } = await api(endpoint, { method: "POST", body: fd });
    RUN = run_id; $("#results").hidden = true;
    loadRuns(); poll(run_id);
  } catch (e) { fail(e.message); }
});
function fail(msg) { $("#status").className = "err"; $("#status").textContent = "Error: " + msg; $("#progress").hidden = true; updateGo(); }

// ---------------------------------------------------------------- job polling
async function poll(id) {
  clearTimeout(POLL);
  if (id !== RUN) return;
  let j;
  try { j = await api(`/api/runs/${encodeURIComponent(id)}/status`); }
  catch (e) { return fail(e.message); }
  if (id !== RUN) return;
  $("#log").hidden = !(j.log || []).length;
  $("#log").innerHTML = (j.log || []).map((l) => `<div class="${/^Failed/.test(l.msg) ? "err" : ""}">[${num(l.t, 1)}s] ${esc(l.msg)}</div>`).join("");
  $("#log").scrollTop = 1e9;
  if (j.status === "queued" || j.status === "running") {
    const last = (j.log || []).slice(-1)[0];
    $("#status").className = "muted"; $("#status").textContent = (j.status === "queued" ? "Queued… " : "Working… ") + (last ? last.msg : "");
    $("#progress").hidden = false;
    POLL = setTimeout(() => poll(id), 900); return;
  }
  $("#progress").hidden = true; updateGo(); loadRuns();
  if (j.status === "error") { $("#status").className = "err"; $("#status").textContent = "Failed: " + j.error; return; }
  $("#status").className = "muted"; $("#status").textContent = "Done · " + id;
  const full = await api(runUrl());
  render(full.report);
}

async function openRun(id) {
  RUN = id; clearTimeout(POLL);
  $("#log").hidden = true; $("#progress").hidden = true; $("#status").textContent = "";
  $$(".run").forEach((r) => r.classList.toggle("active", r.dataset.id === id));
  try {
    const j = await api(`/api/runs/${encodeURIComponent(id)}/status`);
    if (j.status === "done") { const full = await api(runUrl()); render(full.report); }
    else if (j.status === "error") { $("#results").hidden = true; $("#log").hidden = false; $("#log").innerHTML = `<div class="err">${esc(j.error)}</div>`; }
    else { $("#results").hidden = true; $("#progress").hidden = false; poll(id); }
  } catch (e) { fail(e.message); }
}

// ---------------------------------------------------------------- recent runs
async function loadRuns() {
  try {
    const runs = await api("/api/runs");
    $("#runs").innerHTML = runs.length ? runs.map((r) => {
      const when = r.mtime ? new Date(r.mtime * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      const st = r.status ? `<span class="badge ${r.status === "error" ? "bad" : "warn"}">${esc(r.status)}</span>` : "";
      const src = r.source_type === "youtube" ? '<span class="badge yt">YouTube</span>' : r.source_type === "file" ? '<span class="badge file">file</span>' : "";
      const grid = r.grid ? `<span class="badge">${esc(r.grid)} Hz</span>` : "";
      return `<div class="run ${r.id === RUN ? "active" : ""}" data-id="${esc(r.id)}" title="${esc(r.headline || r.title || r.id)}">
        <div class="t">${esc(r.title || r.id)}</div><div class="m">${src}${grid}${st}<span>${esc(when)}</span></div></div>`;
    }).join("") : '<p class="muted small">No saved runs yet.</p>';
    $$(".run").forEach((el) => el.addEventListener("click", () => openRun(el.dataset.id)));
  } catch (e) { $("#runs").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
}
$("#refreshruns").addEventListener("click", loadRuns);
$("#newrun").addEventListener("click", () => { RUN = null; $("#results").hidden = true; $("#status").textContent = ""; $("#log").hidden = true; $("#progress").hidden = true; $$(".run").forEach((r) => r.classList.remove("active")); window.scrollTo({ top: 0, behavior: "smooth" }); });

// ---------------------------------------------------------------- audio player + timestamps
const player = $("#player");
document.addEventListener("click", (e) => {
  const a = e.target.closest && e.target.closest("a.ts");
  if (!a) return;
  e.preventDefault();
  seek(+a.dataset.t, true);
});
function seek(t, play) {
  if (!player.src) return;
  const go = () => { player.currentTime = Math.max(0, t); if (play) player.play().catch(() => {}); };
  if (player.readyState >= 1) go(); else player.addEventListener("loadedmetadata", go, { once: true });
  $("#player").scrollIntoView({ block: "nearest", behavior: "smooth" });
}
function updatePlayhead() {
  const ph = $("#playhead");
  if (!ph) return;
  if (!CURRENT || CURRENT.meta.plot_left === undefined) { ph.style.display = "none"; return; }
  const t = player.currentTime, m = CURRENT.meta;
  if (t < m.t_min || t > m.t_max) { ph.style.display = "none"; return; }
  ph.style.display = "block"; ph.style.left = (tToFrac(t) * 100) + "%";
}
let raf = null;
player.addEventListener("play", () => { const loop = () => { updatePlayhead(); raf = player.paused ? null : requestAnimationFrame(loop); }; loop(); });
["pause", "seeked", "timeupdate"].forEach((ev) => player.addEventListener(ev, updatePlayhead));

// ---------------------------------------------------------------- results
const confBar = (c) => `<span class="conf" style="width:${Math.round(Math.min(1, +c || 0) * 80)}px"></span>${num(c)}`;
const statusBadge = (s) => `<span class="badge ${s === "ok" ? "ok" : s === "error" ? "bad" : "warn"}">${esc(s)}</span>`;

function render(rep) {
  REPORT = rep;
  $("#results").hidden = false;
  $$(".run").forEach((r) => r.classList.toggle("active", r.dataset.id === RUN));
  const inp = rep.input || {}, src = rep.source || {};
  $("#runtitle").textContent = inp.file || RUN;
  $("#runmeta").textContent = `${src.type === "youtube" ? "YouTube audio" : "Uploaded file"} · ${fmtT(inp.duration_s)} analysed · ${inp.sample_rate} Hz · run ${RUN}`;
  player.src = runUrl("/audio"); player.load();
  $("#htmlreport").href = runUrl("/report.html");
  $("#jsonreport").href = fileUrl("report.json"); $("#jsonreport").setAttribute("download", `${RUN}-report.json`);
  renderSummary(rep); renderSource(src); renderSpecTabs(rep);
  const d = rep.detectors || {};
  renderENF(d.enf); renderAircraft(d.aircraft, d.adsb); renderBio(d.bioacoustics); renderSpeech(d.speech);
  window.scrollTo({ top: $("#results").offsetTop - 60, behavior: "smooth" });
}

function renderSummary(rep) {
  const s = rep.summary || {};
  $("#headline").textContent = s.headline || "";
  $("#hyps").innerHTML = (s.hypotheses || []).map((h, i) => `<div class="hyp"><b>${i + 1}. ${esc(h.region)}</b>
    <span class="muted">(${esc(h.basis)})</span> ${confBar(h.confidence)}<div>${esc((h.candidates || []).slice(0, 14).join(", "))}</div></div>`).join("");
  $("#evidence").innerHTML = (s.evidence || []).length ? `<h2 style="margin-top:1rem">Evidence</h2><ul>${s.evidence.map((e) =>
    `<li><span class="badge">${esc(e.detector)}</span> ${esc(e.finding)} <span class="muted">${esc(e.detail || "")}</span></li>`).join("")}</ul>` : "";
  renderClaude(rep.claude);
}

function renderSource(src) {
  const card = $("#srccard");
  if (!src || src.type !== "youtube") { card.hidden = true; return; }
  card.hidden = false;
  const rows = [["Title", src.title], ["Channel", src.uploader], ["Uploaded", src.upload_date], ["Video length", src.duration ? fmtT(src.duration) : null],
    ["Link", src.webpage_url ? `<a href="${esc(src.webpage_url)}" target="_blank" rel="noopener noreferrer">${esc(src.webpage_url)}</a>` : null],
    ["Clip analysed", src.clip ? `from ${fmtT(src.clip.start_s)}${src.clip.duration_s ? ", " + src.clip.duration_s + " s" : ""}` : null]]
    .filter(([, v]) => v !== null && v !== undefined && v !== "");
  $("#srccard .body").innerHTML = `<dl class="meta">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${k === "Link" ? v : esc(v)}</dd>`).join("")}</dl>`;
}

function renderClaude(c) {
  $("#claudebtn").textContent = c && c.status === "ok" ? "Re-run Claude" : "Run Claude";
  if (!c) { $("#claudeout").innerHTML = '<p class="muted">Not run yet. Click “Run Claude” to get ranked hypotheses from the findings.</p>'; return; }
  if (c.status === "skipped") { $("#claudeout").innerHTML = `<p class="muted">Skipped: ${esc(c.reason)}</p>`; return; }
  if (c.status === "error" || (c.status !== "ok" && !c.hypotheses)) { $("#claudeout").innerHTML = `<p class="err">Claude error: ${esc(c.error || c.reason || c.status)}</p>`; return; }
  if (!c.hypotheses) { $("#claudeout").innerHTML = `<p class="muted">Claude answered with unstructured text (${esc(c.backend)}):</p><pre>${esc(c.raw || "")}</pre>`; return; }
  const list = (a) => (a || []).length ? `<ul class="small">${a.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "";
  $("#claudeout").innerHTML = `<div class="small muted">via ${esc(c.backend || "")}${c.model ? " · " + esc(c.model) : ""}</div>` +
    c.hypotheses.map((h) => `<div class="hyp"><b>${esc(h.rank)}. ${esc(h.location)}</b> <span class="muted">${esc(h.granularity || "")}</span> ${confBar(h.confidence)}
      <div>${esc(h.reasoning)}</div>${list(h.supporting_evidence)}${(h.conflicting_evidence || []).length ? "<div class='small muted'>Conflicting:</div>" + list(h.conflicting_evidence) : ""}</div>`).join("") +
    `<p>${esc(c.overall_assessment || "")}</p>` +
    ((c.recommended_next_steps || []).length ? `<div class="small muted">Recommended next steps</div>${list(c.recommended_next_steps)}` : "");
}
$("#claudebtn").addEventListener("click", async () => {
  if (!RUN) return;
  const btn = $("#claudebtn"); btn.disabled = true;
  $("#claudeout").innerHTML = '<p class="muted">Asking Claude (can take up to ~90 s)… structured findings only, no audio.</p>';
  try { const c = await api(runUrl("/claude"), { method: "POST" }); REPORT.claude = c; renderClaude(c); }
  catch (e) { $("#claudeout").innerHTML = `<p class="err">Claude error: ${esc(e.message)}</p>`; }
  btn.disabled = false;
});

// ---------------------------------------------------------------- spectrogram viewer
const TABS = [["full", "Full"], ["enf", "ENF zoom"], ["enf_track", "ENF track"], ["aircraft", "Aircraft 20–500 Hz"], ["bird", "Bird band"]];
function renderSpecTabs(rep) {
  const specs = rep.spectrograms || {};
  const avail = TABS.filter(([k]) => specs[k] && specs[k].file);
  $("#spectabs").innerHTML = avail.map(([k, l]) => `<div class="tab" data-k="${k}">${l}</div>`).join("");
  $$("#spectabs .tab").forEach((t) => t.addEventListener("click", () => showSpec(t.dataset.k)));
  if (avail.length) showSpec(avail[0][0]); else { CURRENT = null; $("#specimg").removeAttribute("src"); $("#overlay").innerHTML = ""; }
}
function showSpec(k) {
  CURRENT = { key: k, meta: REPORT.spectrograms[k] };
  $$("#spectabs .tab").forEach((t) => t.classList.toggle("active", t.dataset.k === k));
  const img = $("#specimg");
  img.onload = () => { resetView(); drawMarkers(); };
  img.src = fileUrl(CURRENT.meta.file);
}
function tToFrac(t) {
  const m = CURRENT.meta;
  return m.plot_left + ((t - m.t_min) / (m.t_max - m.t_min || 1)) * (m.plot_right - m.plot_left);
}
function drawMarkers() {
  const ov = $("#overlay"); ov.innerHTML = '<div class="playhead" id="playhead" style="display:none"></div>';
  if (!CURRENT || CURRENT.meta.plot_left === undefined) return;
  if (["full", "aircraft"].includes(CURRENT.key)) {
    (((REPORT.detectors || {}).aircraft || {}).events || []).forEach((e) => {
      const l = tToFrac(e.start) * 100, r = tToFrac(e.end) * 100;
      ov.insertAdjacentHTML("beforeend", `<div class="mark" style="left:${l}%;width:${Math.max(0.2, r - l)}%"><span>✈ #${e.id}</span></div>`);
    });
  }
  updatePlayhead();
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
  if (!CURRENT || CURRENT.key !== k) showSpec(k);
  setTimeout(() => {
    const v = $("#viewer"), W = v.clientWidth;
    const a = tToFrac(Math.max(CURRENT.meta.t_min, t0 - 2)), b = tToFrac(Math.min(CURRENT.meta.t_max, t1 + 2));
    view.s = Math.min(40, Math.max(1, 1 / (b - a))); view.x = -a * W * view.s; view.y = 0; apply();
    v.scrollIntoView({ behavior: "smooth", block: "center" });
  }, 200);
}
function cursorTF(e) {
  if (!CURRENT || CURRENT.meta.plot_left === undefined) return null;
  const v = $("#viewer"), r = v.getBoundingClientRect(), img = $("#specimg");
  const fx = ((e.clientX - r.left - view.x) / view.s) / img.clientWidth, fy = ((e.clientY - r.top - view.y) / view.s) / img.clientHeight;
  const m = CURRENT.meta;
  const tx = (fx - m.plot_left) / (m.plot_right - m.plot_left), ty = (fy - m.plot_top) / (m.plot_bottom - m.plot_top);
  if (tx < 0 || tx > 1 || ty < 0 || ty > 1) return null;
  return { t: m.t_min + tx * (m.t_max - m.t_min), f: m.f_max - ty * (m.f_max - m.f_min) };
}
(() => {
  const v = $("#viewer"); let drag = null;
  v.addEventListener("wheel", (e) => { e.preventDefault(); const r = v.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  v.addEventListener("mousedown", (e) => { drag = { x: e.clientX - view.x, y: e.clientY - view.y, sx: e.clientX, sy: e.clientY, moved: false }; });
  window.addEventListener("mouseup", (e) => {
    if (drag && !drag.moved) { const p = cursorTF(e); if (p && v.contains(e.target)) seek(p.t, true); }
    drag = null; v.classList.remove("drag");
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    if (Math.abs(e.clientX - drag.sx) + Math.abs(e.clientY - drag.sy) > 4) { drag.moved = true; v.classList.add("drag"); }
    if (drag.moved) { view.x = e.clientX - drag.x; view.y = e.clientY - drag.y; apply(); }
  });
  v.addEventListener("mousemove", (e) => {
    const p = cursorTF(e);
    $("#readout").textContent = p ? `t=${p.t.toFixed(2)} s   f=${p.f.toFixed(p.f < 100 ? 3 : 1)} Hz` : "";
  });
  v.addEventListener("mouseleave", () => { $("#readout").textContent = ""; });
  v.addEventListener("dblclick", resetView);
  $("#zin").onclick = () => zoomAt(1.5, v.clientWidth / 2, v.clientHeight / 2);
  $("#zout").onclick = () => zoomAt(1 / 1.5, v.clientWidth / 2, v.clientHeight / 2);
  $("#zreset").onclick = resetView;
  window.addEventListener("resize", () => CURRENT && resetView());
})();

// ---------------------------------------------------------------- detector panels
const noRun = '<p class="muted">Not run.</p>';
function failed(b, x) { b.innerHTML = `${statusBadge(x.status)} <p class="small muted">${esc(x.install_hint || x.hint || "")}</p>${x.error ? `<pre>${esc(x.error)}</pre>` : ""}`; }

function renderENF(e) {
  const b = $("#enfcard .body");
  if (!e) { b.innerHTML = noRun; return; }
  if (e.status !== "ok") return failed(b, e);
  const tr = e.track || {}, snr = e.snr_db || {};
  const hrow = (fam) => ((e.harmonics || {})[fam] || []).map((h) => `<tr><td>${fam} Hz</td><td>${h.harmonic}</td><td>${h.frequency}</td><td>${h.peak_hz}</td><td>${h.snr_db}</td></tr>`).join("");
  const regions = ((e.regions || {}).regions || []);
  b.innerHTML = `<div class="kpi"><div><small>Grid</small><b>${esc(e.nominal_frequency)}${e.nominal_frequency === "inconclusive" ? "" : " Hz"}</b></div>
    <div><small>Confidence</small><b>${num((e.confidence || 0) * 100, 0)}%</b></div>
    <div><small>SNR 50 / 60</small><b>${snr["50"] ?? "–"} / ${snr["60"] ?? "–"} dB</b></div>
    <div><small>ENF mean ± sd</small><b>${tr.mean_hz ?? "–"} ± ${tr.std_hz ?? "–"}</b></div></div>
    <p>${esc(e.interpretation)}</p>${regions.length ? `<p class="small muted">Grid regions: ${esc(regions.slice(0, 12).join(", "))}</p>` : ""}
    ${tr.times ? '<canvas id="enfcanvas" width="1000" height="200"></canvas>' : ""}
    <details><summary>Harmonic table</summary><table><tr><th>Family</th><th>k</th><th>Hz</th><th>Peak</th><th>SNR dB</th></tr>${hrow("50")}${hrow("60")}</table></details>
    <div id="enfrefout">${e.reference_correlation ? refHtml(e.reference_correlation) : ""}</div>
    <div class="inline"><span class="muted small">Reference ENF CSV (timestamp,frequency):</span><input type="file" id="enfref2" accept=".csv"></div>`;
  if (tr.times) drawLine($("#enfcanvas"), tr.times, tr.freqs);
  $("#enfref2").addEventListener("change", async (ev) => {
    if (!ev.target.files[0]) return;
    const fd = new FormData(); fd.append("file", ev.target.files[0]);
    try { const r = await api(runUrl("/enf-reference"), { method: "POST", body: fd }); $("#enfrefout").innerHTML = refHtml(r); }
    catch (err) { $("#enfrefout").innerHTML = `<p class="err small">${esc(err.message)}</p>`; }
  });
}
const refHtml = (r) => r.status !== "ok" ? `<p class="muted small">${esc(r.message || r.error || r.status)}</p>` :
  `<table><tr><th>#</th><th>Reference start</th><th>Pearson r</th></tr>${(r.top_matches || []).map((m, i) => `<tr><td>${i + 1}</td><td>${esc(m.reference_start_utc || m.reference_start)}</td><td>${m.pearson_r}</td></tr>`).join("")}</table>`;

function drawLine(cv, xs, ys) {
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, p = 40;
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
  if (!a) { b.innerHTML = noRun; return; }
  if (a.status !== "ok") return failed(b, a);
  const rows = (a.events || []).map((e) => `<tr class="click" data-s="${e.start}" data-e="${e.end}"><td>#${e.id}</td><td>${tsLink(e.center, num(e.center, 1) + " s")}</td>
    <td>${e.f_approach_hz}→${e.f_recede_hz}</td><td>${e.doppler_shift_hz}</td><td>${e.est_speed_kts} kt</td><td>${e.harmonic_tracks}</td><td>${num((e.confidence || 0) * 100, 0)}%</td></tr>`).join("");
  b.innerHTML = `<p>${esc(a.interpretation)}</p>
    ${rows ? `<table><tr><th>Event</th><th>Closest approach</th><th>Hz approach→recede</th><th>Δf</th><th>Speed</th><th>Harm.</th><th>Conf</th></tr>${rows}</table><p class="small muted">▶ plays the audio there. Click a row to zoom the spectrogram.</p>` : ""}
    ${(a.broadband_events || []).length ? `<p class="small">Broadband swells: ${a.broadband_events.map((x) => `${tsLink(x.center, num(x.center, 1) + " s")} (+${x.rise_db} dB)`).join(", ")}</p>` : ""}
    <h2 style="margin-top:.8rem">Open ADS-B correlation</h2>
    <div class="inline"><input id="alat" placeholder="lat" value="${esc($("#lat").value)}"><input id="alon" placeholder="lon" value="${esc($("#lon").value)}">
      <input id="arad" placeholder="km" value="${esc($("#radius").value || 40)}"><input id="atime" placeholder="unix time (opt)"><button id="adsbbtn" class="btn">Query aircraft</button></div>
    <div id="adsbout">${adsb ? adsbHtml(adsb) : ""}</div>`;
  $$("tr.click", b).forEach((tr) => tr.addEventListener("click", (ev) => { if (ev.target.closest("a.ts")) return; zoomToTime(+tr.dataset.s, +tr.dataset.e); }));
  $("#adsbbtn").addEventListener("click", async () => {
    $("#adsbout").innerHTML = '<p class="muted">Querying airplanes.live / OpenSky…</p>';
    try {
      const body = { lat: +$("#alat").value, lon: +$("#alon").value, radius_km: +$("#arad").value || 40, run_id: RUN };
      if ($("#atime").value) body.time = +$("#atime").value;
      const r = await api("/api/adsb", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      $("#adsbout").innerHTML = adsbHtml(r);
    } catch (e) { $("#adsbout").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  });
}
function adsbHtml(r) {
  if (!r || r.status === "error") return `<p class="err small">${esc((r && r.error) || "error")}</p>`;
  const errs = Object.entries(r.errors || {}).map(([k, v]) => `<div class="small muted">${esc(k)}: ${esc(v)}</div>`).join("");
  const ac = (r.aircraft || []).slice(0, 15).map((a) => `<tr><td>${esc(a.callsign || "-")}</td><td>${esc(a.icao24)}</td><td>${esc(a.type || "")}</td>
    <td>${a.alt_ft ?? ""}</td><td>${a.gs_kts ?? ""}</td><td>${a.distance_km}</td><td>${esc(a.source)}</td></tr>`).join("");
  const corr = (r.correlations || []).map((c) => `<li>Event #${c.event_id} → ${(c.candidates || []).slice(0, 3).map((x) => `${esc(x.callsign || x.icao24)} (${esc(x.type || "?")}, ${x.slant_km} km, score ${x.score})`).join("; ") || "no airborne candidates"}</li>`).join("");
  return `<p class="small">${r.aircraft_count ?? 0} aircraft found · <span class="muted">${esc(r.note || "")}</span></p>${errs}
    ${corr ? `<ul>${corr}</ul>` : ""}${ac ? `<table><tr><th>Callsign</th><th>ICAO</th><th>Type</th><th>Alt ft</th><th>GS kt</th><th>km</th><th>Src</th></tr>${ac}</table>` : ""}`;
}

function renderBio(bio) {
  const b = $("#biocard .body");
  if (!bio) { b.innerHTML = noRun; return; }
  if (bio.status !== "ok") return failed(b, bio);
  const bn = bio.birdnet || {}, fb = bio.fallback || {};
  const sp = (bn.species || []).map((s) => `<tr><td>${esc(s.common_name)}</td><td><i>${esc(s.scientific_name)}</i></td><td>${s.detections}</td><td>${s.max_confidence}</td></tr>`).join("");
  const dets = (bn.detections || []).slice(0, 60).map((d) => `<tr><td>${tsLink(d.start, fmtT(d.start))}</td><td>${esc(d.common_name)}</td><td>${d.confidence}</td></tr>`).join("");
  const segs = (fb.segments || []).slice(0, 40).map((s) => `<tr><td>${tsLink(s.start, fmtT(s.start))}</td><td>${num(s.end - s.start, 2)} s</td><td>${s.peak_hz ?? "–"} Hz</td></tr>`).join("");
  const combo = ((bio.gbif || {}).combined_countries || []).slice(0, 12).map((c) => `<tr><td>${esc(c.country)}</td><td>${c.species_present}</td><td>${c.coverage}</td><td>${c.score}</td></tr>`).join("");
  b.innerHTML = `<p>${esc(bio.interpretation)}</p>
    <p>BirdNET: ${statusBadge(bn.status || "n/a")} ${bn.install_hint ? `<span class="small muted">${esc(bn.install_hint)}</span>` : ""} ${bn.error ? `<pre>${esc(bn.error)}</pre>` : ""}</p>
    ${sp ? `<table><tr><th>Species</th><th>Scientific</th><th>Hits</th><th>Max conf</th></tr>${sp}</table>` : ""}
    ${dets ? `<details open><summary>Detections (click ▶ to listen)</summary><table><tr><th>Time</th><th>Species</th><th>Conf</th></tr>${dets}</table></details>` : ""}
    ${fb.available ? `<div class="kpi"><div><small>Bird-band activity</small><b>${num((fb.activity_ratio || 0) * 100, 1)}%</b></div><div><small>Chirp events</small><b>${fb.events}</b></div><div><small>Median peak</small><b>${fb.peak_hz_median ?? "–"} Hz</b></div><div><small>Likely birdsong</small><b>${fb.likely_birdsong ? "yes" : "no"}</b></div></div>` : ""}
    ${segs ? `<details><summary>Bird-band chirp events</summary><table><tr><th>Time</th><th>Length</th><th>Peak</th></tr>${segs}</table></details>` : ""}
    ${combo ? `<h2>GBIF range overlap</h2><table><tr><th>Country</th><th>Species</th><th>Coverage</th><th>Score</th></tr>${combo}</table>` : ""}
    <div class="inline"><input id="gbifsp" style="width:260px" placeholder="Species, comma-separated"><button class="btn" id="gbifbtn">GBIF lookup</button></div><div id="gbifout"></div>`;
  $("#gbifbtn").addEventListener("click", async () => {
    $("#gbifout").innerHTML = '<p class="muted">Querying GBIF…</p>';
    try {
      const r = await api("/api/gbif", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ species: $("#gbifsp").value.split(",").map((s) => s.trim()).filter(Boolean) }) });
      $("#gbifout").innerHTML = r.ranges.map((g) => `<p><b>${esc(g.species)}</b> ${statusBadge(g.status)} ${esc(((g.match || {}).scientificName) || "")}<br><span class="small">${(g.countries || []).slice(0, 10).map((c) => `${esc(c.country)} ${num(c.share * 100, 1)}%`).join(" · ")}</span></p>`).join("") +
        ((r.combined_countries || []).length > 0 && r.ranges.length > 1 ? `<p><b>Combined:</b> ${r.combined_countries.slice(0, 10).map((c) => esc(c.country)).join(", ")}</p>` : "");
    } catch (e) { $("#gbifout").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  });
}

function renderSpeech(s) {
  const b = $("#speechcard .body");
  if (!s) { b.innerHTML = noRun; return; }
  if (s.status !== "ok") return failed(b, s);
  const c = s.clues || {};
  const list = (arr, f) => (arr || []).length ? arr.map(f).join(", ") : "<span class='muted'>none</span>";
  const segs = (s.segments || []).map((g) => `<tr class="click"><td>${tsLink(g.start, fmtT(g.start))}</td><td>${esc(g.text)}</td></tr>`).join("");
  b.innerHTML = `<div class="kpi"><div><small>Language</small><b>${esc(s.language || "?")}</b></div><div><small>Probability</small><b>${s.language_probability ?? "–"}</b></div><div><small>Backend</small><b>${esc(s.backend)}</b></div></div>
    <p class="small muted">${esc(s.language_regions || "")}</p>
    <table><tr><th>Places</th><td>${list(c.places, (p) => `${esc(p.name)} <span class="muted">(${esc(p.kind)})</span>`)}</td></tr>
    <tr><th>Currency</th><td>${list(c.currencies, (x) => esc(x.currency))}</td></tr>
    <tr><th>Regional terms</th><td>${list(c.regional_terms, (x) => `${esc(x.term)} → ${esc(x.region)}`)}</td></tr>
    <tr><th>Phones</th><td>${list(c.phones, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr>
    <tr><th>Addresses</th><td>${list(c.addresses, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr></table>
    <h2 style="margin-top:.8rem">Transcript</h2>${segs ? `<table><tr><th>Time</th><th>Text</th></tr>${segs}</table>` : '<p class="muted">(no speech detected)</p>'}`;
}

loadCaps(); loadRuns();
