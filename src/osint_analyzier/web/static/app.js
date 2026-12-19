"use strict";
// osint-analyzier web UI — no external dependencies, works fully offline.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = (s) => { s = Math.max(0, +s || 0); const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
const tsLink = (t, label) => `<a href="#" class="ts" data-t="${+t || 0}" title="Play from ${fmtT(t)}">▶ ${esc(label ?? fmtT(t))}</a>`;
const num = (x, d = 2) => (x === null || x === undefined || x === "" || isNaN(+x)) ? "–" : (+x).toFixed(d);

let CAPS = null;
let FILE = null, TAB = "file", RUN = null, REPORT = null, CURRENT = null, POLL = null;
const view = { s: 1, x: 0, y: 0 };

const provider = () => $("#provider").value;
$("#provider").addEventListener("change", loadCaps);
async function api(path, opts) {
  if (opts?.method === "POST" && /\/(claude|translate|bio-judgement|visuals\/(analyze|businesses))$/.test(path))
    path += "?provider=" + encodeURIComponent(provider());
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
    CAPS = c;
    $("#lipready").textContent = c.lipreading ? "Local model ready." : "Install with osint-analyzier setup-lipreading.";
    const pill = (label, ok, warn) => `<span class="pill ${ok ? "ok" : warn ? "warn" : "bad"}">${esc(label)}</span>`;
    const cl = c.providers[provider()];
    $("#caps").innerHTML = [
      pill("ffmpeg", c.ffmpeg),
      pill(c.yt_dlp && c.yt_dlp.installed ? `yt-dlp ${c.yt_dlp.version}` : "yt-dlp (missing)", c.yt_dlp && c.yt_dlp.installed),
      pill("ENF", true), pill("Aircraft/ADS-B", true),
      pill(c.birdnet ? "BirdNET" : "BirdNET (fallback)", c.birdnet, true),
      pill(c.speech_backend ? `Whisper: ${c.speech_backend}` : "Whisper (not installed)", !!c.speech_backend, true),
      pill("YAMNet", c.yamnet, true),
      pill(provider() + (cl.ready ? " configured" : " unavailable"), !!cl.ready, true),
    ].join("");
    const pills = $$("#caps .pill"), bad = pills.filter((x) => x.classList.contains("bad")).length, warn = pills.filter((x) => x.classList.contains("warn")).length;
    const ready = pills.length - bad - warn;
    $(".capsbox").className = "capsbox " + (bad ? "bad" : warn ? "warn" : "ok");
    $("#capstext").textContent = `${ready} of ${pills.length} tools ready`;
    $("#claude").disabled = $("#claudebtn").disabled = !cl.ready;
    if (!cl.ready) $("#claude").checked = false;
    $("#providerstatus").textContent = cl.ready ? "" : ({openai:"Set OPENAI_API_KEY", codex:"Install Codex CLI and sign in", claude:"Install Claude CLI or set ANTHROPIC_API_KEY"})[provider()];
    $("#claudebtn").title = cl.ready ? "" : "Configure the selected backend first";
    if (!$("#review").hidden && REPORT) drawReview();
    if (!(c.yt_dlp && c.yt_dlp.installed)) $(".srccard[data-tab=yt]").title = "yt-dlp is not installed (uv pip install yt-dlp)";
  } catch (e) { $("#caps").innerHTML = '<span class="pill bad">backend unreachable</span>'; $(".capsbox").className = "capsbox bad"; $("#capstext").textContent = "Backend unreachable"; }
}

// ---------------------------------------------------------------- input panel
const ytRe = /^https?:\/\/((www|m|music)\.)?(youtube\.com|youtube-nocookie\.com|youtu\.be)\//i;
const igRe = /^https?:\/\/((www|m)\.)?(instagram\.com|instagr\.am)\/([^/?#]+\/)?(p|reels?|tv)\/[A-Za-z0-9_-]{5,}/i;
function ytValid() { const v = $("#yturl").value.trim(); return ytRe.test(v) || igRe.test(v); }
let IMGS = [];
const PENDING_FRAMES = {};
function updateGo() { $("#go").disabled = TAB === "file" ? !FILE : TAB === "img" ? !IMGS.length : !ytValid(); updateSummary(); }
function setTab(t) {
  TAB = t;
  $$(".srccard").forEach((x) => { x.classList.toggle("active", x.dataset.tab === t); x.setAttribute("aria-selected", x.dataset.tab === t); });
  $("#pane-file").hidden = t !== "file"; $("#pane-yt").hidden = t !== "yt"; $("#pane-img").hidden = t !== "img";
  $("#audiosteps").hidden = t === "img"; $("#clipwin").hidden = t === "img";
  updateGo();
}
$$(".srccard").forEach((t) => t.addEventListener("click", () => setTab(t.dataset.tab)));

// frames for visual geolocation, grabbed from the video once the run finishes
const FRAME_MODES = {
  none: ["", "", "No frame grabs. You can still grab frames later from the run's Visuals tab."],
  every: ["Grab a frame every (s)", "5", "Frames are grabbed when the run finishes and appear in its Visuals tab."],
  scene: ["Scene-change threshold (0–1)", "0.3", "A frame is grabbed whenever the shot changes."],
  times: ["Times in seconds (or m:ss)", "12, 45.5, 1:30", "One frame at each time you list, counted from the clip start."],
};
let FMODE = "none";
function setFrameMode(m) {
  FMODE = m;
  $$("#framemodes .chip").forEach((x) => x.classList.toggle("active", x.dataset.mode === m));
  const [label, ph, note] = FRAME_MODES[m];
  $("#framefields").hidden = m === "none"; $("#flabel").textContent = label; $("#fval").placeholder = ph; $("#fval").value = "";
  $("#fnote").textContent = note + (m !== "none" ? " Audio-only files have no video, so no frames." : "");
  updateSummary();
}
$$("#framemodes .chip").forEach((x) => x.addEventListener("click", () => setFrameMode(x.dataset.mode)));
const parseTimes = (v) => v.split(/[,;\s]+/).filter(Boolean).map((x) => x.includes(":") ? x.split(":").reduce((a, b) => a * 60 + (+b), 0) : +x).filter((x) => !isNaN(x));
function frameRequest() {
  if (FMODE === "none" || TAB === "img") return null;
  const v = $("#fval").value.trim() || $("#fval").placeholder, max = +$("#fmax").value || 12;
  if (FMODE === "every") return { every_s: +v || 5, times: [], scene: null, max_frames: max };
  if (FMODE === "scene") return { scene: +v || 0.3, times: [], every_s: null, max_frames: max };
  const times = parseTimes(v);
  return times.length ? { times, every_s: null, scene: null, max_frames: max } : null;
}
const lipHints = {
  auto: "Use Speech hints when available, otherwise read lips from video alone.",
  visual: "Ignore audio for lip reading. Other audio detectors still run independently.",
  compare: "Compare independent lip reading and Speech transcripts side by side.",
  assisted: "Show both the independent guess and a version guided by Speech timestamps."
};
function lipMode() {
  return $("#lipenabled").checked ? $("#lipmode").value : "off";
}
function updateSummary() {
  const mode = lipMode();
  $("#lipmode").disabled = mode === "off";
  $("#liphelp").textContent = ["compare", "assisted"].includes(mode) && !$("input[value=speech]").checked
    ? "Turn on Speech above to use audio in this mode." : lipHints[$("#lipmode").value];
  const li = (k, v, c) => `<li style="--dc:var(${c})"><span><span class="k">${esc(k)}</span>${esc(v)}</span></li>`;
  const src = TAB === "file" ? (FILE ? FILE.name : "Audio or video file · none chosen yet")
    : TAB === "yt" ? ($("#yturl").value.trim() || "Video link · none pasted yet")
    : (IMGS.length ? `${IMGS.length} image(s)` : "Screengrabs · none chosen yet");
  const out = [li("Source", src, "--acc")];
  if (TAB === "img") out.push(li("Next", "Open the run's Visuals tab to geolocate", "--speech"));
  else {
    const dets = $$("input[name=det]:checked").map((x) => x.value);
    const fr = frameRequest();
    out.push(li("Frames", FMODE === "none" ? "None" : fr ? `${$$("#framemodes .chip.active")[0].textContent} · ${fr.every_s ?? fr.scene ?? fr.times.join(", ")} · max ${fr.max_frames}` : "Enter at least one time", "--speech"));
    out.push(li("Detectors", `${dets.length} of ${$$('input[name=det]').length} on`, "--bird"));
    if (mode !== "off") out.push(li("Lip reading", $("#lipmode").selectedOptions[0].textContent, "--vis"));
    if (dets.includes("enf") && $("#enfmatch").checked) out.push(li("Downloads", "Grid logs if needed, about 70 MB a month (cached)", "--enf"));
  }
  $("#runsummary").innerHTML = out.join("");
}
["#fval", "#fmax"].forEach((id) => $(id).addEventListener("input", updateSummary));
$$("input[name=det], #enfmatch, #lipenabled, #lipmode").forEach((x) => x.addEventListener("change", updateSummary));
const drop = $("#drop"), fileIn = $("#file");
const setFile = (f) => { FILE = f || null; $("#filename").textContent = f ? `${f.name} · ${(f.size / 1e6).toFixed(1)} MB` : ""; updateGo(); };
drop.addEventListener("click", () => fileIn.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileIn.click(); } });
$("#browse").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); fileIn.click(); });
fileIn.addEventListener("change", () => setFile(fileIn.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("hover"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
const imgDrop = $("#imgdrop"), imgIn = $("#imgfiles");
const setImgs = (fs) => { IMGS = [...(fs || [])]; $("#imgnames").textContent = IMGS.length ? `${IMGS.length} image(s): ${IMGS.map((f) => f.name).join(", ").slice(0, 160)}` : ""; updateGo(); };
imgDrop.addEventListener("click", () => imgIn.click());
$("#imgbrowse").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); imgIn.click(); });
imgIn.addEventListener("change", () => setImgs(imgIn.files));
["dragenter", "dragover"].forEach((ev) => imgDrop.addEventListener(ev, (e) => { e.preventDefault(); imgDrop.classList.add("hover"); }));
["dragleave", "drop"].forEach((ev) => imgDrop.addEventListener(ev, (e) => { e.preventDefault(); imgDrop.classList.remove("hover"); }));
imgDrop.addEventListener("drop", (e) => setImgs(e.dataTransfer.files));
$("#yturl").addEventListener("input", () => {
  const v = $("#yturl").value.trim();
  $("#yturl").classList.toggle("bad", !!v && !ytValid());
  $("#yturlmsg").classList.toggle("err", !!v && !ytValid());
  if (v && !ytValid()) $("#yturlmsg").textContent = "That doesn't look like a YouTube video or an Instagram post/reel link (youtube.com/watch?v=…, youtu.be/…, instagram.com/reel/…, instagram.com/p/…).";
  updateGo();
});

function buildForm() {
  const fd = new FormData();
  fd.append("lipreading", lipMode());
  fd.append("ai_backend", provider());
  ['verify_birds', 'local_translation', 'diarize', 'multilingual', 'enhance'].forEach(k => fd.append(k, $("#"+k).checked));
  fd.append("detectors", "references,context," + ( $$("input[name=det]:checked").map((x) => x.value).join(",") || (lipMode() === "off" ? "enf,bioacoustics,speech,aircraft,tones" : "")));
  const add = (k, id) => fd.append(k, $(id).value.trim());
  add("lat", "#lat"); add("lon", "#lon"); add("radius_km", "#radius"); add("recorded_at", "#recorded");
  add("species", "#species"); add("whisper_model", "#wmodel"); add("start_s", "#start_s"); add("duration_s", "#duration_s");
  fd.append("adsb", $("#adsb").checked); fd.append("use_birdnet", $("#birdnet").checked);
  fd.append("gbif", $("#gbif").checked); fd.append("claude", $("#claude").checked);
  const ref = $("#enfref").files[0]; if (ref) fd.append("enf_reference", ref);
  fd.append("enf_match", $("#enfmatch").checked); add("enf_from", "#enffrom"); add("enf_to", "#enfto");
  return fd;
}

$("#go").addEventListener("click", async () => {
  if (TAB === "img") {
    if (!IMGS.length) return;
    const fd = new FormData(); IMGS.forEach((f) => fd.append("files", f));
    $("#go").disabled = true; $("#status").className = "muted"; $("#status").textContent = "Uploading images…";
    try {
      const { run_id } = await api("/api/visual-runs", { method: "POST", body: fd });
      RUN = run_id; loadRuns(); setImgs([]); $("#status").textContent = "Done · " + run_id;
      const full = await api(runUrl()); needsReview(full.report) ? showReview(full.report) : render(full.report);
    } catch (e) { fail(e.message); }
    return;
  }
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
    const fr = frameRequest(); if (fr) PENDING_FRAMES[run_id] = fr;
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
  const fr = PENDING_FRAMES[id]; delete PENDING_FRAMES[id];
  if (fr) {
    $("#status").textContent = "Grabbing frames for the Visuals tab…"; $("#progress").hidden = false;
    try { await api(runUrl("/visuals/frames"), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(fr) }); $("#status").textContent = "Done · " + id; }
    catch (e) { $("#status").className = "err"; $("#status").textContent = "Run done, but no frames: " + e.message; }
    $("#progress").hidden = true;
  }
  const full = await api(runUrl());
  needsReview(full.report) ? showReview(full.report) : render(full.report);
}

async function openRun(id) {
  RUN = id; clearTimeout(POLL);
  $("#log").hidden = true; $("#progress").hidden = true; $("#status").textContent = "";
  $$(".run").forEach((r) => r.classList.toggle("active", r.dataset.id === id));
  try {
    const j = await api(`/api/runs/${encodeURIComponent(id)}/status`);
    if (j.status === "done") { const full = await api(runUrl()); render(full.report); }
    else if (j.status === "error") { showHome(); $("#log").hidden = false; $("#log").hidden = false; $("#log").innerHTML = `<div class="err">${esc(j.error)}</div>`; }
    else { showHome(); $("#progress").hidden = false; poll(id); }
  } catch (e) { fail(e.message); }
}

// ---------------------------------------------------------------- recent runs
let RUNS = [], RFILTER = "all";
const SRC_COLOR = { youtube: "--enf", instagram: "--air", file: "--acc2", images: "--speech" };
async function loadRuns() {
  try { RUNS = await api("/api/runs"); drawRuns(); }
  catch (e) { $("#runs").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
}
function drawRuns() {
  const q = $("#runsearch").value.trim().toLowerCase();
  const runs = RUNS.filter((r) => (RFILTER === "all" || r.source_type === RFILTER) && (!q || `${r.title} ${r.headline} ${r.id}`.toLowerCase().includes(q)));
  $("#runcount").textContent = RUNS.length ? (runs.length === RUNS.length ? RUNS.length : `${runs.length} of ${RUNS.length}`) : "";
  {
    $("#runs").innerHTML = runs.length ? runs.map((r) => {
      const when = r.mtime ? new Date(r.mtime * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      const st = r.status ? `<span class="badge ${r.status === "error" ? "bad" : "warn"}">${esc(r.status)}</span>` : "";
      const src = r.source_type === "youtube" ? '<span class="badge yt">YouTube</span>' : r.source_type === "instagram" ? '<span class="badge ig">Instagram</span>' : r.source_type === "file" ? '<span class="badge file">file</span>' : r.source_type === "images" ? '<span class="badge file">images</span>' : "";
      const nimg = r.images ? `<span class="badge">${r.images} img</span>` : "";
      const grid = r.grid ? `<span class="badge">${esc(r.grid)} Hz</span>` : "";
      return `<div class="run ${r.id === RUN ? "active" : ""}" data-id="${esc(r.id)}" title="${esc(r.headline || r.title || r.id)}" style="--rc:var(${SRC_COLOR[r.source_type] || "--muted"})" tabindex="0" role="button">
        <div class="t">${esc(r.title || r.id)}</div><div class="m">${src}${grid}${nimg}${st}<span class="when">${esc(when)}</span></div></div>`;
    }).join("") : `<p class="muted small">${RUNS.length ? "No runs match." : "No saved runs yet."}</p>`;
    $$(".run").forEach((el) => {
      el.addEventListener("click", () => openRun(el.dataset.id));
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openRun(el.dataset.id); } });
    });
  }
}
$("#runsearch").addEventListener("input", drawRuns);
$$("#runfilters .chip").forEach((x) => x.addEventListener("click", () => {
  RFILTER = x.dataset.f; $$("#runfilters .chip").forEach((y) => y.classList.toggle("active", y === x)); drawRuns();
}));
function showHome() { $("#lipcard video")?.pause(); $("#home").hidden = false; $("#results").hidden = true; $("#review").hidden = true; }
$("#refreshruns").addEventListener("click", loadRuns);
$("#newrun").addEventListener("click", () => { RUN = null; showHome(); $("#status").textContent = ""; $("#log").hidden = true; $("#progress").hidden = true; $$(".run").forEach((r) => r.classList.remove("active")); window.scrollTo({ top: 0, behavior: "smooth" }); });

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
  $("#results").hidden = false; $("#home").hidden = true; $("#review").hidden = true;
  $$(".run").forEach((r) => r.classList.toggle("active", r.dataset.id === RUN));
  const inp = rep.input || {}, src = rep.source || {};
  $("#runtitle").textContent = inp.file || RUN;
  const imagesOnly = !inp.playback;   // images, an Instagram photo post, or a video without usable audio
  const kind = { youtube: "YouTube audio", instagram: "Instagram", images: "Images-only run" }[src.type] || "Uploaded file";
  $("#runmeta").textContent = imagesOnly && rep.detectors?.lipreading ? `${kind} · ${fmtT(inp.duration_s)} · silent video · run ${RUN}`
    : imagesOnly ? `${kind} · ${((rep.visuals || {}).images || []).length} image(s) · no audio analysed · run ${RUN}`
    : `${kind} · ${fmtT(inp.duration_s)} analysed · ${inp.sample_rate} Hz · run ${RUN}`;
  $("#transport").hidden = imagesOnly; $("#playhint").hidden = imagesOnly;
  if (imagesOnly) { player.removeAttribute("src"); player.load(); } else { player.src = runUrl("/audio"); player.load(); }
  $("#htmlreport").href = runUrl("/report.html");
  $("#htmldl").href = runUrl("/report.html?download=1");
  $("#pdfreport").href = runUrl("/report.pdf");
  $("#pdfreport").hidden = CAPS && CAPS.pdf === false;
  $("#jsonreport").href = fileUrl("report.json"); $("#jsonreport").setAttribute("download", `${RUN}-report.json`);
  renderSummary(rep); renderSource(src); renderSpecTabs(rep);
  const d = rep.detectors || {};
  renderLips(rep);
  renderENF(d.enf); renderVisuals(rep); setRTab(imagesOnly ? "visuals" : RTAB);
  renderAircraft(d.aircraft, d.adsb); renderTones(d.tones); renderBio(d.bioacoustics); renderSpeech(d.speech);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function renderSummary(rep) {
  const s = rep.summary || {};
  $("#evidencecard").hidden = !(s.evidence || []).length;
  $("#evidence").innerHTML = (s.evidence || []).length ? `<ul class="evlist">${s.evidence.map((e) =>
    `<li><span class="badge">${esc(e.detector)}</span> ${esc(e.finding)} <span class="muted">${esc(e.detail || "")}</span></li>`).join("")}</ul>
    ${(s.hypotheses || []).length > 1 ? `<details><summary class="small muted">All hypotheses with candidate countries</summary>${s.hypotheses.map((h, i) => `<div class="hyp"><b>${i + 1}. ${esc(h.region)}</b>
    <span class="muted">(${esc(h.basis)})</span> ${confBar(h.confidence)}<div>${esc((h.candidates || []).slice(0, 14).join(", "))}</div></div>`).join("")}</details>` : ""}` : "";
  renderAI(rep.claude);
  renderTimeline(rep);
  renderDash(rep);
}

function renderSource(src) {
  const card = $("#srccard");
  if (!src || !["youtube", "instagram"].includes(src.type)) { card.hidden = true; return; }
  card.hidden = false;
  const ig = src.type === "instagram";
  $("#srccard h2").textContent = ig ? "Instagram post metadata" : "YouTube video metadata";
  $("#srccard .warnnote").innerHTML = `Supplied by ${ig ? "the Instagram poster" : "YouTube"}. This is <b>not</b> derived from the analysis — it can be wrong or misleading about where the media was recorded.`;
  const media = ig && src.media ? [src.media.videos ? `${src.media.videos} video(s)` : "", src.media.images ? `${src.media.images} image(s)` : ""].filter(Boolean).join(", ") : null;
  const rows = [[ig ? "Caption" : "Title", ig ? src.caption : src.title], [ig ? "Account" : "Channel", ig && src.uploader ? "@" + src.uploader + (src.uploader_name ? ` (${src.uploader_name})` : "") : src.uploader],
    ["Uploaded", src.upload_date], ["Video length", src.duration ? fmtT(src.duration) : null], ["Post contains", media],
    ["Link", src.webpage_url ? `<a href="${esc(src.webpage_url)}" target="_blank" rel="noopener noreferrer">${esc(src.webpage_url)}</a>` : null],
    ["Clip analysed", src.clip ? `from ${fmtT(src.clip.start_s)}${src.clip.duration_s ? ", " + src.clip.duration_s + " s" : ""}` : null]]
    .filter(([, v]) => v !== null && v !== undefined && v !== "");
  $("#srccard .body").innerHTML = `<dl class="meta">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${k === "Link" ? v : esc(v)}</dd>`).join("")}</dl>`;
}

function renderAI(c) {
  $("#claudebtn").textContent = c && c.status === "ok" ? "Re-run AI" : "Run AI";
  if (!c) { $("#claudeout").innerHTML = '<p class="muted">Not run yet. Click “Run AI” to get ranked hypotheses from the findings.</p>'; return; }
  if (c.status === "skipped") { $("#claudeout").innerHTML = `<p class="muted">Skipped: ${esc(c.reason)}</p>`; return; }
  if (c.status === "error" || (c.status !== "ok" && !c.hypotheses)) { $("#claudeout").innerHTML = `<p class="err">AI error: ${esc(c.error || c.reason || c.status)}</p>`; return; }
  if (!c.hypotheses) { $("#claudeout").innerHTML = `<p class="muted">AI answered with unstructured text (${esc(c.backend)}):</p><pre>${esc(c.raw || "")}</pre>`; return; }
  const list = (a) => (a || []).length ? `<ul class="small">${a.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "";
  $("#claudeout").innerHTML = (c.stale ? '<p class="small err">Evidence changed after this analysis. Run AI again to update.</p>' : "") + `<div class="small muted">via ${esc(c.backend || "")}${c.model ? " · " + esc(c.model) : ""}</div>` +
    c.hypotheses.map((h) => `<div class="hyp"><b>${esc(h.rank)}. ${esc(h.location)}</b> <span class="muted">${esc(h.granularity || "")}</span> ${confBar(h.confidence)}
      <div>${esc(h.reasoning)}</div>${list(h.supporting_evidence)}${(h.conflicting_evidence || []).length ? "<div class='small muted'>Conflicting:</div>" + list(h.conflicting_evidence) : ""}</div>`).join("") +
    `<p>${esc(c.overall_assessment || "")}</p>` +
    ((c.recommended_next_steps || []).length ? `<div class="small muted">Recommended next steps</div>${list(c.recommended_next_steps)}` : "");
}
$("#claudebtn").addEventListener("click", async () => {
  if (!RUN) return;
  const btn = $("#claudebtn"); btn.disabled = true;
  $("#claudeout").innerHTML = '<p class="muted">Asking AI (can take up to ~90 s)… structured findings only, no audio.</p>';
  try { const c = await api(runUrl("/claude"), { method: "POST" }); REPORT.claude = c; renderAI(c); }
  catch (e) { $("#claudeout").innerHTML = `<p class="err">AI error: ${esc(e.message)}</p>`; }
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
    <p>${esc(e.interpretation)}</p>${(e.warnings || []).map((w) => `<p class="small muted">⚠ ${esc(w)}</p>`).join("")}${regions.length ? `<p class="small muted">Grid regions: ${esc(regions.slice(0, 12).join(", "))}</p>` : ""}
    ${tr.times ? '<canvas id="enfcanvas" width="1000" height="200"></canvas>' : ""}
    <details><summary>Harmonic table</summary><table><tr><th>Family</th><th>k</th><th>Hz</th><th>Peak</th><th>SNR dB</th></tr>${hrow("50")}${hrow("60")}</table></details>
    <h2 style="margin-top:.8rem">When and where: grid-log match</h2>
    <div id="gridout">${gridHtml(e.grid_match)}</div>
    ${tr.times && [50, 60].includes(e.nominal_frequency) ? `<div class="inline"><span class="muted small">Search UTC dates</span>
      <input type="date" id="gmfrom" value="${esc(((e.grid_match || {}).window_start || "").slice(0, 10))}">
      <input type="date" id="gmto" value="${esc(((e.grid_match || {}).window_end || "").slice(0, 10))}">
      <label class="small"><input type="checkbox" class="gmgrid" value="gb" checked> GB</label>
      <label class="small"><input type="checkbox" class="gmgrid" value="nordic" checked> Nordic</label>
      <button id="gmbtn" class="btn">Search grid logs</button></div>
      <p class="small muted">Downloads public frequency logs (GB from NESO, about a month behind; Nordic from Fingrid, 2–3 months behind; ~70 MB a month, cached). Only the month is requested; nothing about the recording leaves this computer.</p>` : ""}
    <div id="enfrefout">${e.reference_correlation ? refHtml(e.reference_correlation) : ""}</div>
    <div class="inline"><span class="muted small">Reference ENF CSV (timestamp,frequency):</span><input type="file" id="enfref2" accept=".csv"></div>`;
  if (tr.times) drawLine($("#enfcanvas"), tr.times, tr.freqs);
  drawGridOverlay(e.grid_match);
  const gm = $("#gmbtn");
  if (gm) gm.addEventListener("click", async () => {
    const fd = new FormData(); fd.append("start", $("#gmfrom").value); fd.append("end", $("#gmto").value);
    fd.append("grids", $$(".gmgrid:checked").map((x) => x.value).join(","));
    gm.disabled = true; const old = gm.textContent; gm.textContent = "Searching… (first run downloads the logs)";
    try {
      const r = await api(runUrl("/enf-match"), { method: "POST", body: fd });
      e.grid_match = r.grid_match; $("#gridout").innerHTML = gridHtml(r.grid_match); drawGridOverlay(r.grid_match);
      if (r.summary) { REPORT.summary = r.summary; renderSummary(REPORT); }
      if (r.spectrograms) REPORT.spectrograms = r.spectrograms;
    } catch (err) { $("#gridout").innerHTML = `<p class="err small">${esc(err.message)}</p>`; }
    finally { gm.disabled = false; gm.textContent = old; }
  });
  $("#enfref2").addEventListener("change", async (ev) => {
    if (!ev.target.files[0]) return;
    const fd = new FormData(); fd.append("file", ev.target.files[0]);
    try { const r = await api(runUrl("/enf-reference"), { method: "POST", body: fd }); $("#enfrefout").innerHTML = refHtml(r); }
    catch (err) { $("#enfrefout").innerHTML = `<p class="err small">${esc(err.message)}</p>`; }
  });
}
const refHtml = (r) => r.status !== "ok" ? `<p class="muted small">${esc(r.message || r.error || r.status)}</p>` :
  `<table><tr><th>#</th><th>Reference start</th><th>Pearson r</th></tr>${(r.top_matches || []).map((m, i) => `<tr><td>${i + 1}</td><td>${esc(m.reference_start_utc || m.reference_start)}</td><td>${m.pearson_r}</td></tr>`).join("")}</table>` +
  (r.margin_r != null ? `<p class="small muted">Margin over runner-up: ${r.margin_r}</p>` : "") +
  (r.warnings || []).map((w) => `<p class="small muted">⚠ ${esc(w)}</p>`).join("");

const VERDICT = { match: ["good", "Match"], possible: ["good", "Possible"], ambiguous: ["warn", "Ambiguous"],
  too_short: ["warn", "Too short"], too_noisy: ["warn", "Too noisy"], no_match: ["muted", "No match"], no_data: ["muted", "No data"] };
function gridHtml(gm) {
  if (!gm) return '<p class="muted small">Not searched yet.</p>';
  if (!gm.grids) return `<p class="muted small">${esc(gm.message || gm.headline || gm.status)}</p>`;
  const rows = gm.grids.map((g) => {
    const b = g.best || {}, [cls, lab] = VERDICT[g.verdict] || ["muted", g.verdict];
    return `<tr><td><b>${esc(g.grid_name)}</b><div class="small muted">${esc(g.covers)}</div></td><td><span class="vchip ${cls}">${lab}</span></td>
      <td>${b.start_utc ? `${esc(b.start_utc.slice(0, 19).replace("T", " "))} UTC<div class="small muted">${esc((b.start_local || "").slice(11, 16))} local</div>` : "–"}</td>
      <td>${b.rmse_mhz != null ? `${b.rmse_mhz} mHz` : "–"}</td><td>${g.uniqueness != null ? `×${g.uniqueness}` : "–"}</td></tr>
      <tr><td colspan="5" class="small muted">${esc(g.explanation || g.message || "")}${(g.notes || []).length && g.verdict !== "no_data" ? ` <i>(${esc(g.notes.join("; "))})</i>` : ""}</td></tr>`;
  }).join("");
  const vg = gm.grids.find((g) => g.variability && g.variability.percentile != null), v = vg && vg.variability;
  return `<p><b>${esc(gm.headline)}</b></p>
    <p class="small muted">Searched ${esc((gm.window_start || "").slice(0, 16).replace("T", " "))} → ${esc((gm.window_end || "").slice(0, 16).replace("T", " "))} UTC (${esc(gm.window_reason || "")}) · ${gm.seconds_of_hum} s of hum</p>
    <table><tr><th>Grid</th><th>Verdict</th><th>Best-fitting start</th><th>Off by</th><th>Next-best fits</th></tr>${rows}</table>
    ${v ? `<p class="small muted">Swing check: the hum moves ${num(v.clip_swing_noise_adjusted_hz * 1000, 0)} mHz over the clip; the ${esc(vg.grid_name)} grid's median swing over that length is ${num(v.grid_median_swing_hz * 1000, 0)} mHz (the clip is at its ${num(v.percentile, 0)}th percentile). A weak hint only.</p>` : ""}
    ${gm.grids.some((g) => g.overlay && ["match", "possible"].includes(g.verdict)) ? '<canvas id="gridcanvas" width="1000" height="200"></canvas><p class="small muted"><span style="color:var(--enf)">━</span> this recording &nbsp; <span style="color:var(--muted)">━</span> grid log at the best-fitting time</p>' : ""}
    ${(gm.not_covered || []).length ? `<p class="small muted">Not covered (no free second-by-second log): ${esc(gm.not_covered.join(", "))}. Upload a reference CSV below for those.</p>` : ""}`;
}
function drawGridOverlay(gm) {
  const cv = $("#gridcanvas"); if (!cv || !gm || !gm.grids) return;
  const g = gm.grids.find((x) => x.overlay && ["match", "possible"].includes(x.verdict)); if (!g) return;
  const o = g.overlay, all = o.clip.concat(o.reference), rg = [Math.min(...all), Math.max(...all)];
  drawLine(cv, o.t, o.reference, { color: cssVar("--muted"), width: 4, range: rg });
  drawLine(cv, o.t, o.clip, { color: cssVar("--enf"), width: 1.6, range: rg, keep: true });
}

function drawLine(cv, xs, ys, o = {}) {
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, p = 40;
  if (!o.keep) ctx.clearRect(0, 0, W, H);
  const x0 = xs[0], x1 = xs[xs.length - 1]; let [y0, y1] = o.range || [Math.min(...ys), Math.max(...ys)];
  if (y1 - y0 < 1e-3) { y0 -= 0.01; y1 += 0.01; }
  const X = (x) => p + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * p), Y = (y) => H - p / 1.5 - ((y - y0) / (y1 - y0)) * (H - 1.5 * p);
  ctx.strokeStyle = cssVar("--line"); ctx.fillStyle = cssVar("--muted"); ctx.font = "11px sans-serif"; ctx.lineWidth = 1;
  if (!o.keep) for (let i = 0; i <= 4; i++) { const yy = y0 + (i / 4) * (y1 - y0); ctx.beginPath(); ctx.moveTo(p, Y(yy)); ctx.lineTo(W - p, Y(yy)); ctx.stroke(); ctx.fillText(yy.toFixed(3), 0, Y(yy) + 3); }
  ctx.strokeStyle = o.color || cssVar("--acc2"); ctx.lineWidth = o.width || 1.6; ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i])))); ctx.stroke();
  if (!o.keep) { ctx.fillText(`${x0.toFixed(0)} s`, p, H - 4); ctx.fillText(`${x1.toFixed(0)} s`, W - p - 30, H - 4); }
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

// BirdNET labels non-animal sounds with the label in both name fields ("Gun_Gun"); mirrors bioacoustics.is_sound_event.
const SOUND_EVENTS = new Set(["Dog", "Engine", "Environmental", "Fireworks", "Gun", "Human non-vocal", "Human vocal", "Human whistle", "Noise", "Power tools", "Siren"]);
const isSoundEvent = (d) => d.kind ? d.kind === "sound_event" : (SOUND_EVENTS.has(d.scientific_name) || (!!d.scientific_name && d.scientific_name === d.common_name));
let BIO_DISMISSED = new Set(), BIO_SAVED = "";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function renderBio(bio) {
  const b = $("#biocard .body");
  if (!bio) { b.innerHTML = noRun; return; }
  if (bio.status !== "ok") return failed(b, bio);
  const bn = bio.birdnet || {}, fb = bio.fallback || {}, rev = bio.review || null;
  const dets = bn.detections || [];
  BIO_DISMISSED = new Set((rev && rev.dismissed) || []);
  BIO_SAVED = [...BIO_DISMISSED].sort((x, y) => x - y).join(",");
  const month = (rev && rev.month) || (REPORT.options || {}).month || "";
  const segs = (fb.segments || []).slice(0, 40).map((s) => `<tr><td>${tsLink(s.start, fmtT(s.start))}</td><td>${num(s.end - s.start, 2)} s</td><td>${s.peak_hz ?? "–"} Hz</td></tr>`).join("");
  const combo = ((rev ? rev.gbif : bio.gbif) || {}).combined_countries || [];
  b.innerHTML = `<p id="biointerp">${esc((rev && rev.interpretation) || bio.interpretation)}</p>
    <p>BirdNET: ${statusBadge(bn.status || "n/a")} ${bn.install_hint ? `<span class="small muted">${esc(bn.install_hint)}</span>` : ""} ${bn.error ? `<pre>${esc(bn.error)}</pre>` : ""}</p>
    ${dets.length ? `<p class="small muted">Click ✕ to dismiss a wrong identification (✕ on a species dismisses all of its hits), then apply to re-check the ranges. Sound events like gun or engine are never counted as species.</p>
    <div id="biospecies"></div>
    <details open><summary>Detections (click ▶ to listen)</summary><div class="scrollbox"><table id="biodets"><tr><th>Time</th><th>Species</th><th>Conf</th><th></th></tr>${dets.map((d, i) =>
      `<tr data-i="${i}"><td>${tsLink(d.start, fmtT(d.start))}</td><td>${esc(d.common_name)}${isSoundEvent(d) ? ' <span class="badge">sound</span>' : ""}</td><td>${d.confidence}</td><td class="x"><button class="xbtn" data-i="${i}"></button></td></tr>`).join("")}</table></div></details>
    <div class="inline reviewbar"><span id="biostate" class="small muted"></span>
      <label class="small muted">Month <select id="biomonth"><option value="">any</option>${MONTHS.map((m, i) => `<option value="${i + 1}"${+month === i + 1 ? " selected" : ""}>${m}</option>`).join("")}</select></label>
      <button class="btn" id="bioapply">Apply &amp; re-check ranges</button>
      <button class="btn" id="biojudge">Ask AI where these birds place it</button></div>
    <div id="bioreview"></div><div id="biojudgement"></div>` : ""}
    ${fb.available ? `<div class="kpi"><div><small>Bird-band activity</small><b>${num((fb.activity_ratio || 0) * 100, 1)}%</b></div><div><small>Chirp events</small><b>${fb.events}</b></div><div><small>Median peak</small><b>${fb.peak_hz_median ?? "–"} Hz</b></div><div><small>Likely birdsong</small><b>${fb.likely_birdsong ? "yes" : "no"}</b></div></div>` : ""}
    ${segs ? `<details><summary>Bird-band chirp events</summary><table><tr><th>Time</th><th>Length</th><th>Peak</th></tr>${segs}</table></details>` : ""}
    ${!rev && combo.length ? `<h2>GBIF range overlap (countries)</h2><table><tr><th>Country</th><th>Species</th><th>Coverage</th></tr>${combo.slice(0, 12).map((c) => `<tr><td>${esc(c.country)}</td><td>${c.species_present}</td><td>${c.coverage}</td></tr>`).join("")}</table>` : ""}
    <h2>Manual GBIF lookup</h2><p class="small muted">Common or scientific names, separated by commas.</p>
    <div class="inline"><input id="gbifsp" style="width:320px" placeholder="fox sparrow, Asio otus, pacific wren"><button class="btn" id="gbifbtn">GBIF lookup</button></div><div id="gbifout"></div>`;
  if (dets.length) {
    $("#biodets").addEventListener("click", (ev) => { const x = ev.target.closest(".xbtn"); if (x) toggleDismiss([+x.dataset.i]); });
    $("#bioapply").addEventListener("click", applyBioReview);
    $("#biojudge").addEventListener("click", askBioJudgement);
    $("#biomonth").addEventListener("change", updateBioState);
    refreshBioReview();
    renderBioReview(rev);
    renderBioJudgement(bio.judgement);
  }
  $("#gbifbtn").addEventListener("click", async () => {
    $("#gbifout").innerHTML = '<p class="muted">Querying GBIF…</p>';
    try {
      const r = await api("/api/gbif", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ species: $("#gbifsp").value.split(/[,;\n]/).map((s) => s.trim()).filter(Boolean) }) });
      $("#gbifout").innerHTML = r.ranges.map((g) => { const m = g.match || {}; return `<p><b>${esc(g.species)}</b> ${statusBadge(g.status)} <i>${esc(m.canonicalName || "")}</i>${m.matchType === "VERNACULAR" ? ' <span class="small muted">(matched by common name)</span>' : ""}<br><span class="small">${(g.countries || []).slice(0, 10).map((c) => `${esc(c.country)} ${num(c.share * 100, 1)}%`).join(" · ")}</span></p>`; }).join("") +
        ((r.combined_countries || []).length > 0 && r.ranges.length > 1 ? `<p><b>Combined:</b> ${r.combined_countries.slice(0, 10).map((c) => esc(c.country)).join(", ")}</p>` : "");
    } catch (e) { $("#gbifout").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  });
}

function toggleDismiss(idx) {
  const all = idx.every((i) => BIO_DISMISSED.has(i));
  idx.forEach((i) => all ? BIO_DISMISSED.delete(i) : BIO_DISMISSED.add(i));
  refreshBioReview();
}

function refreshBioReview() {
  const dets = ((REPORT.detectors.bioacoustics || {}).birdnet || {}).detections || [];
  $$("#biodets tr[data-i]").forEach((tr) => {
    const off = BIO_DISMISSED.has(+tr.dataset.i);
    tr.classList.toggle("dismissed", off);
    const btn = $(".xbtn", tr); btn.textContent = off ? "↺" : "✕"; btn.title = off ? "Restore this detection" : "Dismiss as a wrong identification";
  });
  const sp = {};
  dets.forEach((d, i) => { if (isSoundEvent(d)) return; const s = sp[d.scientific_name] ||= { d, idx: [], kept: 0, max: 0 }; s.idx.push(i); if (!BIO_DISMISSED.has(i)) { s.kept++; s.max = Math.max(s.max, d.confidence); } });
  const rows = Object.values(sp).sort((x, y) => (y.kept > 0) - (x.kept > 0) || y.max - x.max || y.d.confidence - x.d.confidence);
  $("#biospecies").innerHTML = rows.length ? `<table><tr><th>Species</th><th>Scientific</th><th>Hits kept</th><th>Best conf</th><th></th></tr>${rows.map((s) =>
    `<tr class="${s.kept ? "" : "dismissed"}"><td>${esc(s.d.common_name)}</td><td><i>${esc(s.d.scientific_name)}</i></td><td>${s.kept} / ${s.idx.length}</td><td>${s.kept ? num(s.max, 3) : "–"}</td>
      <td class="x"><button class="xbtn" data-idx="${s.idx.join(",")}" title="${s.kept ? "Dismiss every hit of this species" : "Restore this species"}">${s.kept ? "✕" : "↺"}</button></td></tr>`).join("")}</table>` : "";
  $$("#biospecies .xbtn").forEach((x) => x.addEventListener("click", () => toggleDismiss(x.dataset.idx.split(",").map(Number))));
  updateBioState();
}

function updateBioState() {
  const rev = (REPORT.detectors.bioacoustics || {}).review;
  const now = [...BIO_DISMISSED].sort((x, y) => x - y).join(",");
  const dirty = !rev || now !== BIO_SAVED || $("#biomonth").value !== String(rev.month || "");
  $("#biostate").textContent = `${BIO_DISMISSED.size} dismissed${dirty ? " · not applied yet" : " · applied"}`;
  $("#bioapply").classList.toggle("primary", dirty);
}

async function applyBioReview() {
  const btn = $("#bioapply"); btn.disabled = true;
  $("#bioreview").innerHTML = '<p class="muted">Re-checking GBIF ranges for the kept species (the first lookup of a species can take a few seconds)…</p>';
  try {
    const month = $("#biomonth").value;
    const r = await api(runUrl("/bio-review"), { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ dismissed: [...BIO_DISMISSED], month: month ? +month : null }) });
    if (REPORT.claude) REPORT.claude.stale = true;
    const bio = REPORT.detectors.bioacoustics; bio.review = r.review; bio.judgement = r.judgement; REPORT.summary = r.summary;
    BIO_SAVED = [...BIO_DISMISSED].sort((x, y) => x - y).join(",");
    $("#biointerp").textContent = r.review.interpretation;
    renderSummary(REPORT); renderBioReview(r.review); renderBioJudgement(r.judgement); updateBioState();
  } catch (e) { $("#bioreview").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  finally { btn.disabled = false; }
}

function renderBioReview(rev) {
  if (!rev) { $("#bioreview").innerHTML = ""; return; }
  const regs = ((rev.regions || {}).combined_regions) || [];
  const n = (rev.kept_species || []).length;
  const removed = (rev.removed_species || []).map((x) => x.common_name);
  const countries = ((rev.gbif || {}).combined_countries || []).slice(0, 10).map((c) => `${esc(c.country)} (${c.species_present}/${n})`).join(", ");
  $("#bioreview").innerHTML = `<h2>Where the kept species co-occur <span class="small muted">GBIF, ${rev.month ? MONTHS[rev.month - 1] + " records" : "all months"}</span></h2>
    <p class="small">Kept: ${esc((rev.kept_species || []).map((x) => x.common_name).join(", ") || "none")}${removed.length ? `<br><span class="muted">Dismissed: ${esc(removed.join(", "))}</span>` : ""}</p>
    ${regs.length ? `<table><tr><th>State / province</th><th>Country</th><th>Species in range</th><th>Typicality</th></tr>${regs.map((r) =>
      `<tr><td>${esc(r.name)}</td><td>${esc(r.country)}</td><td>${r.species_present} / ${n}</td><td><span class="conf" style="width:${Math.round(Math.min(1, r.typicality * 1.5) * 70)}px"></span>${num(r.typicality, 2)}</td></tr>`).join("")}</table>
    <p class="small muted">Typicality: how strongly each region features in each species' GBIF records (1 = that species' best-recorded region). Well-birded places score higher, so treat it as a ranking hint.</p>` : ""}
    ${countries ? `<p class="small"><b>Countries:</b> ${countries}</p>` : ""}
    ${(rev.regions || {}).error || (rev.gbif || {}).error ? `<p class="err small">${esc((rev.regions || {}).error || rev.gbif.error)}</p>` : ""}`;
}

async function askBioJudgement() {
  const btn = $("#biojudge"); btn.disabled = true;
  $("#biojudgement").innerHTML = '<p class="muted">Asking AI (can take up to ~90 s)… sends the species list and range tables only, no audio.</p>';
  try {
    const r = await api(runUrl("/bio-judgement"), { method: "POST" });
    if (r.status === "ok") REPORT.detectors.bioacoustics.judgement = r;
    renderBioJudgement(r);
  } catch (e) { $("#biojudgement").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  finally { btn.disabled = false; }
}

function renderBioJudgement(j) {
  const el = $("#biojudgement");
  if (!j) { el.innerHTML = ""; return; }
  if (j.status === "skipped") { el.innerHTML = `<p class="muted small">Skipped: ${esc(j.reason)}</p>`; return; }
  if (j.status !== "ok") { el.innerHTML = `<p class="err small">AI error: ${esc(j.error || j.status)}</p>`; return; }
  if (!j.most_likely) { el.innerHTML = `<pre>${esc(j.raw || "")}</pre>`; return; }
  const m = j.most_likely, fit = { supports: "ok", neutral: "", conflicts: "bad" };
  el.innerHTML = `<h2>AI's judgement from the birds ${j.stale ? '<span class="badge warn">based on an earlier species list, ask again</span>' : ""}</h2>
    <div class="hyp"><b>${esc(m.location)}</b> <span class="muted">${esc(m.granularity || "")}</span> ${confBar(m.confidence)}<div>${esc(m.reasoning)}</div></div>
    <p class="small"><b>Season:</b> ${esc(j.season || "–")} · <b>Habitat:</b> ${esc(j.habitat || "–")}</p>
    ${(j.alternatives || []).map((a) => `<div class="hyp alt"><b>${esc(a.location)}</b> ${confBar(a.confidence)}<div class="small">${esc(a.reasoning)}</div></div>`).join("")}
    ${(j.species_notes || []).length ? `<details><summary>Per-species notes</summary><table>${j.species_notes.map((n) => `<tr><td>${esc(n.species)}</td><td><span class="badge ${fit[n.fit] || ""}">${esc(n.fit)}</span></td><td>${esc(n.note)}</td></tr>`).join("")}</table></details>` : ""}
    ${(j.caveats || []).length ? `<ul class="small muted">${j.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}
    <div class="small muted">via ${esc(j.backend || "")}${j.model ? " · " + esc(j.model) : ""} · based on ${esc((j.based_on || []).join(", "))}</div>`;
}

function renderTones(x) {
  const b = $("#tonecard .body");
  if (!x) { b.innerHTML = noRun; return; }
  if (x.status !== "ok") return failed(b, x);
  const hz = (a) => (a || []).map((f) => num(f, 1)).join(" + ");
  const phone = (x.phone_tones || []).map((e) => `<tr class="click" data-s="${e.start}" data-e="${e.end}">
    <td>${tsLink(e.start, num(e.start, 1) + " s")}</td><td>${hz(e.freqs_hz)} Hz${e.modulation_hz ? ` <span class="muted">(${e.modulation_hz} Hz AM)</span>` : ""}</td>
    <td>${e.continuous ? "continuous" : esc((e.cycles_s || []).slice(0, 3).map((c) => `${num(c[0], 2)}/${num(c[1], 2)}`).join(", "))}</td>
    <td>${e.best ? `<b>${esc(e.best)}</b><div class="small">${esc(e.regions)}</div>` : '<span class="muted">no tone plan matched</span>'}
      ${(e.matches || []).length > 1 ? `<div class="small muted">also: ${esc(e.matches.slice(1).map((m) => m.name).join(", "))}</div>` : ""}</td>
    <td>${num((e.confidence || 0) * 100, 0)}%</td></tr>`).join("");
  const sir = (x.sirens || []).map((s) => `<tr class="click" data-s="${s.start}" data-e="${s.end}">
    <td>${tsLink(s.start, num(s.start, 1) + " s")}</td><td><b>${esc(s.type)}</b></td>
    <td>${s.type === "hi-lo" ? `${hz(s.tones_hz)} Hz, ${num(s.dwell_s, 2)} s each, ratio ${num(s.interval_ratio, 3)}` : `${num(s.f_low_hz, 0)}–${num(s.f_high_hz, 0)} Hz, period ${num(s.period_s, 2)} s`}</td>
    <td>${s.interval_hint ? `<b>${esc(s.interval_hint)}</b><div class="small">${esc(s.regions)}</div>` : `<span class="small">${esc(s.regions)}</span>`}</td>
    <td>${num((s.confidence || 0) * 100, 0)}%</td></tr>`).join("");
  b.innerHTML = `<p>${esc(x.interpretation)}</p>
    ${phone ? `<h2 style="margin-top:.6rem">Phone tones</h2><table><tr><th>Start</th><th>Frequencies</th><th>On/off (s)</th><th>Tone plan</th><th>Conf</th></tr>${phone}</table>` : ""}
    ${sir ? `<h2 style="margin-top:.6rem">Sirens</h2><table><tr><th>Start</th><th>Style</th><th>Pattern</th><th>Suggests</th><th>Conf</th></tr>${sir}</table>` : ""}
    ${phone || sir ? `<p class="small muted">${esc(x.caveat || "")}</p>` : ""}`;
  $$("tr.click", b).forEach((tr) => tr.addEventListener("click", (ev) => { if (ev.target.closest("a.ts")) return; zoomToTime(+tr.dataset.s, +tr.dataset.e); }));
}

// ---------------------------------------------------------------- visuals (screengrabs / video frames)
let RTAB = "audio", VIS_SEL = new Set();
function setRTab(t) {
  RTAB = t;
  $$("#rtabs .tab").forEach((x) => x.classList.toggle("active", x.dataset.r === t));
  $("#rtab-audio").hidden = t !== "audio"; $("#rtab-visuals").hidden = t !== "visuals";
  if (t === "audio") requestAnimationFrame(() => drawLock());
}
$$("#rtabs .tab").forEach((t) => t.addEventListener("click", () => setRTab(t.dataset.r)));
const visImg = (f) => runUrl("/visuals/img/" + encodeURIComponent(f));
const pct = (c) => `${num((+c || 0) * 100, 0)}%`;

function visApply(r) {
  if (REPORT.claude && r.summary) REPORT.claude.stale = true;
  REPORT.visuals = r.visuals; if (r.summary) { REPORT.summary = r.summary; renderSummary(REPORT); }
  renderVisuals(REPORT);
}

function renderVisuals(rep) {
  const b = $("#viscard .body");
  const v = rep.visuals || {}, imgs = v.images || [], src = rep.source || {};
  $("#viscount").textContent = imgs.length ? imgs.length : "";
  VIS_SEL = new Set([...VIS_SEL].filter((id) => imgs.some((x) => x.id === id)));
  const audio = !!(rep.input || {}).playback;
  const canVideo = src.type === "youtube" || (src.type === "instagram" && !!(src.media || {}).videos)
    || /\.(mp4|mov|webm|mkv|m4v|avi|3gp)$/i.test(src.filename || "");
  const gallery = imgs.map((x) => {
    const gps = (x.exif || {}).gps;
    return `<figure class="vthumb ${VIS_SEL.has(x.id) ? "sel" : ""}" data-id="${esc(x.id)}">
      <a href="${visImg(x.file)}" target="_blank" rel="noopener"><img src="${visImg(x.file)}" alt="${esc(x.original_name)}" loading="lazy"></a>
      <figcaption><label><input type="checkbox" class="vsel" ${VIS_SEL.has(x.id) ? "checked" : ""}> ${esc(x.id)}</label>
        ${x.t !== null && x.t !== undefined && audio ? tsLink(x.t, fmtT(x.t)) : `<span class="muted small" title="${esc(x.original_name)}">${esc((x.original_name || "").slice(0, 22))}</span>`}
        ${gps ? `<span class="badge ok" title="EXIF GPS">📍 ${num(gps.lat, 4)}, ${num(gps.lon, 4)}</span>` : ""}
        ${(x.exif || {}).datetime ? `<span class="badge" title="EXIF capture time">${esc(x.exif.datetime)}</span>` : ""}
        <button class="xbtn vdel" title="Remove image">✕</button></figcaption></figure>`;
  }).join("");
  const a = v.analysis, o = v.osm, bz = v.business;
  const bq = { area: (bz && bz.area) || (a && a.osm_search && a.osm_search.area) || "", names: (bz && bz.names) || (a && a.osm_search && a.osm_search.names) || [] };
  b.innerHTML = `
    <div class="vstep"><h3>1 · Images</h3>
      <div class="inline"><label class="btn">⬆ Add screengrabs<input type="file" id="visup" multiple hidden accept="image/*"></label>
      ${canVideo ? `<span class="muted small">or grab frames from the ${src.type === "youtube" ? "YouTube video (downloads the ≤720p video stream on first use)" : src.type === "instagram" ? "Instagram video" : "uploaded video"}:</span>` : ""}</div>
      ${canVideo ? `<div class="inline vframes">
        <input id="vtimes" placeholder="times in s, e.g. 12, 45.5" size="22"><button id="vnow" class="btn tiny" title="Use the player's current time">＋ player time</button>
        <input id="vevery" placeholder="every N s" size="9"><input id="vscene" placeholder="scene 0.3" size="9" title="Scene-change threshold 0.05–0.9 (lower = more frames)">
        <input id="vmax" value="12" size="4" title="Max frames"><button id="vgrab" class="btn">Grab frames</button></div>` : ""}
      <div id="vmsg" class="small muted"></div>
      ${imgs.length ? `<div class="vgallery">${gallery}</div><p class="small muted">Tick images to analyse a subset (default: best 6, explicit selections sent in batches of 6). Click a thumbnail to open it full size.</p>` : '<p class="muted">No images yet.</p>'}
    </div>
    <div class="vstep"><h3>2 · Clues &amp; region (AI vision + OCR)</h3>
      <textarea id="vnote" rows="2" placeholder="Optional analyst note, e.g. 'filmed in summer, probably US'">${esc((a && a.note) || "")}</textarea>
      <div class="inline"><button id="vanalyze" class="btn primary" ${imgs.length ? "" : "disabled"}>Analyse ${VIS_SEL.size ? VIS_SEL.size + " selected" : "images"} with AI</button>
      <span class="small muted">Sends the selected images, their OCR text and EXIF to AI.</span></div>
      <div id="vanalysis">${a ? visAnalysisHtml(a) : ""}</div>
    </div>
    <div class="vstep"><h3>3 · Pin it down: where are these businesses together?</h3>
      <div class="inline"><input id="varea" size="28" placeholder="Assumed city, e.g. Santa Monica, California" value="${esc(bq.area)}">
        <input id="vnames" size="44" placeholder="Names seen on signs, comma-separated" value="${esc(bq.names.join(", "))}">
        <button id="vbiz" class="btn">${bz ? "Ask AI again" : "Ask AI"}</button></div>
      <div class="small muted">Runs by itself after the analysis above. Asks AI “where in this city are these businesses, seen together?”: only the city, the names and the text read from signs are sent, never the images.</div>
      <div id="vbizout">${bz ? visBizHtml(bz) : o ? visOsmHtml(o) : ""}</div>
    </div>`;
  wireVisuals(b, rep);
}

function visAnalysisHtml(a) {
  if (a.status !== "ok") return `<p class="err small">${esc(a.error || a.reason || a.raw || a.status)}</p>`;
  const rows = (arr) => (arr || []).map((x) => `<tr><td><b>${esc(x.name)}</b></td><td>${pct(x.confidence)}</td><td class="small">${esc(x.why)}</td></tr>`).join("");
  const ob = a.observations || {};
  const li = (arr, f) => (arr || []).length ? `<ul class="small">${arr.map(f).join("")}</ul>` : "";
  const pg = a.place_guess || {};
  return `<p class="small muted">${esc(a.backend || "AI")} · ${esc(a.model || "default model")}</p>${pg.description ? `<p class="headline small-h">${esc(pg.description)} <span class="muted">(${pct(pg.confidence)})</span></p><p class="small">${esc(pg.why || "")}</p>` : ""}
    <table><tr><th>Country</th><th>Conf</th><th>Why</th></tr>${rows(a.country)}</table>
    ${(a.region || []).length ? `<table><tr><th>Region</th><th>Conf</th><th>Why</th></tr>${rows(a.region)}</table>` : ""}
    <details><summary>Observations</summary>
      ${li(ob.text, (t) => `<li>“${esc(t)}”</li>`)}
      ${li(ob.businesses, (x) => `<li><b>${esc(x.name)}</b>${x.chain ? " (chain)" : ""} <span class="muted">${esc(x.where_it_operates || "")}</span></li>`)}
      ${li(ob.signs_and_markings, (x) => `<li>${esc(x.what)} → <span class="muted">${esc(x.implies)}</span></li>`)}
      ${li(ob.vehicles_and_plates, (x) => `<li>${esc(x)}</li>`)}
      <p class="small">${["architecture", "infrastructure", "vegetation_and_climate", "driving_side", "season_and_time", "language_and_script"]
        .filter((k) => ob[k]).map((k) => `<b>${esc(k.replace(/_/g, " "))}:</b> ${esc(ob[k])}`).join("<br>")}</p>
    </details>
    ${(a.verification_steps || []).length ? `<details open><summary>Verification steps</summary>${li(a.verification_steps, (x) => `<li>${esc(x)}</li>`)}</details>` : ""}
    ${(a.caveats || []).length ? `<p class="small muted">Caveats: ${esc(a.caveats.join(" · "))}</p>` : ""}
    <p class="small muted">${esc(a.backend || "")} · images ${esc((a.images || []).join(", "))} · ${esc(a.generated_at || "")}</p>`;
}

function visBizHtml(z) {
  if (z.status !== "ok") return `<p class="err small">${esc(z.error || z.reason || z.raw || z.status)}</p>`;
  const rows = (z.candidates || []).map((c, i) => `<tr><td>${i + 1}</td><td><b>${esc(c.description)}</b><div class="small">${pct(c.confidence)} · ${c.matched} of ${c.of} placed</div>
      <div class="small muted">${esc(c.why)}</div></td>
    <td class="small">${c.members.map((m) => `<b>${esc(m.name)}</b>${m.address ? ` <span class="muted">${esc(m.address)}</span>` : ""}${m.distance_m != null ? ` · ${m.distance_m} m` : ""}`).join("<br>")}</td>
    <td class="small mono">${num(c.lat, 5)}, ${num(c.lon, 5)}</td>
    <td class="small"><a href="${esc(c.links.street_view)}" target="_blank" rel="noopener noreferrer">Street View</a> ·
      <a href="${esc(c.links.mapillary)}" target="_blank" rel="noopener noreferrer">Mapillary</a> ·
      <a href="${esc(c.links.osm)}" target="_blank" rel="noopener noreferrer">OSM</a> ·
      <a href="${esc(c.links.google_maps)}" target="_blank" rel="noopener noreferrer">Maps</a></td></tr>`).join("");
  return `<p class="small">Asked where in <b>${esc(z.area)}</b> these are: ${esc((z.names || []).join(", "))}</p>
    ${rows ? `<table><tr><th>#</th><th>Spot</th><th>Businesses</th><th>Lat, lon</th><th>Verify</th></tr>${rows}</table>`
      : '<p class="muted small">AI could not place these businesses together. Try a different city or fewer, more distinctive names.</p>'}
    ${(z.not_found || []).length ? `<p class="small muted">Not placed: ${esc(z.not_found.join(", "))}</p>` : ""}
    ${(z.caveats || []).length ? `<p class="small muted">Caveats: ${esc(z.caveats.join(" · "))}</p>` : ""}
    <p class="small muted">${esc(z.note || "")} ${esc(z.backend || "")} · ${esc(z.generated_at || "")}</p>`;
}

// OpenStreetMap co-location results saved by older versions
function visOsmHtml(o) {
  if (o.status !== "ok") return `<p class="err small">${esc(o.error || o.status)}</p>`;
  const hits = Object.entries(o.hits || {}).map(([k, n]) => `${esc(k)}: <b>${n}</b>`).join(" · ");
  const rows = (o.candidates || []).map((c, i) => `<tr><td>${i + 1}</td><td><b>${c.matched}/${c.of}</b><div class="small muted">within ${c.spread_m} m</div></td>
    <td class="small">${c.members.map((m) => `${esc(m.label || m.name)}${m.street ? ` <span class="muted">(${esc(m.street)})</span>` : ""} · ${m.distance_m} m`).join("<br>")}</td>
    <td class="small mono">${num(c.lat, 5)}, ${num(c.lon, 5)}</td>
    <td class="small"><a href="${esc(c.links.street_view)}" target="_blank" rel="noopener noreferrer">Street View</a> ·
      <a href="${esc(c.links.mapillary)}" target="_blank" rel="noopener noreferrer">Mapillary</a> ·
      <a href="${esc(c.links.osm)}" target="_blank" rel="noopener noreferrer">OSM</a> ·
      <a href="${esc(c.links.google_maps)}" target="_blank" rel="noopener noreferrer">Maps</a></td></tr>`).join("");
  return `<p class="small">Searched <b>${esc((o.area || {}).name || "")}</b> · matches per name: ${hits}${o.stale ? ' · <span class="warn">clues changed since this search</span>' : ""}</p>
    ${rows ? `<table><tr><th>#</th><th>Names together</th><th>OSM features</th><th>Lat, lon</th><th>Verify</th></tr>${rows}</table>`
      : '<p class="muted small">No spot has two or more of these names within the radius. Try a larger area or radius, or different spellings.</p>'}
    <p class="small muted">${esc(o.note || "")}</p>`;
}

function wireVisuals(b, rep) {
  const msg = (t, err) => { const m = $("#vmsg", b); m.className = "small " + (err ? "err" : "muted"); m.textContent = t; };
  $$(".vthumb", b).forEach((f) => {
    $(".vsel", f).addEventListener("change", (e) => { e.target.checked ? VIS_SEL.add(f.dataset.id) : VIS_SEL.delete(f.dataset.id); renderVisuals(REPORT); });
    $(".vdel", f).addEventListener("click", async () => {
      try { visApply(await api(runUrl("/visuals/" + encodeURIComponent(f.dataset.id)), { method: "DELETE" })); } catch (e) { msg(e.message, true); }
    });
  });
  $("#visup", b).addEventListener("change", async (e) => {
    const fs = [...e.target.files]; if (!fs.length) return;
    const fd = new FormData(); fs.forEach((f) => fd.append("files", f));
    msg(`Uploading ${fs.length} image(s)…`);
    try { visApply(await api(runUrl("/visuals/upload"), { method: "POST", body: fd })); } catch (err) { msg(err.message, true); }
  });
  const now = $("#vnow", b);
  if (now) now.addEventListener("click", () => {
    const t = num(player.currentTime || 0, 1), el = $("#vtimes", b);
    el.value = el.value.trim() ? `${el.value.trim()}, ${t}` : t;
  });
  const grab = $("#vgrab", b);
  if (grab) grab.addEventListener("click", async () => {
    const times = $("#vtimes", b).value.split(/[,;\s]+/).map((x) => x.trim()).filter(Boolean).map(Number).filter((x) => !isNaN(x));
    const body = { times, every_s: +$("#vevery", b).value || null, scene: +$("#vscene", b).value || null, max_frames: +$("#vmax", b).value || 12 };
    if (!times.length && !body.every_s && !body.scene) return msg("Enter times, an interval or a scene threshold.", true);
    grab.disabled = true;
    msg((rep.source || {}).type === "youtube" ? "Fetching the video stream and grabbing frames… (first time can take a minute or two)" : "Grabbing frames…");
    try { visApply(await api(runUrl("/visuals/frames"), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) })); }
    catch (err) { grab.disabled = false; msg(err.message, true); }
  });
  $("#vanalyze", b).addEventListener("click", async (e) => {
    e.target.disabled = true;
    $("#vanalysis", b).innerHTML = '<p class="muted">Running OCR and asking AI… (usually 20–60 s)</p>';
    try {
      const r = await api(runUrl("/visuals/analyze"), { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ ids: [...VIS_SEL], note: $("#vnote", b).value }) });
      if (r.result && r.result.status !== "ok") { e.target.disabled = false; $("#vanalysis", b).innerHTML = visAnalysisHtml(r.result); return; }
      visApply(r);
    } catch (err) { e.target.disabled = false; $("#vanalysis", b).innerHTML = `<p class="err small">${esc(err.message)}</p>`; }
  });
  $("#vbiz", b).addEventListener("click", async (e) => {
    const names = $("#vnames", b).value.split(",").map((x) => x.trim()).filter(Boolean);
    e.target.disabled = true;
    $("#vbizout", b).innerHTML = '<p class="muted">Asking AI where these businesses are… (about half a minute)</p>';
    try {
      const r = await api(runUrl("/visuals/businesses"), { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ area: $("#varea", b).value.trim(), names }) });
      visApply(r);
    } catch (err) { e.target.disabled = false; $("#vbizout", b).innerHTML = `<p class="err small">${esc(err.message)}</p>`; }
  });
}

function renderSpeech(s) {
  const b = $("#speechcard .body");
  if (!s) { b.innerHTML = noRun; return; }
  if (s.status !== "ok") return failed(b, s);
  const c = s.clues || {};
  const list = (arr, f) => (arr || []).length ? arr.map(f).join(", ") : "<span class='muted'>none</span>";
  const foreign = !!s.language && !String(s.language).toLowerCase().startsWith("en") && (s.segments || []).length > 0;
  const tr = (s.translation && s.translation.status === "ok") ? s.translation.segments || [] : [];
  const segs = (s.segments || []).map((g, i) => {
    const en = tr[i];
    const line = (g.language ? "<small>" + esc(g.language) + " · " + num(g.language_probability) + "</small> " : "") + (g.speaker ? "<b>" + esc(g.speaker) + "</b> " : "") + (g.words?.length ?
      g.words.map(w => `<a class="ts" data-t="${+w.start}" href="#" title="${fmtT(w.start)} · ${num(w.probability)}" style="color:${w.probability < .55 ? 'var(--warn)' : 'inherit'}">${esc(w.word)}</a>`).join("") : esc(g.text));
    if (!foreign || !en) return `<tr class="click"><td>${tsLink(g.start, fmtT(g.start))}</td><td>${line}</td></tr>`;
    return `<tr class="click"><td>${tsLink(g.start, fmtT(g.start))}</td><td><span class="tr-src" title="${esc(en)}">${line}</span>
      <button class="tr-toggle" title="Show English translation" aria-expanded="false">▸ EN</button><div class="tr-en" hidden>${esc(en)}</div></td></tr>`;
  }).join("");
  const trBar = !foreign ? "" : tr.length
    ? `<p class="small muted">Hover a line for its English translation, or click ▸ EN to expand it. <a href="#" id="tr-all">Expand all</a> · ${esc(s.translation.note || "")}</p>`
    : `<p class="small"><button id="trbtn" class="btn">Translate to English</button> <span id="trmsg" class="muted">Transcript is in <b>${esc(s.language)}</b>. Uses AI; only the transcript text is sent.</span></p>`;
  b.innerHTML = `<div class="kpi"><div><small>Language</small><b>${esc(s.language || "?")}</b></div><div><small>Probability</small><b>${s.language_probability ?? "–"}</b></div><div><small>Backend</small><b>${esc(s.backend)}</b></div></div>
    <p class="small muted">${esc(s.language_regions || "")}</p>
    <table><tr><th>Places</th><td>${list(c.places, (p) => `${esc(p.name)} <span class="muted">(${esc([p.kind,...(p.roles || [])].join(" · "))})</span>`)}</td></tr>
    <tr><th>Currency</th><td>${list(c.currencies, (x) => esc(x.currency))}</td></tr>
    <tr><th>Regional terms</th><td>${list(c.regional_terms, (x) => `${esc(x.term)} → ${esc(x.region)}`)}</td></tr>
    <tr><th>Phones</th><td>${list(c.phones, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr>
    <tr><th>Addresses</th><td>${list(c.addresses, (x) => `${esc(x.match)} <span class="muted">${esc(x.kind)}</span>`)}</td></tr></table>
    <details><summary>Offline place candidates · GeoNames / GTFS</summary>
      ${(s.segments || []).flatMap(g => (g.place_matches || []).map(m => `<p>${tsLink(g.start)} ${esc(m.alias)} · ${m.candidates.map(c => esc([c.name,c.country,c.kind,c.lat,c.lon].filter(Boolean).join(" "))).join(" / ")}${m.more ? " …" : ""}</p>`)).join("") || "No indexed matches"}</details>
    <h2 style="margin-top:.8rem">Transcript</h2>${trBar}${segs ? `<table><tr><th>Time</th><th>Text</th></tr>${segs}</table>` : '<p class="muted">(no speech detected)</p>'}`;
  const toggle = (btn, open) => {
    const en = btn.nextElementSibling;
    en.hidden = !open;
    btn.textContent = open ? "▾ EN" : "▸ EN";
    btn.setAttribute("aria-expanded", String(open));
  };
  $$(".tr-toggle", b).forEach((btn) => btn.addEventListener("click", (ev) => { ev.stopPropagation(); toggle(btn, btn.nextElementSibling.hidden); }));
  const all = $("#tr-all", b);
  if (all) all.addEventListener("click", (ev) => {
    ev.preventDefault();
    const open = all.textContent === "Expand all";
    $$(".tr-toggle", b).forEach((btn) => toggle(btn, open));
    all.textContent = open ? "Collapse all" : "Expand all";
  });
  const btn = $("#trbtn", b);
  if (btn) btn.addEventListener("click", async () => {
    btn.disabled = true;
    $("#trmsg").textContent = "Translating with AI… (about 20–30 s per few thousand characters)";
    try {
      const r = await api(`/api/runs/${RUN}/translate`, { method: "POST" });
      if (r.status !== "ok") throw new Error(r.error || r.reason || r.status);
      s.translation = r;
      renderSpeech(s);
    } catch (e) {
      btn.disabled = false;
      $("#trmsg").innerHTML = `<span class="err">${esc(e.message)}</span>`;
    }
  });
}

// ---------------------------------------------------------------- results dashboard (verdict, grid lock-in, live timeline)
const DCOL = { enf: "--enf", bird: "--bird", speech: "--speech", air: "--air", tone: "--tone", grid: "--acc" };
const cssVar = (v) => getComputedStyle(document.body).getPropertyValue(v).trim();
let MOTION = (() => { const v = localStorage.getItem("osint.motion"); return v === null ? !matchMedia("(prefers-reduced-motion: reduce)").matches : v === "1"; })();
function setMotion(on) {
  MOTION = on; localStorage.setItem("osint.motion", on ? "1" : "0");
  document.body.classList.toggle("nomotion", !on);
  $("#motionbtn").textContent = `Motion: ${on ? "on" : "off"}`; $("#motionbtn").setAttribute("aria-pressed", on);
  if (!on) { LOCK.p = 1; drawLock(); drawScope(); }
}
$("#motionbtn").addEventListener("click", () => setMotion(!MOTION));
setMotion(MOTION);

const DPR = Math.min(2, window.devicePixelRatio || 1);
function fitCanvas(cv) { const w = Math.round(cv.clientWidth * DPR), h = Math.round(cv.clientHeight * DPR); if (w && (cv.width !== w || cv.height !== h)) { cv.width = w; cv.height = h; } }
window.addEventListener("resize", () => { drawLock(); drawScope(); });
const gridMatch = (rep) => ((rep.detectors || {}).enf || {}).grid_match;
const bestGrid = (gm) => gm && gm.grids && gm.grids.find((g) => g.overlay && ["match", "possible"].includes(g.verdict));

function renderDash(rep) {
  const s = rep.summary || {}, hyps = s.hypotheses || [], top = hyps[0] || {}, d = rep.detectors || {};
  const audio = !!(rep.input || {}).playback;
  ["#lockpanel", "#livepanel", "#coverpanel"].forEach((id) => { $(id).hidden = !audio; });
  renderMap(rep);
  $("#radarpanel").hidden = !audio && !((rep.visuals || {}).images || []).length;
  // verdict
  const conf = Math.max(0, Math.min(1, +top.confidence || 0));
  // lead with the most specific place found; reports saved before "place" existed fall back to the vision place guess
  const place = top.place || "";
  $("#vregion").textContent = place || top.region || (audio ? "No location yet" : "Images only");
  $("#vregion").title = place;
  $("#vregion").classList.toggle("long", $("#vregion").textContent.length > 36);
  $("#vcands").textContent = place
    ? `${top.region}${top.candidates && top.candidates.length ? " · " + top.candidates.slice(0, 4).join(", ") : ""}`
    : (top.candidates || []).slice(0, 8).join(", ");
  $("#gaugepct").textContent = hyps.length ? Math.round(conf * 100) + "%" : "–";
  const gt = top.time_utc ? `${String(top.time_utc).slice(0, 19).replace("T", " ")} UTC${top.time_local ? " · " + String(top.time_local).slice(11, 16) + " local" : ""}` : "";
  $("#vtime").hidden = !gt; $("#vtime").textContent = "Recording started " + gt;
  $("#headline").textContent = place ? "" : s.headline || "";  // the title above already says it
  const colors = ["linear-gradient(90deg,var(--enf),var(--warn))", "var(--bird)", "var(--speech)", "var(--air)", "var(--muted)"];
  $("#hyps").innerHTML = hyps.slice(0, 4).map((h, i) => `<div class="hbar"><div class="lab"><span>${esc(h.region)} <span class="muted">· ${esc(h.basis || "")}</span></span><span class="v">${Math.round((+h.confidence || 0) * 100)}%</span></div>
    <div class="track"><div class="fill" data-w="${Math.round((+h.confidence || 0) * 100)}%" style="background:${colors[i] || colors[4]}"></div></div></div>`).join("");
  const grow = () => { $("#gaugearc").setAttribute("stroke-dasharray", `${(282.7 * conf).toFixed(1)} 400`); $$("#hyps .fill").forEach((f) => { f.style.width = f.dataset.w; }); };
  $("#gaugearc").setAttribute("stroke-dasharray", "0 400");
  if (MOTION) requestAnimationFrame(() => requestAnimationFrame(grow)); else grow();
  if (!$("#radarpanel").hidden) renderRadar(rep);  // images-only runs still get the visual layer
  if (!audio) return;
  renderLock(gridMatch(rep));
  renderLanes(rep); renderFound(rep); renderCover(gridMatch(rep), d.enf);
}

// grid-log lock-in: the recording's hum trace sweeps over the grid log at the best time and settles where they agree
const LOCK = { g: null, p: 1, t0: 0, raf: null };
function renderLock(gm) {
  const g = bestGrid(gm), chip = $("#lockchip");
  LOCK.g = g; cancelAnimationFrame(LOCK.raf);
  $("#lockcanvas").hidden = !g; $("#lockreplay").hidden = !g; $("#lockread").textContent = "";
  if (!gm) { chip.className = "vchip muted"; chip.textContent = "Not searched"; $("#locknote").textContent = "Search the grid logs from the ENF card above."; return; }
  if (!g) {
    const v = (gm.grids || [])[0], [cls, lab] = v ? (VERDICT[v.verdict] || ["muted", v.verdict]) : ["muted", gm.status || "–"];
    chip.className = "vchip " + cls; chip.textContent = lab;
    $("#locknote").textContent = (gm.headline || gm.message || "") + " The animated match appears when a grid log fits. Details and a new search are in the ENF card above.";
    return;
  }
  $("#locknote").textContent = `Grey: the ${g.grid_name} grid's frequency log. Bright: the hum in this recording. It sweeps across the log and settles where the two agree.`;
  LOCK.played = false; playLockWhenSeen();
}
// the panel sits in the Audio tab, often out of sight: run the sweep when it first comes into view
const LOCK_IO = window.IntersectionObserver ? new IntersectionObserver((es) => {
  if (es.some((e) => e.isIntersecting) && LOCK.g && !LOCK.played) { LOCK.played = true; replayLock(); }
}, { threshold: 0.4 }) : null;
function playLockWhenSeen() { if (LOCK_IO) { LOCK_IO.unobserve($("#lockcanvas")); LOCK_IO.observe($("#lockcanvas")); } else replayLock(); }
function replayLock() { LOCK.t0 = performance.now(); LOCK.p = MOTION ? 0 : 1; cancelAnimationFrame(LOCK.raf); stepLock(); }
$("#lockreplay").addEventListener("click", replayLock);
function stepLock() {
  if (MOTION && LOCK.p < 1) LOCK.p = Math.min(1, (performance.now() - LOCK.t0) / 4500);
  drawLock();
  if (LOCK.p < 1 && MOTION) LOCK.raf = requestAnimationFrame(stepLock);
}
function drawLock() {
  const g = LOCK.g, cv = $("#lockcanvas"); if (!g || cv.hidden) return;
  fitCanvas(cv);
  const o = g.overlay, n = o.t.length, ctx = cv.getContext("2d"), W = cv.width, H = cv.height, pad = 18 * DPR;
  const e = 1 - Math.pow(1 - LOCK.p, 3), shift = Math.round(Math.sin(LOCK.p * 15) * (1 - e) * n * 0.45);
  const all = o.clip.concat(o.reference); let lo = Math.min(...all), hi = Math.max(...all); if (hi - lo < 1e-4) { lo -= 0.005; hi += 0.005; }
  const X = (i) => pad + (i / (n - 1)) * (W - 2 * pad), Y = (v) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = cssVar("--line"); ctx.setLineDash([4, 6]); ctx.lineWidth = 1;
  for (let k = 1; k < 4; k++) { ctx.beginPath(); ctx.moveTo(pad, pad + k * (H - 2 * pad) / 4); ctx.lineTo(W - pad, pad + k * (H - 2 * pad) / 4); ctx.stroke(); }
  ctx.setLineDash([]);
  const line = (ys, off, style, w, glow) => {
    ctx.strokeStyle = style; ctx.lineWidth = w * DPR; ctx.shadowColor = glow || "transparent"; ctx.shadowBlur = glow ? 14 : 0; ctx.beginPath();
    let started = false;
    ys.forEach((v, i) => { const j = i + off; if (j < 0 || j >= n || v == null) return; started ? ctx.lineTo(X(j), Y(v)) : ctx.moveTo(X(j), Y(v)); started = true; });
    ctx.stroke(); ctx.shadowBlur = 0;
  };
  line(o.reference, 0, cssVar("--muted"), 2.5);
  const grad = ctx.createLinearGradient(0, 0, W, 0); grad.addColorStop(0, cssVar("--enf")); grad.addColorStop(1, cssVar("--tone"));
  line(o.clip, shift, grad, 3.2, cssVar("--enf"));
  const b = g.best || {}, locked = LOCK.p >= 1, chip = $("#lockchip");
  const [cls, lab] = VERDICT[g.verdict] || ["muted", g.verdict];
  chip.className = "vchip " + (locked ? "lock" : "muted");
  chip.textContent = locked ? `${lab} · ${g.grid_name} · ${String(b.start_utc || "").slice(11, 19)} UTC` : "Searching the log…";
  const sec = o.t.length > 1 ? (o.t[1] - o.t[0]) * shift : 0;
  $("#lockread").innerHTML = locked ? `fit <b>${esc(b.rmse_mhz)}</b> mHz · ${num(g.uniqueness, 1)}× closer than any other time` : `offset ${sec >= 0 ? "+" : ""}${sec.toFixed(0)} s`;
}

// live scope (Web Audio analyser on the player) and detector lanes
let ACTX = null, ANALYSER = null, SCOPEBUF = null, SCOPERAF = null;
let SRCNODE = null;
function ensureAnalyser() {
  if (ANALYSER || !window.AudioContext) return;
  try {
    ACTX = new AudioContext(); SRCNODE = ACTX.createMediaElementSource(player);
    ANALYSER = ACTX.createAnalyser(); ANALYSER.fftSize = 2048; SCOPEBUF = new Uint8Array(ANALYSER.fftSize);
    ANALYSER.connect(ACTX.destination);
  } catch (e) { console.warn("Live audio unavailable:", e); ANALYSER = null; return; }
  buildMix();
}

// Mute / solo per lane. A recording is one mixed signal, so each lane is isolated by the frequency
// band its detector listens to (the ENF lane by the hum's harmonics). Sounds sharing a band come through together.
const BANDS = { bird: [1500, 10000], speech: [300, 3400], air: [20, 500], tone: [350, 2100] };
const MIX = { mute: new Set(), solo: new Set() };
function humFreqs() {
  // the same harmonics the ENF detector measures (1st to 4th); an inconclusive hum gets both families
  const enf = (REPORT && REPORT.detectors && REPORT.detectors.enf) || {}, f0 = +enf.nominal_frequency;
  const bases = f0 === 50 || f0 === 60 ? [f0] : [50, 60];
  return bases.flatMap((b) => {
    const rows = ((enf.harmonics || {})[String(b)] || []).map((r) => +r.frequency).filter((f) => f > 0);
    return rows.length ? rows : [1, 2, 3, 4].map((k) => b * k);
  });
}
function biquad(type, f, q) { const n = ACTX.createBiquadFilter(); n.type = type; n.frequency.value = f; if (q) n.Q.value = q; return n; }
function muteStage(k) {
  if (k === "enf") {
    const fs = humFreqs().map((f) => biquad("notch", f, 30));
    fs.reduce((a, b) => (a.connect(b), b));
    return [fs[0], fs[fs.length - 1]];
  }
  const [lo, hi] = BANDS[k], inp = ACTX.createGain(), out = ACTX.createGain();
  const below = biquad("lowpass", lo, 0.7), above = biquad("highpass", hi, 0.7);
  inp.connect(below); inp.connect(above); below.connect(out); above.connect(out);
  return [inp, out];
}
function soloStage(k) {
  const inp = ACTX.createGain(), out = ACTX.createGain();
  if (k === "enf") {
    out.gain.value = 6;  // the hum is quiet once everything else is filtered away
    humFreqs().forEach((f) => { const bp = biquad("bandpass", f, 25); inp.connect(bp); bp.connect(out); });
  } else {
    const [lo, hi] = BANDS[k], hp = biquad("highpass", lo, 0.7), lp = biquad("lowpass", hi, 0.7);
    inp.connect(hp); hp.connect(lp); lp.connect(out);
  }
  return [inp, out];
}
function buildMix() {
  if (!ACTX || !SRCNODE) return;
  SRCNODE.disconnect();
  try { wireMix(); } catch (e) { console.warn("Mute/solo filter failed, playing unfiltered:", e); SRCNODE.disconnect(); SRCNODE.connect(ANALYSER); }
}
function wireMix() {
  let node = SRCNODE;
  MIX.mute.forEach((k) => { const [i, o] = muteStage(k); node.connect(i); node = o; });
  if (MIX.solo.size) {
    const sum = ACTX.createGain();
    MIX.solo.forEach((k) => { const [i, o] = soloStage(k); node.connect(i); o.connect(sum); });
    node = sum;
  }
  node.connect(ANALYSER);
}
function toggleMix(kind, k) {
  MIX[kind].has(k) ? MIX[kind].delete(k) : MIX[kind].add(k);
  if (kind === "solo") MIX.mute.delete(k); else MIX.solo.delete(k);
  buildMix(); paintMix();
}
function paintMix() {
  $$("#lanes .lane").forEach((l) => {
    const k = l.dataset.k, m = MIX.mute.has(k), s = MIX.solo.has(k);
    $(".m", l).setAttribute("aria-pressed", m); $(".s", l).setAttribute("aria-pressed", s);
    l.classList.toggle("muted", m || (MIX.solo.size > 0 && !s));
  });
  const on = [...MIX.solo].map((k) => LANE_NAMES[k]), off = [...MIX.mute].map((k) => LANE_NAMES[k]);
  $("#mixnote").textContent = on.length || off.length
    ? `${on.length ? "Solo: " + on.join(", ") + ". " : ""}${off.length ? "Muted: " + off.join(", ") + ". " : ""}Filtered by frequency band, so sounds in the same band come through together.`
    : "M mutes a lane and S plays only that lane, by filtering the audio to the frequency band its detector listens to.";
}
const LANE_NAMES = { enf: "ENF hum", bird: "BirdNET", speech: "Speech", air: "Aircraft", tone: "Tones" };
function drawScope() {
  const cv = $("#scope"); fitCanvas(cv); const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0, cssVar("--speech")); grad.addColorStop(.5, cssVar("--acc")); grad.addColorStop(1, cssVar("--enf"));
  ctx.strokeStyle = grad; ctx.lineWidth = 2.5 * DPR;
  const live = ANALYSER && !player.paused && MOTION;
  ctx.shadowColor = cssVar("--acc"); ctx.shadowBlur = live ? 16 : 0; ctx.beginPath();
  if (live) {
    ANALYSER.getByteTimeDomainData(SCOPEBUF);
    for (let x = 0; x < W; x += 2) { const v = SCOPEBUF[Math.min(SCOPEBUF.length - 1, Math.floor(x / W * SCOPEBUF.length))] / 128 - 1; const y = H / 2 + v * H * 0.9; x ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
  } else { ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); }
  ctx.stroke(); ctx.shadowBlur = 0;
  if (!live) { ctx.fillStyle = cssVar("--muted"); ctx.font = `${13 * DPR}px Inter, sans-serif`; ctx.fillText(MOTION ? "Press play to see the live waveform" : "Motion is off (the player still works)", 14 * DPR, 22 * DPR); }
}
function scopeLoop() { drawScope(); updateLaneHead(); SCOPERAF = player.paused ? null : requestAnimationFrame(scopeLoop); }
// one audio element, two play buttons: the waveform panel's and the small one in the sticky header
const playBtns = () => [$("#liveplay"), $("#miniplay")];
const setPlayBtns = (playing) => playBtns().forEach((b) => { b.textContent = playing ? "❚❚" : "▶"; b.setAttribute("aria-label", playing ? "Pause" : "Play"); });
player.addEventListener("play", () => { ensureAnalyser(); if (ACTX && ACTX.state === "suspended") ACTX.resume(); setPlayBtns(true); if (!SCOPERAF) scopeLoop(); });
player.addEventListener("pause", () => { setPlayBtns(false); drawScope(); updateLaneHead(); });
player.addEventListener("ended", () => setPlayBtns(false));
player.addEventListener("loadstart", () => setPlayBtns(false));
["timeupdate", "seeked"].forEach((ev) => player.addEventListener(ev, updateLaneHead));
// BirdNET scores 3-second windows, so one bird or voice shows up as a run of identical hits: merge them
function mergeDets(dets) {
  const out = [];
  [...dets].sort((a, b) => a.start - b.start).forEach((d) => {
    const label = d.common_name || d.scientific_name || "?", prev = out.find((o) => o.label === label && d.start <= o.end + 0.5);
    if (prev) { prev.end = Math.max(prev.end, d.end); prev.n += 1; prev.conf = Math.max(prev.conf, +d.confidence || 0); }
    else out.push({ label, start: d.start, end: d.end, n: 1, conf: +d.confidence || 0, kind: d.kind || (d.scientific_name && d.scientific_name === d.common_name ? "sound_event" : "species") });
  });
  return out;
}
playBtns().forEach((b) => b.addEventListener("click", () => { if (!player.src) return; player.paused ? player.play().catch(() => {}) : player.pause(); }));

let LANEDUR = 0;
function renderLanes(rep) {
  const d = rep.detectors || {}, dur = LANEDUR = +(rep.input || {}).duration_s || 0;
  const pct = (t) => `${Math.max(0, Math.min(100, (+t / (dur || 1)) * 100)).toFixed(2)}%`;
  const wid = (a, b) => `max(6px, ${Math.max(0, Math.min(100, ((+b - +a) / (dur || 1)) * 100)).toFixed(2)}%)`;
  const seg = (a, b, label, title, cls = "") => `<button class="seg ${cls}" style="left:${pct(a)};width:${wid(a, b)}" data-t="${+a || 0}" title="${esc(title || label)}">${esc(label)}</button>`;
  const enf = d.enf || {}, tr = enf.track || {}, bio = d.bioacoustics || {}, sp = d.speech || {}, ac = d.aircraft || {}, to = d.tones || {};
  const lanes = [
    ["enf", "ENF hum", enf.status === "ok" && enf.nominal_frequency ? [[50, 60].includes(enf.nominal_frequency)
      ? seg((tr.times || [0])[0] || 0, (tr.times || []).slice(-1)[0] || dur, `${enf.nominal_frequency} Hz hum`, enf.interpretation)
      : seg(0, dur, "Hum inconclusive: no clear 50 or 60 Hz", enf.interpretation, "ev")] : [], enf.status],
    ["bird", "BirdNET", mergeDets((bio.birdnet || {}).detections || []).map((x) => seg(x.start, x.end,
      `${x.label}${x.n > 1 ? " ×" + x.n : ""}`, `${x.label}${x.kind === "sound_event" ? " (sound event, not a species)" : ""} · best ${num(x.conf)} · ${fmtT(x.start)}–${fmtT(x.end)}`, x.kind === "sound_event" ? "ev" : "")), bio.status],
    ["speech", "Speech", (sp.segments || []).map((x) => seg(x.start, x.end, x.text, `${fmtT(x.start)} ${x.text}`)), sp.status],
    ["air", "Aircraft", (ac.events || []).map((x) => seg(x.start, x.end, `pass${x.est_speed_kts ? " ~" + num(x.est_speed_kts, 0) + " kt" : ""}`)), ac.status],
    ["tone", "Tones", (to.phone_tones || []).map((x) => seg(x.start, x.end, x.best || "tone")).concat((to.sirens || []).map((x) => seg(x.start, x.end, `siren ${x.type || ""}`))), to.status],
  ];
  $("#legend").innerHTML = lanes.map(([k, name]) => `<span style="--c:var(${DCOL[k]})"><i></i>${name}</span>`).join("");
  const ms = window.AudioContext ? "" : " disabled title=\"This browser has no Web Audio\"";
  $("#lanes").innerHTML = lanes.map(([k, name, segs, st]) => `<div class="lane" data-k="${k}" style="--c:var(${DCOL[k]})"><span class="ln"><i></i><span class="lname">${name}</span>
      <button class="m" data-k="${k}" aria-pressed="false" aria-label="Mute ${name}" title="Mute: filter out this lane's frequency band"${ms}>M</button><button class="s" data-k="${k}" aria-pressed="false" aria-label="Solo ${name}" title="Solo: play only this lane's frequency band"${ms}>S</button></span><div class="lt">${segs.join("") ||
    `<span class="none">${st ? (st === "ok" ? "nothing found" : esc(st)) : "not run"}</span>`}</div></div>`).join("") + '<span class="lanehead" id="lanehead"></span>';
  $$("#lanes .m").forEach((b) => b.addEventListener("click", () => toggleMix("mute", b.dataset.k)));
  $$("#lanes .s").forEach((b) => b.addEventListener("click", () => toggleMix("solo", b.dataset.k)));
  paintMix(); buildMix();
  $$("#lanes .seg").forEach((b) => b.addEventListener("click", () => seek(+b.dataset.t, true)));
  $("#lanes").onclick = (e) => {
    if (e.target.closest(".seg") || e.target.closest(".ln")) return;
    const lt = $("#lanes .lt"); if (!lt || !dur) return;
    const r = lt.getBoundingClientRect(); const f = (e.clientX - r.left) / r.width; if (f >= 0 && f <= 1) seek(f * dur, false);
  };
  drawScope(); updateLaneHead();
}
function updateLaneHead() {
  const h = $("#lanehead"); if (!h || !LANEDUR) return;
  const f = Math.max(0, Math.min(1, player.currentTime / LANEDUR));
  h.style.left = `calc(var(--lnw) + (100% - var(--lnw)) * ${f.toFixed(4)})`;
  $("#liveclock").textContent = `${fmtT(player.currentTime)} / ${fmtT(LANEDUR)}`;
  $("#miniclock").textContent = `${fmtT(player.currentTime)} / ${fmtT(LANEDUR)}`;
}

function strengths(rep) {
  const d = rep.detectors || {}, enf = d.enf || {}, gm = enf.grid_match, bio = d.bioacoustics || {}, sp = d.speech || {}, ac = d.aircraft || {}, to = d.tones || {};
  const gv = { match: 1, possible: 0.6, ambiguous: 0.25, too_short: 0.2 };
  const gbest = gm && gm.grids ? Math.max(0, ...gm.grids.map((g) => gv[g.verdict] || 0)) : 0;
  const maxc = (a, k = "confidence") => Math.max(0, ...(a || []).map((x) => +x[k] || 0));
  return [
    ["ENF hum", enf.status === "ok" ? +enf.confidence || 0 : 0], ["Grid log", gbest],
    ["Birds", maxc((bio.birdnet || {}).species, "max_confidence") || ((bio.fallback || {}).likely_birdsong ? 0.2 : 0)],
    ["Speech", (sp.segments || []).length ? +sp.language_probability || 0.5 : 0],
    ["Aircraft", maxc(ac.events)], ["Tones", Math.max(maxc(to.phone_tones), maxc(to.sirens))],
  ];
}
// what the screengrabs / frames contributed, on the same 0-1 scale as the audio detectors
function visualStrengths(rep) {
  const v = rep.visuals || {}, a = v.analysis || {}, ok = a.status === "ok", o = v.osm || {}, bz = v.business || {};
  const maxc = (xs) => Math.max(0, ...(xs || []).map((x) => +x.confidence || 0));
  return [
    ["Country", ok ? maxc(a.country) : 0], ["Region", ok ? maxc(a.region) : 0],
    ["Exact place", ok ? +((a.place_guess || {}).confidence) || 0 : 0],
    ["Businesses", bz.status === "ok" ? maxc((bz.candidates || []).slice(0, 1)) : o.status === "ok" ? maxc((o.candidates || []).slice(0, 1)) : 0],
    ["Photo GPS", (v.images || []).some((x) => (x.exif || {}).gps) ? 0.9 : 0],
  ];
}
let RADAR_LAYERS = { audio: true, visual: true };
function renderRadar(rep) {
  const hasA = !!(rep.input || {}).playback, hasV = ((rep.visuals || {}).images || []).length > 0;
  $("#radarlayers").hidden = !(hasA && hasV);
  const showA = hasA && (RADAR_LAYERS.audio || !hasV), showV = hasV && (RADAR_LAYERS.visual || !hasA);
  $$("#radarlayers button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.layer === "audio" ? showA : showV));
  // one set of axes per layer that is on; each layer's shape sits on its own axes and stays at the centre on the other's
  const axes = [...(showA ? strengths(rep).map(([l, x]) => [l, x, "audio"]) : []), ...(showV ? visualStrengths(rep).map(([l, x]) => [l, x, "visual"]) : [])];
  const n = Math.max(3, axes.length), cx = 150, cy = 132;
  const pt = (k, r) => { const a = -Math.PI / 2 + (k * 2 * Math.PI) / n; return [cx + Math.cos(a) * r, cy + Math.sin(a) * r]; };
  const poly = (f) => [...Array(n)].map((_, k) => pt(k, f(k)).map((x) => x.toFixed(1)).join(",")).join(" ");
  const layerPoly = (layer) => poly((k) => (axes[k] && axes[k][2] === layer ? 105 * Math.max(0.03, Math.min(1, axes[k][1])) : 2));
  $("#radar").innerHTML = [35, 70, 105].map((r) => `<polygon class="ring" points="${poly(() => r)}"/>`).join("") +
    [...Array(n)].map((_, k) => { const [x, y] = pt(k, 105); return `<line class="spoke" x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"/>`; }).join("") +
    (showA ? `<polygon class="shape audio" data-to="${layerPoly("audio")}" points="${poly(() => 2)}"/>` : "") +
    (showV ? `<polygon class="shape visual" data-to="${layerPoly("visual")}" points="${poly(() => 2)}"/>` : "") +
    axes.map(([label, val, layer], k) => {
      const [x, y] = pt(k, 120), anchor = Math.abs(x - cx) < 8 ? "middle" : x > cx ? "start" : "end";
      return `<text class="${layer}" x="${x.toFixed(0)}" y="${(y + 4).toFixed(0)}" text-anchor="${anchor}">${esc(label)} ${num(val, 1)}</text>`;
    }).join("");
  const go = () => $$("#radar .shape").forEach((p) => p.setAttribute("points", p.dataset.to));
  if (MOTION) requestAnimationFrame(() => requestAnimationFrame(go)); else go();
}
$$("#radarlayers button").forEach((b) => b.addEventListener("click", () => {
  const k = b.dataset.layer, other = k === "audio" ? "visual" : "audio";
  RADAR_LAYERS[k] = !RADAR_LAYERS[k];
  if (!RADAR_LAYERS[k] && !RADAR_LAYERS[other]) RADAR_LAYERS[other] = true;  // keep at least one layer on
  if (REPORT) renderRadar(REPORT);
}));
function renderFound(rep) {
  const d = rep.detectors || {};
  const rows = [["enf", "ENF mains hum", d.enf, "#enfcard"], ["bird", "Birds & wildlife", d.bioacoustics, "#biocard"], ["speech", "Speech", d.speech, "#speechcard"],
    ["air", "Aircraft & ADS-B", d.aircraft, "#aircard"], ["tone", "Sirens & phone tones", d.tones, "#tonecard"]];
  const v = strengths(rep), hit = { enf: v[0][1] > 0.3, bird: v[2][1] > 0.25, speech: v[3][1] > 0, air: v[4][1] > 0, tone: v[5][1] > 0 };
  $("#foundlist").innerHTML = rows.map(([k, name, x, card]) => `<div class="found ${x && hit[k] ? "hit" : "miss"}" style="--c:var(${DCOL[k]})" data-card="${card}" tabindex="0" role="button">
    <i></i><div><b>${name}</b><span>${esc(!x ? "Not run" : x.status !== "ok" ? `${x.status}${x.reason ? ": " + x.reason : x.error ? ": " + x.error : ""}` : x.interpretation || "Done")}</span></div></div>`).join("");
  $$("#foundlist .found").forEach((el) => {
    const go = () => { setRTab("audio"); const c = $(el.dataset.card); c.scrollIntoView({ behavior: MOTION ? "smooth" : "auto", block: "start" }); c.classList.remove("flash"); void c.offsetWidth; c.classList.add("flash"); };
    el.addEventListener("click", go); el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}
function renderCover(gm, enf) {
  const items = [];
  if (enf && enf.nominal_frequency === 60) items.push(["no", "60 Hz grids", "Grid-log matching covers 50 Hz grids only (GB, Nordic)"]);
  ((gm || {}).grids || []).forEach((g) => {
    const [, lab] = VERDICT[g.verdict] || ["", g.verdict];
    items.push([["match", "possible"].includes(g.verdict) ? "match" : ["ambiguous", "too_short", "too_noisy"].includes(g.verdict) ? "warn" : "no", g.grid_name, lab]);
  });
  ((gm || {}).not_covered || []).forEach((n) => items.push(["", n, "No public log"]));
  $("#coverlist").innerHTML = items.length ? items.map(([c, n, s]) => `<div class="cover ${c}"><i></i><b>${esc(n)}</b><small>${esc(s)}</small></div>`).join("")
    : '<p class="small muted">No grid-log search for this run.</p>';
}

// ---------------------------------------------------------------- "Where the evidence points": offline world map
// Country borders: Natural Earth 1:110m (public domain), shipped as /static/world.json, so this works offline.
let WORLD = null;
function loadWorld() {
  if (!WORLD) WORLD = fetch("/static/world.json").then((r) => r.json()).then((w) => {
    const byIso = {}, names = [];
    w.countries.forEach((c) => { if (c.iso) byIso[c.iso] = c; c.names.forEach((n) => names.push([n.toLowerCase(), c.iso || c.a3])); });
    return { ...w, byIso, names };
  });
  return WORLD;
}
const US_STATES = "Alabama,Alaska,Arizona,Arkansas,California,Colorado,Connecticut,Delaware,Florida,Hawaii,Idaho,Illinois,Indiana,Iowa,Kansas,Kentucky,Louisiana,Maine,Maryland,Massachusetts,Michigan,Minnesota,Mississippi,Missouri,Montana,Nebraska,Nevada,New Hampshire,New Jersey,New Mexico,New York,North Carolina,North Dakota,Ohio,Oklahoma,Oregon,Pennsylvania,Rhode Island,South Carolina,South Dakota,Tennessee,Texas,Utah,Vermont,Virginia,Washington,West Virginia,Wisconsin,Wyoming";
const PLACE_ALIAS = Object.assign(
  Object.fromEntries(US_STATES.split(",").map((s) => [s.toLowerCase(), "US"])),
  Object.fromEntries("Alberta,British Columbia,Manitoba,New Brunswick,Newfoundland,Nova Scotia,Ontario,Quebec,Québec,Saskatchewan,Yukon,Nunavut,Northwest Territories".split(",").map((s) => [s.toLowerCase(), "CA"])),
  Object.fromEntries("New South Wales,Queensland,Tasmania,Western Australia,South Australia,Northern Territory".split(",").map((s) => [s.toLowerCase(), "AU"])),
  {
    england: "GB", scotland: "GB", wales: "GB", "northern ireland": "GB", britain: "GB", "great britain": "GB", uk: "GB", "u.k.": "GB",
    usa: "US", "u.s.": "US", "u.s.a.": "US", america: "US", "united states": "US", "washington, d.c.": "US",
    tokyo: "JP", osaka: "JP", kyoto: "JP", shibuya: "JP", shinjuku: "JP", seoul: "KR", beijing: "CN", shanghai: "CN", "hong kong": "CN",
    taipei: "TW", bangkok: "TH", delhi: "IN", "new delhi": "IN", mumbai: "IN", dubai: "AE", istanbul: "TR", moscow: "RU",
    paris: "FR", london: "GB", manchester: "GB", berlin: "DE", munich: "DE", hamburg: "DE", madrid: "ES", barcelona: "ES", rome: "IT", milan: "IT",
    amsterdam: "NL", brussels: "BE", vienna: "AT", zurich: "CH", geneva: "CH", stockholm: "SE", oslo: "NO", copenhagen: "DK", helsinki: "FI",
    dublin: "IE", lisbon: "PT", warsaw: "PL", prague: "CZ", athens: "GR", cairo: "EG", lagos: "NG", nairobi: "KE", johannesburg: "ZA",
    "cape town": "ZA", sydney: "AU", melbourne: "AU", brisbane: "AU", perth: "AU", auckland: "NZ", toronto: "CA", vancouver: "CA",
    montreal: "CA", calgary: "CA", "mexico city": "MX", "são paulo": "BR", "sao paulo": "BR", "rio de janeiro": "BR", "buenos aires": "AR",
    lima: "PE", bogota: "CO", bogotá: "CO", "new york": "US", "new york city": "US", manhattan: "US", brooklyn: "US", bronx: "US",
    "los angeles": "US", chicago: "US", "san francisco": "US", "santa monica": "US", seattle: "US", miami: "US", "las vegas": "US", boston: "US",
  });
// broad areas shade every country in them, lightly
const PLACE_GROUPS = {
  europe: { cont: "Europe" }, asia: { cont: "Asia" }, "most of asia": { cont: "Asia" }, africa: { cont: "Africa" }, oceania: { cont: "Oceania" },
  "south america": { cont: "South America" }, "north america": { sub: "Northern America", iso: ["MX"] }, "middle east": { sub: "Western Asia" },
  "central america": { sub: "Central America" }, caribbean: { sub: "Caribbean" }, "caribbean (most)": { sub: "Caribbean" },
  "uk & ireland": { iso: ["GB", "IE"] }, nordic: { iso: ["NO", "SE", "FI", "DK", "IS"] }, scandinavia: { iso: ["NO", "SE", "DK"] },
  "nordic grid": { iso: ["NO", "SE", "FI", "DK"] }, "great britain grid": { iso: ["GB"] },
};
const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function resolvePlace(raw, W) {
  const s = String(raw || "").trim(), low = s.toLowerCase();
  if (/^[A-Z]{2}$/.test(s)) return W.byIso[s] ? { iso: [s], broad: false } : null;
  const ll = s.match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)/);
  if (ll) return { pin: { lat: +ll[1], lon: +ll[2] } };
  const g = PLACE_GROUPS[low];
  if (g) return { iso: W.countries.filter((c) => c.iso && ((g.cont && c.cont === g.cont) || (g.sub && c.sub === g.sub) || (g.iso || []).includes(c.iso))).map((c) => c.iso), broad: true };
  // every country name or place alias in the text counts; longer names claim their words first,
  // so "New Mexico" is the US, not Mexico, and "Norway, Sweden and Finland" is all three
  const hits = [];
  const consider = (name, iso) => {
    if (name.length < 3) return;
    const m = new RegExp(`(^|[^\\p{L}])(${reEsc(name)})(?=$|[^\\p{L}])`, "u").exec(low);
    if (m) hits.push([m.index + m[1].length, name.length, iso]);
  };
  W.names.forEach(([n, iso]) => consider(n, iso));
  Object.entries(PLACE_ALIAS).forEach(([n, iso]) => consider(n, iso));
  const taken = [], isos = new Set();
  hits.sort((a, b) => b[1] - a[1]).forEach(([at, len, iso]) => {
    if (taken.some(([a, l]) => at < a + l && a < at + len)) return;
    taken.push([at, len]); if (W.byIso[iso]) isos.add(iso);
  });
  return isos.size ? { iso: [...isos], broad: false } : null;
}
// country -> {score, sources}, plus pins with real coordinates
function locationEvidence(rep, W) {
  const C = {}, pins = [];
  const add = (iso, score, src) => {
    const c = C[iso] || (C[iso] = { score: 0, sources: new Set() });
    c.score = Math.max(c.score, score); c.sources.add(src);
  };
  ((rep.summary || {}).hypotheses || []).forEach((h) => {
    const conf = +h.confidence || 0, src = String(h.region || "").replace(/\s*\(.*\)$/, "");
    (h.candidates || []).slice(0, 8).forEach((cand) => {
      const r = resolvePlace(cand, W); if (!r) return;
      // business and map-match spots are pinned from their own data below, with better labels
      if (r.pin && !/^(Businesses located|Visual brand co-location)/.test(h.region || "")) pins.push({ ...r.pin, label: `${h.region}: ${cand}`, kind: "coord" });
      (r.iso || []).forEach((iso) => add(iso, conf * (r.broad ? 0.35 : 1), src));
    });
  });
  const v = rep.visuals || {}, a = v.analysis || {};
  if (a.status === "ok") {
    (a.country || []).forEach((c) => { const r = resolvePlace(c.name, W); (r && r.iso || []).forEach((iso) => add(iso, +c.confidence || 0, "Visual clues")); });
    const pg = a.place_guess || {};
    if (Number.isFinite(+pg.lat) && Number.isFinite(+pg.lon) && pg.lat !== null && pg.lon !== null && Math.abs(pg.lat) <= 90 && Math.abs(pg.lon) <= 180) {
      const cs = pg.coords || {}, approx = cs.precision === "area";
      pins.push({ lat: +pg.lat, lon: +pg.lon, kind: "place", precise: !approx,
        label: `${pg.description} (${pct(pg.confidence)})${approx ? ` · pinned at the area "${cs.query}", not the exact spot` : cs.source === "OpenStreetMap" ? " · located with OpenStreetMap" : ""}` });
    }
  }
  (v.images || []).forEach((x) => { const g = (x.exif || {}).gps; if (g) pins.push({ lat: g.lat, lon: g.lon, label: `Photo GPS in ${x.file}`, kind: "gps" }); });
  ((v.business || {}).status === "ok" ? v.business.candidates : []).filter((c) => c.confidence >= 0.3).slice(0, 2).forEach((c, i) => pins.push({ lat: c.lat, lon: c.lon, kind: "biz", precise: i === 0 && c.confidence >= 0.5,
    label: `Businesses together: ${c.description} (${c.matched} of ${c.of}, ${pct(c.confidence)})` }));
  ((v.osm || {}).candidates || []).slice(0, 3).forEach((c) => pins.push({ lat: c.lat, lon: c.lon, label: `Map match: ${c.matched} of ${c.of} businesses`, kind: "osm" }));
  const rank = { place: 0, gps: 1, biz: 2, coord: 3, osm: 4 };
  pins.sort((a, b) => (rank[a.kind] ?? 9) - (rank[b.kind] ?? 9));  // the list under the map shows the first three
  return { C, pins };
}
// the built-in outlines stop at country level: street-level detail opens in a full map (a link the user clicks, nothing loads)
const OSM_SITE = "https://www.openstreetmap.org/", GMAPS_SITE = "https://www.google.com/maps/search/";
function streetLinks(p) {
  const la = (+p.lat).toFixed(6), lo = (+p.lon).toFixed(6);
  return ` · <a target="_blank" rel="noopener noreferrer" href="${OSM_SITE}?mlat=${la}&amp;mlon=${lo}#map=18/${la}/${lo}">OpenStreetMap ↗</a>` +
    ` · <a target="_blank" rel="noopener noreferrer" href="${GMAPS_SITE}?api=1&amp;query=${la},${lo}">Google Maps ↗</a>`;
}
const MAPV = { fit: true, box: null, world: [0, 0, 360, 142], raf: null };
async function renderMap(rep) {
  const svg = $("#worldmap"), list = $("#maplist");
  let W;
  try { W = await loadWorld(); } catch (e) { svg.innerHTML = ""; list.innerHTML = `<p class="err small">Map data failed to load: ${esc(e.message)}</p>`; return; }
  if (rep !== REPORT) return;  // another run was opened while the map loaded
  const { C, pins } = locationEvidence(rep, W), max = Math.max(0, ...Object.values(C).map((c) => c.score));
  const px = (lon, lat) => [lon + 180, 84 - lat];
  svg.innerHTML = `<rect class="sea" x="-400" y="-400" width="1200" height="1000"/>` + W.countries.map((c) => {
    const e = C[c.iso || c.a3], s = e ? e.score : 0;
    const tip = e ? `${c.name}: ${Math.round(s * 100)}%, from ${[...e.sources].join(", ")}` : c.name;
    return `<path d="${c.d}" class="${e ? "hit" : ""}" data-iso="${c.iso}" style="--s:${(0.18 + 0.82 * (max ? s / max : 0)).toFixed(3)}"><title>${esc(tip)}</title></path>`;
  }).join("") + pins.map((p, i) => {
    const [x, y] = px(+p.lon, +p.lat);
    return `<g class="pin ${p.kind}" data-x="${x.toFixed(2)}" data-y="${y.toFixed(2)}" style="--d:${i * 0.15}s"><circle class="pulse" r="5"/><circle r="2.6"/><title>${esc(p.label)}</title></g>`;
  }).join("");
  // fit to the strongest countries and every pin
  const strong = Object.entries(C).filter(([, c]) => c.score >= max * 0.6).map(([iso]) => $(`#worldmap path[data-iso="${iso}"]`)).filter(Boolean);
  let bx = null;
  const grow = (x0, y0, x1, y1) => { bx = bx ? [Math.min(bx[0], x0), Math.min(bx[1], y0), Math.max(bx[2], x1), Math.max(bx[3], y1)] : [x0, y0, x1, y1]; };
  // a pin for the place itself (or photo GPS) beats country outlines: zoom straight to it
  const focus = pins.filter((p) => p.kind === "gps" || p.kind === "place" || (p.kind === "biz" && p.precise));
  let minW = 48;
  if (focus.length) {
    focus.forEach((p) => { const [x, y] = px(+p.lon, +p.lat); grow(x, y, x, y); });
    minW = focus.some((p) => p.kind === "gps" || p.precise) ? 10 : 22;
  } else {
    strong.forEach((p) => {
      const b = p.getBBox(), c = (W.byIso[p.dataset.iso] || {}).c;
      // countries with far-flung parts (the US with Alaska, France with Guiana) zoom on their main body
      if (b.width < 70) grow(b.x, b.y, b.x + b.width, b.y + b.height); else if (c) grow(c[0] - 22, c[1] - 11, c[0] + 22, c[1] + 11);
    });
    pins.forEach((p) => { const [x, y] = px(+p.lon, +p.lat); grow(x - 2, y - 2, x + 2, y + 2); });
  }
  if (bx) {
    let w = Math.max(minW, (bx[2] - bx[0]) * 1.5), h = Math.max(minW * 142 / 360, (bx[3] - bx[1]) * 1.5);
    if (w / h > 360 / 142) h = w * 142 / 360; else w = h * 360 / 142;
    if (w >= 300) MAPV.box = null;  // spread across the globe: the world view already shows it
    else {
      const x = Math.max(0, Math.min(360 - w, (bx[0] + bx[2]) / 2 - w / 2)), y = Math.max(0, Math.min(142 - h, (bx[1] + bx[3]) / 2 - h / 2));
      MAPV.box = [x, y, w, h];
    }
  } else MAPV.box = null;
  $("#mapfit").hidden = !MAPV.box;
  // runs analysed before place guesses got coordinates: offer to look the place up
  const a = (rep.visuals || {}).analysis || {}, pg = a.status === "ok" ? a.place_guess || {} : {};
  const needPin = !!pg.description && !pins.some((p) => p.kind === "place");
  $("#maplocate").hidden = !needPin;
  $("#maplocate").textContent = (pg.coords || {}).error ? "Try pinning again" : "Pin this place";
  $("#maplocate").title = (pg.coords || {}).error ? pg.coords.error : `Look up "${pg.description || ""}" in OpenStreetMap. Only the place text is sent.`;
  $("#mapempty").hidden = !!(max || pins.length);
  setMapView(MAPV.fit && MAPV.box ? MAPV.box : MAPV.world, true);
  const top = Object.entries(C).sort((a, b) => b[1].score - a[1].score).slice(0, 5);
  list.innerHTML = top.map(([iso, c]) => `<div class="mrow" data-iso="${iso}"><b>${esc((W.byIso[iso] || {}).name || iso)}</b>
      <span class="mbar"><i style="width:${Math.round(c.score * 100)}%"></i></span><span class="v">${Math.round(c.score * 100)}%</span>
      <small>${esc([...c.sources].join(" · "))}</small></div>`).join("") +
    (pins.length ? `<div class="mpins small muted">${pins.slice(0, 3).map((p) => `<span class="pinkey ${p.kind}"></span>${esc(p.label)}${streetLinks(p)}`).join("<br>")}</div>` : "");
  $$("#maplist .mrow").forEach((r) => {
    const p = $(`#worldmap path[data-iso="${r.dataset.iso}"]`);
    r.addEventListener("mouseenter", () => p && p.classList.add("hover")); r.addEventListener("mouseleave", () => p && p.classList.remove("hover"));
  });
  $("#mapworld").setAttribute("aria-pressed", !(MAPV.fit && MAPV.box)); $("#mapfit").setAttribute("aria-pressed", !!(MAPV.fit && MAPV.box));
}
function setMapView(to, instant) {
  const svg = $("#worldmap"), from = (svg.getAttribute("viewBox") || MAPV.world.join(" ")).split(" ").map(Number);
  cancelAnimationFrame(MAPV.raf);
  // pins keep the same on-screen size at any zoom
  const view = (vb) => { svg.setAttribute("viewBox", vb.map((n) => n.toFixed(2)).join(" "));
    $$("#worldmap .pin").forEach((g) => g.setAttribute("transform", `translate(${g.dataset.x},${g.dataset.y}) scale(${(vb[2] / 360).toFixed(4)})`)); };
  if (instant && !MOTION) { view(to); return; }
  const start = instant ? MAPV.world : from, t0 = performance.now(), dur = MOTION ? 1100 : 0;
  const step = (now) => {
    const p = dur ? Math.min(1, (now - t0) / dur) : 1, e = 1 - Math.pow(1 - p, 3);
    view(start.map((v, i) => v + (to[i] - v) * e));
    if (p < 1) MAPV.raf = requestAnimationFrame(step);
  };
  MAPV.raf = requestAnimationFrame(step);
}
$("#maplocate").addEventListener("click", async () => {
  const b = $("#maplocate"), run = RUN; b.disabled = true; b.textContent = "Locating…";
  try {
    const r = await api(runUrl("/visuals/locate"), { method: "POST" });
    if (run !== RUN) return;
    REPORT.visuals = r.visuals; REPORT.summary = r.summary; MAPV.fit = true;
    await renderMap(REPORT);
    if ((r.place_guess.coords || {}).error) b.title = r.place_guess.coords.error;
  } catch (e) { b.textContent = "Try pinning again"; b.title = e.message; }
  finally { b.disabled = false; }
});
$("#mapfit").addEventListener("click", () => { MAPV.fit = true; if (MAPV.box) setMapView(MAPV.box); $("#mapfit").setAttribute("aria-pressed", true); $("#mapworld").setAttribute("aria-pressed", false); });
$("#mapworld").addEventListener("click", () => { MAPV.fit = false; setMapView(MAPV.world); $("#mapworld").setAttribute("aria-pressed", true); $("#mapfit").setAttribute("aria-pressed", false); });

// ---------------------------------------------------------------- frame review: between Analyze and the results page
let RV_SEL = new Set();
const RV_MAX = 6;
function needsReview(rep) { const v = rep.visuals || {}; return (v.images || []).length > 0 && !v.analysis; }
function showReview(rep) {
  REPORT = rep;
  $("#lipcard video")?.pause();
  $("#home").hidden = true; $("#results").hidden = true; $("#review").hidden = false;
  $$(".run").forEach((r) => r.classList.toggle("active", r.dataset.id === RUN));
  const imgs = (rep.visuals || {}).images || [];
  const step = imgs.length <= RV_MAX ? 1 : (imgs.length - 1) / (RV_MAX - 1);
  RV_SEL = new Set(imgs.length <= RV_MAX ? imgs.map((x) => x.id) : [...Array(RV_MAX)].map((_, i) => imgs[Math.round(i * step)].id));
  const audio = !!(rep.input || {}).playback, head = (rep.summary || {}).headline;
  $("#rvsub").textContent = audio ? `Audio analysis is done${head ? ": " + head.replace(/[.\s]*$/, ".") : "."} Now pick the frames to geolocate from what they show.`
    : "Pick the images to geolocate from what they show.";
  $("#review .stepper li:first-child").textContent = audio ? "Audio analysed" : "Images uploaded";
  $("#rvstatus").textContent = ""; $("#rvprogress").hidden = true; $("#rvnote").value = "";
  $("#rvskip").disabled = false;
  drawReview();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function drawReview() {
  const imgs = (REPORT.visuals || {}).images || [], audio = !!(REPORT.input || {}).playback;
  RV_SEL = new Set([...RV_SEL].filter((id) => imgs.some((x) => x.id === id)));
  $("#rvgallery").innerHTML = imgs.length ? imgs.map((x) => `<figure class="rvframe ${RV_SEL.has(x.id) ? "sel" : ""}" data-id="${esc(x.id)}">
      <button class="pick" aria-pressed="${RV_SEL.has(x.id)}" aria-label="Select ${esc(x.id)}"><img src="${visImg(x.file)}" alt="${esc(x.original_name || x.id)}" loading="lazy"><span class="tick">${RV_SEL.has(x.id) ? "✓" : ""}</span></button>
      <figcaption class="cap"><b>${esc(x.id)}</b>${x.t != null && audio ? `<span class="t">${fmtT(x.t)}</span>` : ""}
        ${(x.exif || {}).gps ? '<span class="badge ok">GPS</span>' : ""}<a class="open" href="${visImg(x.file)}" target="_blank" rel="noopener">Full size</a></figcaption>
      <button class="rm" title="Remove this image" aria-label="Remove ${esc(x.id)}">✕</button></figure>`).join("")
    : '<p class="muted">No frames could be grabbed. Add screengrabs, or skip to the results.</p>';
  $$("#rvgallery .rvframe").forEach((f) => {
    $(".pick", f).addEventListener("click", () => {
      const id = f.dataset.id;
      if (RV_SEL.has(id)) RV_SEL.delete(id);
      else if (RV_SEL.size >= RV_MAX) { $("#rvstatus").className = "small err"; $("#rvstatus").textContent = `Up to ${RV_MAX} frames per analysis. Unselect one first.`; return; }
      else RV_SEL.add(id);
      $("#rvstatus").textContent = ""; drawReview();
    });
    $(".rm", f).addEventListener("click", async () => {
      try { const r = await api(runUrl("/visuals/" + encodeURIComponent(f.dataset.id)), { method: "DELETE" }); REPORT.visuals = r.visuals; if (r.summary) REPORT.summary = r.summary; drawReview(); }
      catch (e) { $("#rvstatus").className = "small err"; $("#rvstatus").textContent = e.message; }
    });
  });
  const claude = !CAPS || CAPS.providers[provider()].ready;
  $("#rvcount").textContent = `${RV_SEL.size} of ${imgs.length} selected · up to ${RV_MAX}`;
  $("#rvsummary").innerHTML = [
    ["Frames", RV_SEL.size ? `${RV_SEL.size} selected` : "None selected", "--acc"],
    ["Steps", "OCR reads the signs, then AI vision reads the clues and proposes a region", "--speech"],
    ["Time", "Usually 20–60 seconds", "--bird"],
  ].map(([k, v, c]) => `<li style="--dc:var(${c})"><span><span class="k">${k}</span>${esc(v)}</span></li>`).join("") +
    (claude ? "" : '<li style="--dc:var(--bad)"><span><span class="k">AI</span>Not available: configure the selected backend or choose another. You can still go to the results.</span></li>');
  $("#rvgo").disabled = !RV_SEL.size || !claude;
  $("#rvgo").textContent = RV_SEL.size ? `Analyse ${RV_SEL.size} frame${RV_SEL.size > 1 ? "s" : ""}` : "Select frames to analyse";
}
$("#rvrank").addEventListener("click", async e => {
  const btn = e.currentTarget, run = RUN;
  btn.disabled = true;
  $("#rvstatus").textContent = "Reading text and comparing frames locally…";
  try {
    const r = await api(runUrl("/visuals/rank"), {method:"POST"});
    if (RUN !== run) return;
    REPORT.visuals = r.visuals; REPORT.summary = r.summary;
    RV_SEL = new Set(r.selected); drawReview();
    $("#rvstatus").textContent = "Selected for sharpness, text, timing and variety. Review before sending.";
  } catch(err) { $("#rvstatus").textContent = err.message; }
  finally { btn.disabled = false; }
});
$("#rvall").addEventListener("click", () => { const imgs = (REPORT.visuals || {}).images || []; RV_SEL = new Set(imgs.slice(0, RV_MAX).map((x) => x.id)); drawReview(); });
$("#rvnone").addEventListener("click", () => { RV_SEL = new Set(); drawReview(); });
$("#rvup").addEventListener("change", async (e) => {
  const fs = [...e.target.files]; if (!fs.length) return;
  const fd = new FormData(); fs.forEach((f) => fd.append("files", f));
  $("#rvstatus").className = "small muted"; $("#rvstatus").textContent = `Uploading ${fs.length} image(s)…`;
  try {
    const before = new Set(((REPORT.visuals || {}).images || []).map((x) => x.id));
    const r = await api(runUrl("/visuals/upload"), { method: "POST", body: fd }); REPORT.visuals = r.visuals; if (r.summary) REPORT.summary = r.summary;
    r.visuals.images.filter((x) => !before.has(x.id)).forEach((x) => { if (RV_SEL.size < RV_MAX) RV_SEL.add(x.id); });
    $("#rvstatus").textContent = ""; drawReview();
  } catch (err) { $("#rvstatus").className = "small err"; $("#rvstatus").textContent = err.message; }
  e.target.value = "";
});
function finishToResults(tab) { RTAB = tab; render(REPORT); }
$("#rvskip").addEventListener("click", () => finishToResults((REPORT.input || {}).playback ? "audio" : "visuals"));
$("#rvgo").addEventListener("click", async () => {
  const go = $("#rvgo"); go.disabled = true; $("#rvskip").disabled = true;
  $("#rvstatus").className = "small muted"; $("#rvstatus").textContent = "Reading signs (OCR) and asking AI… usually 20–60 s"; $("#rvprogress").hidden = false;
  try {
    const r = await api(runUrl("/visuals/analyze"), { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ ids: [...RV_SEL], note: $("#rvnote").value }) });
    if (REPORT.claude && r.summary) REPORT.claude.stale = true;
  REPORT.visuals = r.visuals; if (r.summary) REPORT.summary = r.summary;
    if (r.result && r.result.status !== "ok") throw new Error(r.result.error || r.result.reason || r.result.status);
    $("#rvprogress").hidden = true; $("#rvskip").disabled = false;
    finishToResults("visuals");
  } catch (e) {
    $("#rvprogress").hidden = true; $("#rvskip").disabled = false; go.disabled = false;
    $("#rvstatus").className = "small err"; $("#rvstatus").textContent = "Visual analysis failed: " + e.message;
  }
});

loadCaps(); loadRuns(); updateSummary();

function renderTimeline(rep) {
  const card = $("#timelinecard"), d = rep.detectors || {}, s = rep.summary || {};
  const rows = s.timeline || [];
  const notices = [d.environment?.reason, d.environment?.error, d.speech?.diarization_error,
    d.speech?.place_error, d.speech?.translation?.error, rep.errors?.tracks, d.speech_retry?.error,
    d.bioacoustics?.location_filtered ? "BirdNET used candidate coordinates. Treat species as verification only." : ""].filter(Boolean);
  const tracks = Object.entries(rep.input?.tracks || {});
  card.hidden = !rows.length && !tracks.length && !notices.length;
  card.innerHTML = `<h2>Evidence timeline</h2><p class="small muted">${esc(s.note)}</p>
    ${notices.map(n => '<p class="small err">'+esc(n)+'</p>').join("")}
    ${tracks.map(([k,v]) => `<a class="btn tiny" href="${fileUrl(v)}">${esc(k)} WAV</a>`).join(" ")}
    ${d.speech_retry ? `<details><summary>Enhanced transcript · verify against original</summary>${esc(d.speech_retry.transcript)}</details>` : ""}
    <input id="eventfilter" type="search" placeholder="Filter by event, source or phrase" aria-label="Filter evidence">
    <div style="max-height:24rem;overflow:auto"><table><thead><tr><th>ID</th><th>Time</th><th>Source</th><th>Observation</th><th>Score</th></tr></thead>
    <tbody>${rows.map(r => `<tr><td>${esc(r.id)}</td><td>${r.start == null ? "–" : rep.input?.playback ? tsLink(r.start) : fmtT(r.start)}</td><td>${esc(r.source)}</td>
    <td>${esc([r.speaker,r.label,...(r.events || [])].filter(Boolean).join(" · "))}</td><td>${num(r.confidence)}</td></tr>`).join("")}</tbody></table></div>`;
  $("#eventfilter").oninput = e => $$("tbody tr", card).forEach(tr => tr.hidden = !tr.textContent.toLowerCase().includes(e.target.value.toLowerCase()));
}

player.addEventListener("play", () => $("#lipcard video")?.pause());

function renderLips(rep) {
  const card = $("#lipcard"), x = rep.detectors?.lipreading;
  $("video", card)?.pause();
  card.replaceChildren();
  card.hidden = !x;
  if (!x) return;
  card.innerHTML = `<h2>Visible speech · experimental</h2>`;
  if (x.status !== "ok") {
    card.insertAdjacentHTML("beforeend", `<p class="err">${esc(x.reason || x.error)}</p>`);
    return;
  }
  const rows = x.segments, offset = rep.source?.clip?.start_s || 0;
  const rejected = Object.entries(x.rejected_frames).map(([why,n]) => esc(why)+" ("+n+")");
  card.insertAdjacentHTML("beforeend", `
    <p class="small muted">${esc(x.model)} · ${esc(x.mode)} · ${esc(x.interpretation)}</p>
    <p class="small warnnote">${esc(x.note)}</p>
    ${rejected.length ? '<p class="small muted">Excluded face samples · '+rejected.join(" · ")+'</p>' : ""}`);
  if (!rows.length) {
    card.insertAdjacentHTML("beforeend", "<p>No usable mouth movement found. Try a clearer, front-facing shot.</p>");
    return;
  }
  const tracks = [...new Set(rows.map(r => r.track))];
  card.insertAdjacentHTML("beforeend", `
    <div class="row">
      <select id="liptrack" aria-label="Face track"><option value="">All tracks</option>
        ${tracks.map(t => `<option>${esc(t)}</option>`).join("")}</select>
      <select id="liprate" aria-label="Replay speed"><option value="0.5">Half speed</option><option value="1">Normal speed</option></select>
      <span class="small muted">Select a time to replay the original video.</span>
    </div>
    <div class="lipreview"><video playsinline controls preload="metadata" src="${runUrl('/lip-video')}"></video>
      <canvas width="320" height="240" aria-label="Mouth detail"></canvas></div>
    <p id="liperror" class="small err" hidden>Browser playback unavailable. Check the original video at the indicated times.</p>
    <div id="liprows"></div>`);
  const video = $("video", card), canvas = $("canvas", card), ctx = canvas.getContext("2d");
  let selected, stop = false;
  function draw() {
    const time = video.currentTime - offset;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!selected || time < selected.start - .04 || time > selected.end || video.readyState < 2) return;
    const [,x,y,size] = selected.path.reduce((a,b) => Math.abs(a[0]-time) < Math.abs(b[0]-time) ? a : b);
    const w = video.videoWidth, h = video.videoHeight, side = Math.max(w,h), span = size*side*1.7;
    ctx.drawImage(video, x*side-(side-w)/2-span/2, y*side-(side-h)/2-span*.375, span, span*.75, 0,0,320,240);
  }
  function tick() {
    if (!video.isConnected || video.paused) return;
    if (stop && video.currentTime >= offset + selected.end) {
      stop = false;
      video.pause();
      return;
    }
    draw();
    requestAnimationFrame(tick);
  }
  video.onplay = () => { player.pause(); tick(); };
  video.onseeked = draw;
  video.onerror = () => { $("#liperror",card).hidden = false; };
  $("#liprate").onchange = e => { video.playbackRate = Number(e.target.value); };
  function list() {
    video.pause();
    stop = false;
    const track = $("#liptrack").value;
    const visible = rows.filter(r => !track || r.track === track);
    selected = visible[0];
    draw();
    $("#liprows").innerHTML = visible.map((r,i) => `
      <article><button class="btn tiny" data-segment="${i}">▶ ${fmtT(r.start)} – ${fmtT(r.end)}</button>
        <b>${esc(r.track)}</b> · ${esc(r.comparison)}
        ${r.word_overlap != null ? " · "+Math.round(100*r.word_overlap)+"% word overlap" : ""}
        <p><b>Visual guess</b> · ${esc(r.text || "No readable speech")}</p>
        ${r.audio ? "<p>Overlapping audio · "+esc(r.audio)+"</p>" : ""}
        ${r.assisted ? "<p>With audio hints · "+esc(r.assisted)+"</p>" : ""}
        ${r.possible_places?.length ? "<p>Unverified place guesses · "+esc(r.possible_places.join(", "))+"</p>" : ""}
        ${r.sync_hint ? '<p class="small muted">Estimated audio lag · '+esc(r.sync_hint.audio_lag_ms)+' ms</p>' : ""}
      </article>`).join("");
    $$("[data-segment]",card).forEach(b => b.onclick = () => {
      selected = visible[Number(b.dataset.segment)];
      stop = true;
      video.currentTime = offset + selected.start;
      video.playbackRate = Number($("#liprate").value);
      video.play().catch(err => { if (err.name !== "AbortError") $("#liperror",card).hidden = false; });
    });
  }
  $("#liptrack").onchange = list;
  list();
}
