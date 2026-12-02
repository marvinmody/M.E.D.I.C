// MEDIC operator dashboard. Plain JS, talks to the Flask JSON API.
"use strict";

const SEVERITIES = ["high", "moderate", "low", "uncertain"];
const SEV_COLORS = { high: "#c62d26", moderate: "#e2701a", low: "#3f7f55", uncertain: "#8b9096" };
const REVIEW_LABELS = {
  unreviewed: "Not reviewed", needs_review: "Needs review", confirmed: "Confirmed", dismissed: "Dismissed",
};
const HOME = [40.7449, -74.0256]; // Stevens campus

const state = {
  inspections: [],
  currentId: null,
  inspection: null,
  summary: null,
  hazards: [],
  images: [],
  selected: null,        // {type: "hazard"|"frame", id}
  mission: null,
  pollTimer: null,
  apiKey: sessionStorage.getItem("medicApiKey") || "",
  map: null,
  layers: {},
  fitted: null,          // "<inspection id>:<points>" the map was last fitted to
};

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------ helpers

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

async function api(path, { method = "GET", json, body } = {}) {
  const headers = {};
  if (method !== "GET" && state.apiKey) headers["X-API-Key"] = state.apiKey;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  const res = await fetch(path, { method, headers, body });
  let data = null;
  try { data = await res.json(); } catch (_) { /* not json */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `${res.status} ${res.statusText}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

let toastTimer = null;
function toast(message, { error = false, action = null } = {}) {
  const el = $("toast");
  el.className = "toast" + (error ? " error" : "");
  el.innerHTML = `<span>${esc(message)}</span>`;
  if (action) {
    const btn = document.createElement("button");
    btn.textContent = action.label;
    btn.onclick = () => { el.hidden = true; action.run(); };
    el.appendChild(btn);
  }
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, action ? 7000 : 4000);
}

function sqlTime(text) {
  // SQLite CURRENT_TIMESTAMP is UTC without a zone
  if (!text) return null;
  const d = new Date(text.replace(" ", "T") + (text.includes("T") ? "" : "Z"));
  return isNaN(d) ? null : d;
}

function fmtDate(text) {
  const d = sqlTime(text);
  return d ? d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "";
}

function fmtSize(m) {
  if (m === null || m === undefined) return "not measured";
  return m < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(2)} m`;
}

function titleCase(s) { return s ? s[0].toUpperCase() + s.slice(1) : ""; }

function hazardName(h) { return `${titleCase(h.category)} #${h.id}`; }

function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }

// -------------------------------------------------------------- data

async function loadHealth() {
  try {
    const h = await api("/health");
    const d = h.detector || {};
    $("detector").textContent = `Detector: ${d.name || "unknown"}${d.version ? " " + d.version : ""}`;
    $("key-field").hidden = !h.auth_required;
    $("api-key").value = state.apiKey;
  } catch (err) {
    $("detector").textContent = "Backend not reachable";
  }
}

async function loadInspections() {
  state.inspections = await api("/inspections");
  renderInspectionList();
  $("empty").hidden = state.inspections.length > 0;
  if (!state.inspections.length) $("inspection").hidden = true;
}

async function loadInspection(id, { quiet = false } = {}) {
  const [inspection, report, images] = await Promise.all([
    api(`/inspections/${id}`),
    api(`/inspections/${id}/report?format=json`),
    api(`/inspections/${id}/images`),
  ]);
  if (id !== state.currentId) return; // user moved on while this was loading
  state.inspection = inspection;
  state.summary = report.summary;
  state.hazards = report.hazards;
  state.images = images;
  if (state.selected && !selectedItem()) state.selected = null;
  renderInspection();
  if (!quiet) $("inspection").hidden = false;
}

function selectedItem() {
  if (!state.selected) return null;
  const list = state.selected.type === "hazard" ? state.hazards : state.images;
  return list.find((x) => x.id === state.selected.id) || null;
}

async function selectInspection(id) {
  stopPolling();
  state.currentId = id;
  state.selected = null;
  state.mission = null;
  if (location.hash !== `#/inspection/${id}`) history.replaceState(null, "", `#/inspection/${id}`);
  renderInspectionList();
  $("empty").hidden = true;
  $("inspection").hidden = false;
  try {
    await loadInspection(id);
  } catch (err) {
    toast(err.status === 404 ? "That inspection no longer exists." : err.message, { error: true });
    return;
  }
  // a demo mission may still be flying for this inspection (e.g. after a reload)
  try {
    const m = await api(`/missions/${id}`);
    if (!["complete", "failed"].includes(m.state)) { state.mission = m; startPolling(); }
  } catch (_) { /* no mission for this inspection */ }
  renderMission();
}

// ------------------------------------------------------------ polling

function startPolling() {
  stopPolling();
  state.pollTimer = setInterval(pollMission, 1000);
}

function stopPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = null;
}

async function pollMission() {
  const id = state.currentId;
  try {
    state.mission = await api(`/missions/${id}`);
    await loadInspection(id, { quiet: true });
    renderMission();
    if (["complete", "failed"].includes(state.mission.state)) {
      stopPolling();
      await loadInspections();
      if (state.mission.state === "failed") {
        toast(`Demo mission stopped: ${state.mission.error}`, { error: true });
      } else {
        const g = state.mission.geolocation || {};
        toast(`Mission complete. ${plural(state.hazards.length, "hazard")} recorded` +
              (g.mean_error_m != null ? `, mean position error ${g.mean_error_m} m against the simulator.` : "."));
      }
    } else {
      await loadInspections();
    }
  } catch (err) {
    stopPolling();
  }
}

// ---------------------------------------------------------- rendering

function renderInspectionList() {
  const ul = $("inspection-list");
  ul.innerHTML = "";
  for (const insp of state.inspections) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-current", String(insp.id === state.currentId));
    const live = state.mission && state.mission.inspection_id === insp.id &&
                 !["complete", "failed"].includes(state.mission.state);
    btn.innerHTML = `<span class="loc">${esc(insp.location)}</span>
      <span class="sub">${esc(fmtDate(insp.inspected_at))}, ${plural(insp.hazard_count, "hazard")}${live ? ", flying now" : ""}</span>`;
    btn.onclick = () => selectInspection(insp.id);
    li.appendChild(btn);
    ul.appendChild(li);
  }
}

function renderInspection() {
  const insp = state.inspection;
  const s = state.summary;
  $("insp-title").innerHTML = `${esc(insp.location)}<span class="status ${esc(insp.status)}">${esc(insp.status.replace("_", " "))}</span>`;
  const meta = [`Started ${fmtDate(insp.inspected_at)}`];
  if (insp.notes) meta.push(insp.notes);
  $("insp-meta").textContent = meta.join(". ");

  const parts = SEVERITIES.filter((k) => s.by_severity[k]).map((k) => `${s.by_severity[k]} ${k}`);
  let sentence = s.hazards
    ? `${plural(s.hazards, "hazard")} found` + (s.route_length_m ? ` along about ${Math.round(s.route_length_m)} m of road` : "") +
      `: ${parts.join(", ")}.`
    : (s.frames ? "No hazards found in the frames so far." : "No frames yet. Upload road photos below.");
  if (s.needs_review) sentence += ` ${s.needs_review} need${s.needs_review === 1 ? "s" : ""} a second look.`;
  $("insp-sentence").textContent = sentence;

  const bar = $("sev-bar");
  bar.innerHTML = "";
  bar.hidden = !s.hazards;
  bar.setAttribute("aria-label", `Severity split: ${parts.join(", ")}`);
  for (const k of SEVERITIES) {
    if (!s.by_severity[k]) continue;
    const seg = document.createElement("span");
    seg.className = k;
    seg.style.flex = String(s.by_severity[k]);
    seg.title = `${s.by_severity[k]} ${k}`;
    bar.appendChild(seg);
  }

  const id = insp.id;
  $("report-link").href = `/inspections/${id}/report`;
  $("geojson-link").href = `/inspections/${id}/export.geojson`;
  $("kml-link").href = `/inspections/${id}/export.kml`;

  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
}

function renderMission() {
  const m = state.mission;
  const box = $("mission");
  if (!m || m.inspection_id !== state.currentId || m.state === "complete") { box.hidden = true; return; }
  box.hidden = false;
  const total = m.frames_total || 0;
  const label = {
    queued: "Starting demo mission",
    preparing: "Generating the road and flight path",
    flying: `Flying demo mission: frame ${m.frames_done} of ${total}`,
    failed: `Demo mission stopped: ${m.error || "unknown error"}`,
  }[m.state] || m.state;
  $("mission-label").textContent = label;
  $("mission-fill").style.width = total ? `${(100 * m.frames_done) / total}%` : "4%";
}

// map ------------------------------------------------------------------

function initMap() {
  const el = $("map");
  if (!window.L) {
    el.innerHTML = '<p class="map-offline">The map needs an internet connection to load. ' +
                   "The hazard list and frames below still work.</p>";
    return;
  }
  state.map = L.map(el, { zoomControl: true }).setView(HOME, 17);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 21, maxNativeZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(state.map);
  state.layers.route = L.layerGroup().addTo(state.map);
  state.layers.hazards = L.layerGroup().addTo(state.map);
}

function framePositions() {
  return state.images
    .filter((i) => i.latitude != null && i.longitude != null)
    .sort((a, b) => (a.captured_at || 0) - (b.captured_at || 0));
}

function renderMap() {
  if (!state.map) return;
  // the map may have been created while its section was hidden, so let
  // Leaflet re-measure the container before fitting anything
  state.map.invalidateSize();
  const { route, hazards } = state.layers;
  route.clearLayers();
  hazards.clearLayers();

  const frames = framePositions();
  const path = frames.map((i) => [i.latitude, i.longitude]);
  if (path.length > 1) {
    // dark casing with a dashed paint line on top, like a road center line
    L.polyline(path, { color: "#23272b", weight: 7, opacity: 0.55 }).addTo(route);
    L.polyline(path, { color: "#f2c230", weight: 3, dashArray: "10 8" }).addTo(route);
  }
  frames.forEach((img) => {
    const selected = state.selected && state.selected.type === "frame" && state.selected.id === img.id;
    L.circleMarker([img.latitude, img.longitude], {
      radius: selected ? 6 : 3.5, color: "#23272b", weight: 1.5, fillColor: "#ffffff", fillOpacity: 1,
    }).bindTooltip(`Frame ${state.images.indexOf(img) + 1}`).on("click", () => select("frame", img.id)).addTo(route);
  });

  const located = state.hazards.filter((h) => h.latitude != null && h.longitude != null);
  for (const h of located) {
    const selected = state.selected && state.selected.type === "hazard" && state.selected.id === h.id;
    const size = Math.min(1.5, h.length_m || 0.3);
    if (selected) {
      L.circleMarker([h.latitude, h.longitude], { radius: 15 + size * 4, color: "#f2c230", weight: 4, fill: false })
        .addTo(hazards);
    }
    L.circleMarker([h.latitude, h.longitude], {
      radius: 6 + size * 4, color: "#1d2226", weight: 1.5,
      fillColor: SEV_COLORS[h.severity] || SEV_COLORS.uncertain, fillOpacity: 0.95,
    }).bindTooltip(`${hazardName(h)}, ${h.severity}`).on("click", () => select("hazard", h.id)).addTo(hazards);
  }

  const points = path.concat(located.map((h) => [h.latitude, h.longitude]));
  const key = `${state.currentId}:${points.length}`;
  if (points.length && state.fitted !== key) {
    state.map.fitBounds(L.latLngBounds(points).pad(0.1), { maxZoom: 20, animate: false });
    state.fitted = key;
  } else if (!points.length && state.fitted !== key) {
    state.map.setView(HOME, 17);
    state.fitted = key;
  }
}

// frames ---------------------------------------------------------------

function frameFlags(img) {
  if (img.skipped_reason) return `skipped: ${img.skipped_reason}`;
  const flags = [];
  if (img.location_quality === "unavailable") flags.push("no GPS");
  else if (img.location_quality === "stale") flags.push("stale GPS");
  else if (img.location_quality === "approximate") flags.push("rough GPS");
  flags.unshift(plural(img.defect_count, "defect"));
  return flags.join(", ");
}

function renderFrames() {
  const strip = $("filmstrip");
  $("frame-count").textContent = state.images.length ? `(${state.images.length})` : "";
  if (!state.images.length) {
    strip.innerHTML = '<p class="none">No frames yet.</p>';
    return;
  }
  // keep existing thumbnails so they don't flicker while a mission is running
  const existing = new Map([...strip.querySelectorAll(".frame")].map((el) => [Number(el.dataset.id), el]));
  strip.querySelectorAll(".none").forEach((el) => el.remove());
  state.images.forEach((img, index) => {
    let el = existing.get(img.id);
    if (!el) {
      el = document.createElement("button");
      el.type = "button";
      el.className = "frame";
      el.dataset.id = img.id;
      el.innerHTML = `<img alt="" loading="lazy" src="/images/${img.id}/file?variant=annotated&width=360"><span class="cap"></span>`;
      el.onclick = () => select("frame", img.id);
      strip.appendChild(el);
    }
    el.classList.toggle("skipped", Boolean(img.skipped_reason));
    el.setAttribute("aria-pressed", String(state.selected?.type === "frame" && state.selected.id === img.id));
    el.querySelector("img").alt = `Frame ${index + 1}`;
    el.querySelector(".cap").innerHTML = `<b>Frame ${index + 1}</b><br>${esc(frameFlags(img))}`;
    existing.delete(img.id);
  });
  existing.forEach((el) => el.remove());
}

// hazards --------------------------------------------------------------

function renderHazards() {
  const body = $("hazard-rows");
  $("hazard-count").textContent = state.hazards.length ? `(${state.hazards.length})` : "";
  body.innerHTML = "";
  if (!state.hazards.length) {
    body.innerHTML = '<tr class="empty-row"><td colspan="8">Nothing to repair yet. Hazards appear here, worst first, as frames are analyzed.</td></tr>';
    return;
  }
  for (const h of state.hazards) {
    const tr = document.createElement("tr");
    tr.setAttribute("aria-selected", String(state.selected?.type === "hazard" && state.selected.id === h.id));
    const location = h.latitude == null ? '<span class="flag">none</span>'
      : (h.location_quality && h.location_quality !== "good" ? `<span class="flag">${esc(h.location_quality)}</span>` : "good");
    tr.innerHTML = `
      <td><b>${esc(hazardName(h))}</b></td>
      <td><span class="chip ${esc(h.severity)}">${esc(h.severity)}</span></td>
      <td>${esc(fmtSize(h.length_m))}</td>
      <td>${h.confidence != null ? h.confidence.toFixed(2) : "manual"}</td>
      <td>${h.observations || 1}&times;</td>
      <td>${location}</td>
      <td>${h.review_status === "needs_review" ? '<span class="flag">Needs review</span>' : esc(REVIEW_LABELS[h.review_status] || h.review_status)}</td>
      <td class="actions"></td>`;
    const actions = tr.querySelector(".actions");
    if (h.review_status !== "confirmed") actions.appendChild(actionButton("Confirm", () => review(h, "confirmed")));
    actions.appendChild(actionButton("Dismiss", () => review(h, "dismissed")));
    tr.onclick = (e) => { if (!e.target.closest("button")) select("hazard", h.id); };
    body.appendChild(tr);
  }
}

function actionButton(label, run) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "btn btn-small";
  b.textContent = label;
  b.onclick = (e) => { e.stopPropagation(); run(); };
  return b;
}

async function review(h, status) {
  const previous = h.review_status;
  try {
    await api(`/hazards/${h.id}`, { method: "PATCH", json: { review_status: status } });
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar to review hazards." : err.message, { error: true });
    return;
  }
  await refresh();
  toast(`${hazardName(h)} ${status === "dismissed" ? "dismissed" : "confirmed"}.`, {
    action: { label: "Undo", run: async () => {
      await api(`/hazards/${h.id}`, { method: "PATCH", json: { review_status: previous } });
      await refresh();
    } },
  });
}

async function regrade(h, severity) {
  try {
    await api(`/hazards/${h.id}`, { method: "PATCH", json: { severity } });
    await refresh();
    toast(`${hazardName(h)} set to ${severity}.`);
  } catch (err) {
    toast(err.message, { error: true });
  }
}

async function refresh() {
  await Promise.all([loadInspection(state.currentId, { quiet: true }), loadInspections()]);
}

// detail panel ---------------------------------------------------------

function select(type, id) {
  state.selected = { type, id };
  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
}

function renderDetail() {
  const panel = $("detail");
  const item = selectedItem();
  if (!item) {
    panel.innerHTML = `<h3>Nothing selected</h3>
      <p class="muted">Pick a hazard on the map or in the repair list to see a close-up, its size and where it is.
      Pick a frame to see what the camera saw and how the system judged it.</p>
      <p class="muted">Map key: <span class="chip high">high</span> <span class="chip moderate">moderate</span>
      <span class="chip low">low</span> <span class="chip uncertain">uncertain</span></p>`;
    return;
  }
  if (state.selected.type === "hazard") renderHazardDetail(panel, item);
  else renderFrameDetail(panel, item);
}

function renderHazardDetail(panel, h) {
  const loc = h.latitude == null ? '<span class="flag">No usable position</span>'
    : `${h.latitude.toFixed(6)}, ${h.longitude.toFixed(6)}` +
      (h.location_quality && h.location_quality !== "good" ? ` <span class="flag">(${esc(h.location_quality)})</span>` : "");
  panel.innerHTML = `
    ${h.image_id ? `<img src="/hazards/${h.id}/crop.jpg?v=${h.image_id}" alt="Close-up of ${esc(hazardName(h))}">` : ""}
    <h3>${esc(hazardName(h))} <span class="chip ${esc(h.severity)}">${esc(h.severity)}</span></h3>
    ${h.severity_reason ? `<p class="muted">${esc(h.severity_reason)}</p>` : ""}
    <dl>
      <dt>Size</dt><dd>${esc(fmtSize(h.length_m))}${h.area_m2 ? `, ${h.area_m2.toFixed(2)} m&sup2;` : ""}</dd>
      <dt>Confidence</dt><dd>${h.confidence != null ? h.confidence.toFixed(2) : "entered by hand"}</dd>
      <dt>Seen</dt><dd>${plural(h.observations || 1, "time")}</dd>
      <dt>Position</dt><dd>${loc}</dd>
      <dt>Review</dt><dd>${esc(REVIEW_LABELS[h.review_status] || h.review_status)}</dd>
      <dt>Source</dt><dd>${esc(h.model || h.source)}</dd>
    </dl>
    <div class="actions"></div>`;
  const actions = panel.querySelector(".actions");
  if (h.review_status !== "confirmed") actions.appendChild(actionButton("Confirm", () => review(h, "confirmed")));
  actions.appendChild(actionButton("Dismiss", () => review(h, "dismissed")));
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", "Change severity");
  sel.innerHTML = `<option value="">Change severity</option>` +
    ["low", "moderate", "high"].map((s) => `<option value="${s}">${s}</option>`).join("");
  sel.onchange = () => sel.value && regrade(h, sel.value);
  actions.appendChild(sel);
  if (h.image_id) {
    actions.appendChild(actionButton("View frame", () => select("frame", h.image_id)));
    const how = document.createElement("a");
    how.className = "btn btn-small btn-ink";
    how.href = `/frames/${h.image_id}`;
    how.textContent = "See how it was found";
    actions.appendChild(how);
  }
}

function renderFrameDetail(panel, img) {
  const index = state.images.indexOf(img) + 1;
  const q = img.quality || {};
  const pos = img.latitude == null ? '<span class="flag">No GPS fix</span>'
    : `${img.latitude.toFixed(6)}, ${img.longitude.toFixed(6)}`;
  const gpsNote = img.location_quality === "stale"
    ? ` <span class="flag">(telemetry ${Math.round(img.telemetry_delta_ms)} ms off)</span>` : "";
  const when = img.captured_at ? new Date(img.captured_at * 1000).toLocaleTimeString() : "not recorded";
  panel.innerHTML = `
    <img class="frame-img" src="/images/${img.id}/file?variant=annotated" alt="Annotated frame ${index}" title="Open full size">
    <h3>Frame ${index}</h3>
    ${img.skipped_reason ? `<p class="flag">Not analyzed: the frame is ${esc(img.skipped_reason)}. It is kept as a record.</p>` : ""}
    <dl>
      <dt>Captured</dt><dd>${esc(when)}</dd>
      <dt>Aircraft</dt><dd>${pos}${gpsNote}</dd>
      <dt>Altitude</dt><dd>${img.altitude_m != null ? img.altitude_m.toFixed(1) + " m" : "unknown"}</dd>
      <dt>Defects</dt><dd>${img.defect_count}</dd>
      <dt>Image</dt><dd>${img.width} &times; ${img.height}, sharpness ${q.sharpness ?? "?"}, brightness ${q.brightness ?? "?"}</dd>
      <dt>Processing</dt><dd>${img.processing_ms != null ? Math.round(img.processing_ms) + " ms" : "skipped"} with ${esc(img.detector || "")}</dd>
      <dt>File</dt><dd>${esc(img.original_name || "")}, SHA-256 ${esc((img.sha256 || "").slice(0, 12))}</dd>
    </dl>
    <div class="actions">
      <a class="btn btn-small btn-ink" href="/frames/${img.id}">See how it was processed</a>
      <a class="btn btn-small" href="/images/${img.id}/file?variant=original" target="_blank" rel="noopener">Original</a>
    </div>`;
  panel.querySelector(".frame-img").onclick = () =>
    window.open(`/images/${img.id}/file?variant=annotated`, "_blank", "noopener");
}

// ------------------------------------------------------------ actions

async function startDemo() {
  const btn = $("demo-btn");
  btn.disabled = true;
  try {
    const m = await api("/missions/demo", { method: "POST", json: {} });
    await loadInspections();
    await selectInspection(m.inspection_id);
    state.mission = m;
    renderMission();
    startPolling();
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar to start a mission." : err.message, { error: true });
  } finally {
    btn.disabled = false;
  }
}

async function createInspection(e) {
  e.preventDefault();
  const input = $("new-location");
  try {
    const insp = await api("/inspections", { method: "POST", json: { location: input.value } });
    input.value = "";
    await loadInspections();
    await selectInspection(insp.id);
    toast("Inspection created. Add road photos below.");
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar first." : err.message, { error: true });
  }
}

function chosenFiles() { return [...$("files").files]; }

function updateDropText() {
  const files = chosenFiles();
  $("drop-text").textContent = files.length
    ? `${plural(files.length, "photo")} ready: ${files.map((f) => f.name).slice(0, 3).join(", ")}${files.length > 3 ? ", ..." : ""}`
    : "Drop JPEG or PNG frames here, or choose files";
  $("upload-btn").disabled = !files.length;
}

async function uploadFiles(e) {
  e.preventDefault();
  const files = chosenFiles();
  if (!files.length || !state.currentId) return;
  const form = $("upload-form");
  const gps = {};
  for (const name of ["latitude", "longitude", "altitude_m", "heading_deg", "tilt_deg"]) {
    const v = form.elements[name].value.trim();
    if (v) gps[name] = v;
  }
  $("upload-btn").disabled = true;
  let done = 0, defects = 0;
  const failures = [];
  for (const file of files) {
    $("upload-status").textContent = `Analyzing ${done + 1} of ${files.length}...`;
    const body = new FormData();
    body.append("image", file);
    body.append("captured_at", String(file.lastModified / 1000));
    for (const [k, v] of Object.entries(gps)) body.append(k, v);
    try {
      const result = await api(`/inspections/${state.currentId}/images`, { method: "POST", body });
      defects += result.hazards.length;
    } catch (err) {
      failures.push(`${file.name}: ${err.message}`);
    }
    done += 1;
  }
  $("upload-status").textContent = "";
  $("files").value = "";
  updateDropText();
  await refresh();
  if (failures.length) toast(`${failures.length} upload(s) failed. ${failures[0]}`, { error: true });
  else toast(`Analyzed ${plural(files.length, "photo")}, ${plural(defects, "defect")} found.`);
}

function wireDropZone() {
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) {
      $("files").files = e.dataTransfer.files;
      updateDropText();
    }
  });
  $("files").addEventListener("change", updateDropText);
}

// --------------------------------------------------------------- start

async function init() {
  initMap();
  wireDropZone();
  $("demo-btn").onclick = startDemo;
  $("new-form").onsubmit = createInspection;
  $("upload-form").onsubmit = uploadFiles;
  $("api-key").onchange = (e) => {
    state.apiKey = e.target.value.trim();
    sessionStorage.setItem("medicApiKey", state.apiKey);
  };
  window.addEventListener("hashchange", () => {
    const m = location.hash.match(/^#\/inspection\/(\d+)/);
    if (m && Number(m[1]) !== state.currentId) selectInspection(Number(m[1]));
  });

  await loadHealth();
  try {
    await loadInspections();
  } catch (err) {
    toast(`Could not load inspections: ${err.message}`, { error: true });
    return;
  }
  const m = location.hash.match(/^#\/inspection\/(\d+)/);
  const wanted = m ? Number(m[1]) : null;
  const first = state.inspections.find((i) => i.id === wanted) || state.inspections[0];
  if (first) await selectInspection(first.id);
}

init();
