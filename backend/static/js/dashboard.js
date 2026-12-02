// MEDIC operator dashboard. Plain JS, talks to the Flask JSON API.
// Severity shapes and colors come from severity.js (SEVERITY).
"use strict";

const REVIEW_LABELS = {
  unreviewed: "Not reviewed", needs_review: "Needs a second look", confirmed: "Confirmed", dismissed: "Dismissed",
};
const POSITION_LABELS = { good: "GPS good", approximate: "Rough GPS", stale: "Stale GPS", unavailable: "No GPS" };
const HOME = [40.7449, -74.0256]; // Stevens campus

const state = {
  inspections: [],
  currentId: null,
  inspection: null,
  summary: null,
  hazards: [],
  images: [],
  selected: null,        // {type: "hazard"|"frame", id}
  autoSelected: null,    // inspection id the worst hazard was preselected for
  mission: null,
  pollTimer: null,
  apiKey: sessionStorage.getItem("medicApiKey") || "",
  map: null,
  layers: {},
  fitted: null,          // "<inspection id>:<points>" the map was last fitted to
  remote: null,          // URL of the remote database, if one is set up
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

function fmtConfidence(c) { return c == null ? "manual" : `${Math.round(c * 100)}%`; }

function titleCase(s) { return s ? s[0].toUpperCase() + s.slice(1) : ""; }

function hazardName(h) { return `${titleCase(h.category)} #${h.id}`; }

function plural(n, word, many) { return `${n} ${n === 1 ? word : (many || word + "s")}`; }

function isLive(m) { return m && !["complete", "failed"].includes(m.state); }

// -------------------------------------------------------------- data

async function loadHealth() {
  try {
    const h = await api("/health");
    const label = (d) => `<b>${esc(d.name === "yolo" ? d.version : (d.name || "unknown"))}</b>`;
    const d = h.detector || {};
    const demo = h.demo_detector || d;
    $("detector").innerHTML = demo.name === d.name && demo.version === d.version
      ? `Detector ${label(d)}`
      : `Photos analyzed with ${label(d)}, demo flight with ${label(demo)}`;
    $("key-field").hidden = !h.auth_required;
    $("api-key").value = state.apiKey;
  } catch (err) {
    $("detector").textContent = "Server not reachable";
  }
}

function remoteState(sync) {
  // one short phrase for the connection to the remote database (JA-11)
  if (!sync.remote) return "Not set up";
  const last = sync.last_push;
  if (last && (last.error || (last.images && last.images.error))) return '<span class="flag">Not reachable</span>';
  const waiting = sync.pending + sync.images_pending;
  if (waiting) return `${waiting} waiting to upload`;
  return last ? "Up to date" : "Connected";
}

async function loadStats() {
  try {
    const [s, sync] = await Promise.all([api("/stats"), api("/sync/status")]);
    state.remote = sync.remote || null;
    const reviewed = s.hazards.by_review_status.confirmed + s.hazards.by_review_status.dismissed;
    const rows = [
      ["Photos", esc(s.images.total)],
      ["Hazards", esc(s.hazards.total)],
      ["Reviewed", esc(`${reviewed} of ${s.hazards.total}`)],
      ["Training labels", esc(s.training_labels.confirmed_sightings)],
      ["Remote database", remoteState(sync)],
    ];
    if (sync.transmission_s) {
      rows.push(["Upload time", esc(`${sync.transmission_s.mean} s average, ${sync.transmission_s.max} s longest`)]);
    }
    $("db-stats").innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
  } catch (_) { /* the panel is optional */ }
}

async function loadInspections() {
  state.inspections = await api("/inspections");
  loadStats();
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
  // open on the worst hazard so the detail panel has something to show
  if (!state.selected && state.autoSelected !== id && state.hazards.length && !isLive(state.mission)) {
    state.selected = { type: "hazard", id: state.hazards[0].id };
    state.autoSelected = id;
  }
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
  // a demo mission may still be flying for this inspection (e.g. after a reload).
  // A finished inspection can't have one, so there is nothing to ask for.
  const listed = state.inspections.find((i) => i.id === id);
  if (!listed || listed.status !== "complete") {
    try {
      const m = await api(`/missions/${id}`);
      if (isLive(m)) state.mission = m;
    } catch (_) { /* no mission for this inspection */ }
  }
  try {
    await loadInspection(id);
  } catch (err) {
    toast(err.status === 404 ? "That inspection no longer exists." : err.message, { error: true });
    return;
  }
  if (isLive(state.mission)) startPolling();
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
    await loadInspections();
    if (!isLive(state.mission)) {
      stopPolling();
      if (state.mission.state === "failed") {
        toast(`Demo mission stopped: ${state.mission.error}`, { error: true });
      } else {
        const g = state.mission.geolocation || {};
        toast(`Mission complete. ${plural(state.hazards.length, "hazard")} recorded` +
              (g.mean_error_m != null ? `, placed within ${g.mean_error_m} m of their true position on average.` : "."));
        if (!state.selected && state.hazards.length) select("hazard", state.hazards[0].id);
      }
    }
  } catch (err) {
    stopPolling();
  }
}

// ---------------------------------------------------------- rendering

function renderInspectionList() {
  const ul = $("inspection-list");
  ul.innerHTML = "";
  if (!state.inspections.length) {
    ul.innerHTML = '<li class="none">None yet.</li>';
    return;
  }
  for (const insp of state.inspections) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-current", String(insp.id === state.currentId));
    const live = state.mission && state.mission.inspection_id === insp.id && isLive(state.mission);
    const sub = live ? '<span class="live">Flying now</span>'
      : `${esc(fmtDate(insp.inspected_at))}, ${plural(insp.image_count || 0, "photo")}`;
    const tally = insp.high_count
      ? `${SEVERITY.glyph("high", { size: 13 })}${insp.high_count}<span class="sr-only"> high severity</span>`
      : "";
    btn.innerHTML = `<span class="loc">${esc(insp.location)}</span>
      <span class="tally" title="${plural(insp.hazard_count, "hazard")}${insp.high_count ? `, ${insp.high_count} high severity` : ""}">${tally}</span>
      <span class="sub">${sub}, ${plural(insp.hazard_count, "hazard")}</span>`;
    btn.onclick = () => selectInspection(insp.id);
    li.appendChild(btn);
    ul.appendChild(li);
  }
}

function renderInspection() {
  const insp = state.inspection;
  const s = state.summary;
  $("insp-title").innerHTML = `<span>${esc(insp.location)}</span><span class="status ${esc(insp.status)}">${esc(titleCase(insp.status.replace("_", " ")))}</span>`;
  const meta = [`Started ${fmtDate(insp.inspected_at)}`];
  if (insp.notes) meta.push(insp.notes);
  $("insp-meta").textContent = meta.join(". ").replace(/\.\./g, ".");

  const parts = SEVERITY.order.filter((k) => s.by_severity[k]).map((k) => `${s.by_severity[k]} ${k}`);
  let sentence;
  if (s.hazards) {
    sentence = `${plural(s.hazards, "hazard")} found` +
      (s.route_length_m ? ` along about ${Math.round(s.route_length_m)} m of road` : "") + `: ${parts.join(", ")}.`;
    if (s.needs_review) sentence += ` ${s.needs_review} need${s.needs_review === 1 ? "s" : ""} a second look from a person.`;
  } else {
    sentence = s.frames ? "No hazards found in the photos so far." : "No photos yet. Add road photos at the bottom of the page.";
  }
  $("insp-sentence").textContent = sentence;

  const id = insp.id;
  $("report-link").href = `/inspections/${id}/report`;
  $("geojson-link").href = `/inspections/${id}/export.geojson`;
  $("kml-link").href = `/inspections/${id}/export.kml`;

  renderProcess();
  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
}

// the process road ------------------------------------------------------

function renderProcess() {
  const s = state.summary;
  const imgs = state.images;
  const usable = imgs.filter((i) => !i.skipped_reason);
  const spotted = usable.reduce((n, i) => n + (i.defect_count || 0), 0);
  const photosWithDefects = usable.filter((i) => i.defect_count > 0).length;
  const repeats = state.hazards.reduce((n, h) => n + Math.max(0, (h.observations || 1) - 1), 0);
  const setAside = Object.entries(s.skipped_reasons || {}).map(([why, n]) => `${n} ${why}`).join(", ");
  const high = s.by_severity.high || 0;
  const unmeasured = s.by_severity.uncertain || 0;

  let fixNote = "nothing urgent";
  if (high) fixNote = "high severity, repair soon";
  else if (s.hazards && unmeasured === s.hazards) fixNote = "no height recorded, so size is unknown";

  const stops = [
    { n: imgs.length, label: imgs.length === 1 ? "photo taken" : "photos taken",
      note: s.route_length_m ? `over ${Math.round(s.route_length_m)} m of road` : (imgs.length ? "uploaded by hand" : "none yet") },
    { n: usable.length, label: "sharp enough to check",
      note: setAside ? `${setAside}, set aside` : "none set aside" },
    { n: spotted, label: spotted === 1 ? "defect spotted" : "defects spotted",
      note: `in ${plural(photosWithDefects, "photo")}` },
    { n: s.hazards, label: s.hazards === 1 ? "hazard on record" : "hazards on record",
      note: repeats ? `${plural(repeats, "repeat sighting")} merged` : "no repeat sightings" },
    { n: high, label: "to fix first", note: fixNote, glyph: high ? "high" : null },
  ];
  $("stops").innerHTML = stops.map((st) => `
    <li class="stop${st.n ? "" : " dim"}">
      <span class="stop-num">${st.glyph ? SEVERITY.glyph(st.glyph) : ""}${st.n}</span>
      <span class="stop-label">${esc(st.label)}</span>
      <span class="stop-note">${esc(st.note)}</span>
    </li>`).join("");
}

function renderMission() {
  const m = state.mission;
  const fill = $("progress-fill");
  const label = $("mission-label");
  if (!m || m.inspection_id !== state.currentId || m.state === "complete") {
    // clear the bar at once, animating it back to zero looks like a rewind
    fill.style.transition = "none";
    fill.style.width = "0";
    label.textContent = "";
    return;
  }
  fill.style.transition = "";
  const total = m.frames_total || 0;
  label.textContent = {
    queued: "Starting the demo mission",
    preparing: "Building the road and the flight path",
    flying: `Flying: photo ${m.frames_done} of ${total}`,
    failed: `Demo mission stopped: ${m.error || "unknown error"}`,
  }[m.state] || m.state;
  fill.style.width = m.state === "failed" ? "0" : `${total ? (100 * m.frames_done) / total : 2}%`;
}

// map ------------------------------------------------------------------

function initMap() {
  const el = $("map");
  if (!window.L) {
    el.innerHTML = '<p class="map-offline">The map needs an internet connection to load. ' +
                   "The repair list and photos below still work.</p>";
    return;
  }
  // the wheel only zooms the map after it has been clicked, so scrolling the
  // page past the map doesn't zoom it by accident
  state.map = L.map(el, { zoomControl: true, scrollWheelZoom: false }).setView(HOME, 17);
  state.map.on("click", () => state.map.scrollWheelZoom.enable());
  state.map.on("mouseout", () => state.map.scrollWheelZoom.disable());
  BASEMAP.addTo(state.map);
  state.layers.route = L.layerGroup().addTo(state.map);
  state.layers.hazards = L.layerGroup().addTo(state.map);

  const legend = L.control({ position: "bottomleft" });
  legend.onAdd = () => {
    const box = L.DomUtil.create("div", "map-legend");
    box.innerHTML = SEVERITY.order.map((k) =>
      `<div>${SEVERITY.glyph(k, { size: 13 })}<span>${SEVERITY.names[k]}</span><span class="muted">${SEVERITY.meaning[k]}</span></div>`).join("") +
      '<div><span class="path"></span><span>Drone path</span></div>' +
      '<div><span class="dot"></span><span>Photo taken</span></div>';
    return box;
  };
  legend.addTo(state.map);
}

function framePositions() {
  return state.images
    .filter((i) => i.latitude != null && i.longitude != null)
    .sort((a, b) => (a.captured_at || 0) - (b.captured_at || 0));
}

function hazardIcon(h, selected) {
  const size = Math.round(16 + Math.min(1.5, h.length_m || 0.3) * 7) + (selected ? 4 : 0);
  return L.divIcon({
    className: "hz-icon" + (selected ? " is-selected" : ""),
    html: SEVERITY.glyph(h.severity, { size, outline: "#fff", width: 2 }),
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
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
    // a blue line with an edge around it, so it stays readable over any tile.
    // The colors come from the stylesheet (.route-casing, .route-line).
    L.polyline(path, { className: "route-casing", weight: 8, opacity: 0.95 }).addTo(route);
    L.polyline(path, { className: "route-line", weight: 4 }).addTo(route);
  }
  frames.forEach((img) => {
    const selected = state.selected && state.selected.type === "frame" && state.selected.id === img.id;
    L.circleMarker([img.latitude, img.longitude], {
      className: "route-dot", radius: selected ? 7 : 3.5, weight: selected ? 4 : 1.5, fillOpacity: 1,
    }).bindTooltip(`Photo ${state.images.indexOf(img) + 1}`).on("click", () => select("frame", img.id)).addTo(route);
  });

  const located = state.hazards.filter((h) => h.latitude != null && h.longitude != null);
  const rank = { high: 3, moderate: 2, low: 1, uncertain: 0 };
  for (const h of located) {
    const selected = state.selected && state.selected.type === "hazard" && state.selected.id === h.id;
    L.marker([h.latitude, h.longitude], {
      icon: hazardIcon(h, selected),
      zIndexOffset: selected ? 1000 : rank[h.severity] * 100,
      title: `${hazardName(h)}, ${h.severity}`,
      alt: `${hazardName(h)}, ${h.severity}`,
    }).bindTooltip(`${hazardName(h)}, ${h.severity}`).on("click", () => select("hazard", h.id)).addTo(hazards);
  }

  const points = path.concat(located.map((h) => [h.latitude, h.longitude]));
  const key = `${state.currentId}:${points.length}`;
  if (points.length && state.fitted !== key) {
    state.map.fitBounds(L.latLngBounds(points).pad(0.12), { maxZoom: 20, animate: false });
    state.fitted = key;
  } else if (!points.length && state.fitted !== key) {
    state.map.setView(HOME, 17);
    state.fitted = key;
  }

  const note = $("map-note");
  if (!points.length && state.images.length) {
    note.innerHTML = "<b>No positions to show</b>These photos came without GPS, so their hazards can't be " +
                     "placed on the map. The repair list and photos below still work.";
    note.hidden = false;
  } else {
    note.hidden = true;
  }
}

// photos ---------------------------------------------------------------

function positionNote(img) {
  if (img.location_quality === "unavailable" || img.latitude == null) return "no GPS";
  if (img.location_quality === "stale") return "stale GPS";
  if (img.location_quality === "approximate") return "rough GPS";
  return img.altitude_m != null ? `${img.altitude_m.toFixed(0)} m up` : "no height";
}

function renderFrames() {
  const strip = $("filmstrip");
  $("frame-count").textContent = state.images.length ? `(${state.images.length})` : "";
  if (!state.images.length) {
    strip.innerHTML = '<p class="none">No photos yet.</p>';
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
      el.innerHTML = `<img alt="" loading="lazy" src="/images/${img.id}/file?variant=annotated&width=380"><span class="badge"></span><span class="cap"></span>`;
      el.onclick = () => select("frame", img.id);
      strip.appendChild(el);
    }
    const skipped = Boolean(img.skipped_reason);
    el.classList.toggle("skipped", skipped);
    el.setAttribute("aria-pressed", String(state.selected?.type === "frame" && state.selected.id === img.id));
    el.querySelector("img").alt = `Photo ${index + 1}`;
    const badge = el.querySelector(".badge");
    badge.className = "badge" + (skipped ? " skip" : img.defect_count ? "" : " zero");
    badge.textContent = skipped ? titleCase(img.skipped_reason) : plural(img.defect_count, "defect");
    el.querySelector(".cap").innerHTML = `<b>Photo ${index + 1}</b><span>${esc(skipped ? "set aside, not checked" : positionNote(img))}</span>`;
    existing.delete(img.id);
  });
  existing.forEach((el) => el.remove());
}

// repair list ------------------------------------------------------------

function positionCell(h) {
  if (h.latitude == null) return '<span class="flag">No GPS</span>';
  const q = h.location_quality || "good";
  return q === "good" ? POSITION_LABELS.good : `<span class="flag">${esc(POSITION_LABELS[q] || q)}</span>`;
}

function renderHazards() {
  const body = $("hazard-rows");
  $("hazard-count").textContent = state.hazards.length ? `(${state.hazards.length})` : "";
  body.innerHTML = "";
  if (!state.hazards.length) {
    body.innerHTML = '<tr class="empty-row"><td colspan="9">Nothing to repair yet. Hazards appear here, worst first, as photos are analyzed.</td></tr>';
    return;
  }
  state.hazards.forEach((h, i) => {
    const tr = document.createElement("tr");
    tr.setAttribute("aria-selected", String(state.selected?.type === "hazard" && state.selected.id === h.id));
    tr.tabIndex = 0;
    tr.innerHTML = `
      <td class="rank">${i + 1}</td>
      <td class="name">${esc(hazardName(h))}</td>
      <td>${SEVERITY.tag(h.severity)}</td>
      <td>${esc(fmtSize(h.length_m))}</td>
      <td>${fmtConfidence(h.confidence)}</td>
      <td>${h.observations > 1 ? `${h.observations} photos` : "1 photo"}</td>
      <td>${positionCell(h)}</td>
      <td>${h.review_status === "needs_review" ? `<span class="flag">${REVIEW_LABELS.needs_review}</span>` : esc(REVIEW_LABELS[h.review_status] || h.review_status)}</td>
      <td class="actions"></td>`;
    const actions = tr.querySelector(".actions");
    if (h.review_status !== "confirmed") actions.appendChild(actionButton("Confirm", () => review(h, "confirmed")));
    actions.appendChild(actionButton("Dismiss", () => review(h, "dismissed")));
    tr.onclick = (e) => { if (!e.target.closest("button")) select("hazard", h.id, { pan: true }); };
    tr.onkeydown = (e) => { if (e.key === "Enter" && e.target === tr) select("hazard", h.id, { pan: true }); };
    body.appendChild(tr);
  });
}

function actionButton(label, run, cls = "btn btn-small") {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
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

function select(type, id, { pan = false } = {}) {
  state.selected = { type, id };
  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
  if (pan && state.map) {
    const item = selectedItem();
    if (item && item.latitude != null) state.map.panInside([item.latitude, item.longitude], { padding: [60, 60] });
  }
}

function renderDetail() {
  const panel = $("detail");
  const item = selectedItem();
  if (!item) {
    panel.innerHTML = `<div class="detail-empty">
      <h3>Pick a hazard or a photo</h3>
      <p class="muted">Select a marker on the map or a row in the repair list to see a close-up, how big it is and
      where it is. Select a photo to see what the camera saw.</p>
      <ul class="key">${SEVERITY.order.map((k) =>
        `<li>${SEVERITY.glyph(k, { size: 18 })}<b>${SEVERITY.names[k]}</b><span>${SEVERITY.meaning[k]}</span></li>`).join("")}</ul>
    </div>`;
    return;
  }
  if (state.selected.type === "hazard") renderHazardDetail(panel, item);
  else renderFrameDetail(panel, item);
}

function renderHazardDetail(panel, h) {
  const loc = h.latitude == null ? '<span class="flag">No usable position</span>'
    : `${h.latitude.toFixed(6)}, ${h.longitude.toFixed(6)}` +
      (h.location_quality && h.location_quality !== "good" ? ` <span class="flag">(${esc(POSITION_LABELS[h.location_quality] || h.location_quality)})</span>` : "");
  panel.innerHTML = `
    ${h.image_id ? `<div class="detail-media"><img src="/hazards/${h.id}/crop.jpg?v=${h.image_id}" alt="Close-up of ${esc(hazardName(h))}"></div>` : ""}
    <div class="detail-body">
      <h3>${esc(hazardName(h))} ${SEVERITY.tag(h.severity)}</h3>
      ${h.severity_reason ? `<p class="why">${esc(titleCase(h.severity_reason.replace(/\.$/, "")))}.</p>` : ""}
      <dl class="facts">
        <div><dt>Size</dt><dd>${esc(fmtSize(h.length_m))}${h.area_m2 ? `, ${h.area_m2.toFixed(2)} m&sup2;` : ""}</dd></div>
        <div><dt>Confidence</dt><dd>${h.confidence != null ? fmtConfidence(h.confidence) : "entered by hand"}</dd></div>
        <div><dt>Seen in</dt><dd class="sightings" id="sightings">${plural(h.observations || 1, "photo")}</dd></div>
        <div><dt>Position</dt><dd>${loc}</dd></div>
        <div><dt>Review</dt><dd>${esc(REVIEW_LABELS[h.review_status] || h.review_status)}</dd></div>
        <div><dt>Found by</dt><dd>${esc(h.model || h.source)}</dd></div>
        ${state.remote ? `<div><dt>Upload</dt><dd>${h.sync_status === "synced"
          ? "Stored in the remote database" + (h.transmission_s != null ? `, ${h.transmission_s.toFixed(1)} s after it was found` : "")
          : '<span class="flag">Waiting to upload</span>'}</dd></div>` : ""}
      </dl>
      <div class="actions"></div>
    </div>`;
  showSightings(h);
  const actions = panel.querySelector(".actions");
  if (h.image_id) {
    const how = document.createElement("a");
    how.className = "btn btn-small btn-primary";
    how.href = `/frames/${h.image_id}`;
    how.textContent = "See how it was found";
    actions.appendChild(how);
  }
  if (h.review_status !== "confirmed") actions.appendChild(actionButton("Confirm", () => review(h, "confirmed")));
  actions.appendChild(actionButton("Dismiss", () => review(h, "dismissed")));
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", "Change severity");
  sel.innerHTML = `<option value="">Change severity</option>` +
    ["high", "moderate", "low"].map((s) => `<option value="${s}">${SEVERITY.names[s]}</option>`).join("");
  sel.onchange = () => sel.value && regrade(h, sel.value);
  actions.appendChild(sel);
  if (h.image_id) actions.appendChild(actionButton("Show photo", () => select("frame", h.image_id)));
}

async function showSightings(h) {
  // every photo this hazard was seen in, as links to those photos
  if ((h.observations || 1) < 2) return;
  let detail;
  try { detail = await api(`/hazards/${h.id}`); } catch (_) { return; }
  const el = $("sightings");
  if (!el || state.selected?.type !== "hazard" || state.selected.id !== h.id) return;
  const ids = [...new Set((detail.sightings || []).map((s) => s.image_id))];
  if (ids.length < 2) return;
  el.textContent = "";
  for (const id of ids) {
    const index = state.images.findIndex((i) => i.id === id);
    if (index < 0) continue;
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `Photo ${index + 1}`;
    b.onclick = () => select("frame", id);
    el.appendChild(b);
  }
}

function renderFrameDetail(panel, img) {
  const index = state.images.indexOf(img) + 1;
  const q = img.quality || {};
  const pos = img.latitude == null ? '<span class="flag">No GPS fix</span>'
    : `${img.latitude.toFixed(6)}, ${img.longitude.toFixed(6)}`;
  const gpsNote = img.location_quality === "stale"
    ? ` <span class="flag">(reading ${Math.round(img.telemetry_delta_ms)} ms old)</span>` : "";
  const when = img.captured_at ? new Date(img.captured_at * 1000).toLocaleTimeString() : "not recorded";
  panel.innerHTML = `
    <div class="detail-media"><img class="frame-img" src="/images/${img.id}/file?variant=annotated" alt="Photo ${index} with detections outlined" title="Open full size"></div>
    <div class="detail-body">
      <h3>Photo ${index}</h3>
      ${img.skipped_reason ? `<p class="flag">Set aside because it is ${esc(img.skipped_reason)}. It is kept as a record but not checked for damage.</p>` : ""}
      <dl class="facts">
        <div><dt>Taken</dt><dd>${esc(when)}</dd></div>
        <div><dt>Drone at</dt><dd>${pos}${gpsNote}</dd></div>
        <div><dt>Height</dt><dd>${img.altitude_m != null ? img.altitude_m.toFixed(1) + " m above the road" : "unknown"}</dd></div>
        <div><dt>Defects</dt><dd>${img.defect_count}</dd></div>
        <div><dt>Image</dt><dd>${img.width} &times; ${img.height}, sharpness ${q.sharpness ?? "?"}</dd></div>
        <div><dt>Analysis</dt><dd>${img.processing_ms != null ? Math.round(img.processing_ms) + " ms" : "skipped"} with ${esc(img.detector || "")}</dd></div>
      </dl>
      <div class="actions">
        <a class="btn btn-small btn-primary" href="/frames/${img.id}">See every step</a>
        <a class="btn btn-small" href="/images/${img.id}/file?variant=original" target="_blank" rel="noopener">Original photo</a>
      </div>
    </div>`;
  panel.querySelector(".frame-img").onclick = () =>
    window.open(`/images/${img.id}/file?variant=annotated`, "_blank", "noopener");
}

// ------------------------------------------------------------ actions

async function startDemo() {
  const buttons = document.querySelectorAll("#demo-btn, [data-demo]");
  buttons.forEach((b) => { b.disabled = true; });
  try {
    const m = await api("/missions/demo", { method: "POST", json: {} });
    state.mission = m;
    await loadInspections();
    await selectInspection(m.inspection_id);
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar to start a mission." : err.message, { error: true });
  } finally {
    buttons.forEach((b) => { b.disabled = false; });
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
    toast("Inspection created. Add road photos at the bottom of the page.");
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar first." : err.message, { error: true });
  }
}

function chosenFiles() { return [...$("files").files]; }

function updateDropText() {
  const files = chosenFiles();
  $("drop-text").textContent = files.length
    ? `${plural(files.length, "photo")} ready: ${files.map((f) => f.name).slice(0, 3).join(", ")}${files.length > 3 ? ", ..." : ""}`
    : "Drop JPEG or PNG photos here, or choose files";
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
  document.querySelectorAll("#demo-btn, [data-demo]").forEach((b) => { b.onclick = startDemo; });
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
