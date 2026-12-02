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
  upload: null,          // photos being analyzed right now: {inspection_id, done, total}
  pollTimer: null,
  apiKey: sessionStorage.getItem("medicApiKey") || "",
  map: null,
  layers: {},
  fitted: null,          // "<inspection id>:<points>" the map was last fitted to
  remote: null,          // URL of the remote database, if one is set up
  sync: null,            // last answer from /sync/status
  mapped: true,          // false when the open inspection has no positions, so the photo is shown instead of a map
  step: "hazards",       // which step tab is open
  series: null,          // running totals per photo for every step
  cursor: null,          // photo index under the chart's pointer
  dots: new Map(),       // image id -> its dot on the map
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

// a short "when" for a list row: the time if it was today, then Yesterday, then the date
function fmtWhen(text) {
  const d = sqlTime(text);
  if (!d) return "";
  const now = new Date();
  const midnight = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((midnight(now) - midnight(d)) / 86400000);
  if (days === 0) return d.toLocaleTimeString([], { timeStyle: "short" });
  if (days === 1) return "Yesterday";
  const format = { month: "short", day: "numeric" };
  if (d.getFullYear() !== now.getFullYear()) format.year = "numeric";
  return d.toLocaleDateString([], format);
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

// Kept for a person to check: the detector was unsure and nobody has confirmed it yet.
// Works for a hazard and for one box in a photo, both carry the same two fields.
function awaitsCheck(x) { return x.detection_status === "review" && x.review_status !== "confirmed"; }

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
    // say on the start screen what will look at the photos
    const note = $("model-note");
    if (d.name === "yolo") {
      note.className = "hint";
      note.innerHTML = `Each photo is checked by the trained model ${label(d)}.`;
    } else {
      note.className = "hint flag";
      note.textContent = "No trained model is loaded, so photos are checked by the built-in detector. " +
                         "It was made for the demo images and misses most damage in real photos.";
    }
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
    state.sync = sync;
    renderOutputs();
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
}

async function loadInspection(id, { quiet = false } = {}) {
  const [inspection, report, images] = await Promise.all([
    api(`/inspections/${id}`),
    api(`/inspections/${id}/report?format=json`),
    api(`/inspections/${id}/images`),
  ]);
  if (id !== state.currentId) return; // user moved on while this was loading
  // the photo the selected hazard is being looked at in, in case the hazard is about to leave the list
  const was = state.selected && state.selected.type === "hazard" ? selectedItem() : null;
  const photo = was ? (state.selected.image ?? was.image_id) : null;
  state.inspection = inspection;
  state.summary = report.summary;
  state.hazards = report.hazards;
  state.images = images;
  if (state.selected && !selectedItem()) {
    // A dismissed hazard is gone from the list. In the photo viewer, stay on
    // the photo it was in instead of jumping to another one.
    const stay = !state.mapped && images.some((i) => i.id === photo);
    state.selected = stay ? { type: "frame", id: photo } : null;
  }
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
  $("start").hidden = true;
  $("inspection").hidden = false;
  // a demo mission may still be flying for this inspection (e.g. after a reload).
  // Photo inspections and finished flights can't have one, so there is nothing to ask for.
  const listed = state.inspections.find((i) => i.id === id);
  if (!listed || (listed.kind === "demo" && listed.status !== "complete")) {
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

// one row of the list: name and when on the first line, what came of it on the second
function inspectionRow(insp) {
  const li = document.createElement("li");
  const btn = document.createElement("button");
  btn.type = "button";
  btn.setAttribute("aria-current", String(insp.id === state.currentId));
  const flying = state.mission && state.mission.inspection_id === insp.id && isLive(state.mission);
  const analyzing = state.upload && state.upload.inspection_id === insp.id;
  // the heading over the demo flights already says what they are
  const name = insp.kind === "demo" ? insp.location.replace(/\s*\(simulated\)\s*$/i, "") : insp.location;
  const photos = insp.image_count || 0;
  const sub = flying ? '<span class="live">Flying now</span>'
    : analyzing ? '<span class="live">Analyzing now</span>'
    : !photos ? "No photos yet"
    : `${plural(insp.hazard_count, "hazard")} in ${plural(photos, "photo")}`;
  const tally = insp.high_count
    ? `${SEVERITY.glyph("high", { size: 13 })}${insp.high_count}<span class="sr-only"> high severity</span>`
    : "";
  btn.title = `${insp.location}, ${fmtDate(insp.inspected_at)}`;
  btn.innerHTML = `<span class="loc">${esc(name)}</span><span class="when">${esc(fmtWhen(insp.inspected_at))}</span>
    <span class="sub">${sub}</span><span class="tally">${tally}</span>`;
  btn.onclick = () => selectInspection(insp.id);
  li.appendChild(btn);
  return li;
}

// Photos people added come first and stay apart from the demo flights, so
// real work is never mixed up with the simulation.
let listShows = null; // the inspection the list was last scrolled to
function renderInspectionList() {
  const box = $("inspection-list");
  const scrolled = box.scrollLeft;
  box.innerHTML = "";
  const groups = [
    { title: "Your photos", rows: state.inspections.filter((i) => i.kind !== "demo"),
      none: "None yet. Photos you add are listed here." },
    { title: "Demo flights", rows: state.inspections.filter((i) => i.kind === "demo"), none: "" },
  ];
  for (const group of groups) {
    if (!group.rows.length && !group.none) continue;
    const section = document.createElement("section");
    section.innerHTML = `<h2 class="rail-title">${group.title}</h2>`;
    if (group.rows.length) {
      const ul = document.createElement("ul");
      ul.className = "inspection-list";
      group.rows.forEach((insp) => ul.appendChild(inspectionRow(insp)));
      section.appendChild(ul);
    } else {
      section.insertAdjacentHTML("beforeend", `<p class="none">${group.none}</p>`);
    }
    box.appendChild(section);
  }
  // On a narrow window the list is one row that scrolls sideways. Keep it
  // where the person left it, and bring the open inspection into it once.
  box.scrollLeft = scrolled;
  const current = box.querySelector('button[aria-current="true"]');
  if (current && listShows !== state.currentId && box.scrollWidth > box.clientWidth) {
    const b = current.getBoundingClientRect();
    const r = box.getBoundingClientRect();
    if (b.left < r.left || b.right > r.right) box.scrollLeft += b.left - r.left - 16;
  }
  listShows = state.currentId;
}

function renderInspection() {
  const insp = state.inspection;
  const s = state.summary;
  $("insp-title").innerHTML = `<span>${esc(insp.location)}</span><span class="status ${esc(insp.status)}">${esc(titleCase(insp.status.replace("_", " ")))}</span>`;
  const meta = [`Started ${fmtDate(insp.inspected_at)}`];
  if (insp.notes) meta.push(insp.notes);
  $("insp-meta").textContent = meta.join(". ").replace(/\.\./g, ".");

  state.mapped = insp.kind === "demo" || hasPositions();
  const parts = SEVERITY.order.filter((k) => s.by_severity[k]).map((k) => `${s.by_severity[k]} ${k}`);
  const uploading = state.upload && state.upload.inspection_id === insp.id ? state.upload : null;
  let sentence;
  if (uploading && uploading.done < uploading.total) {
    sentence = (s.hazards ? `${plural(s.hazards, "hazard")} found so far. ` : "") +
      "Each photo opens below as soon as it has been analyzed.";
  } else if (s.hazards && !state.mapped && (s.by_severity.uncertain || 0) === s.hazards) {
    // real photos with no GPS or height: say what was found, and why nothing is graded
    const inPhotos = state.images.filter((i) => i.defect_count > 0).length;
    const unsure = state.hazards.filter(awaitsCheck).length;
    sentence = `${plural(s.hazards, "hazard")} found in ${plural(inPhotos, "photo")}.` +
      (unsure ? ` The detector was unsure about ${unsure} of them, so ${unsure === 1 ? "that one is" : "those are"} kept for a person to check.` : "") +
      " No flying height came with these photos, so sizes are unknown and nothing is graded.";
  } else if (s.hazards) {
    sentence = `${plural(s.hazards, "hazard")} found` +
      (s.route_length_m ? ` along about ${Math.round(s.route_length_m)} m of road` : "") + `: ${parts.join(", ")}.`;
    if (s.needs_review) sentence += ` ${s.needs_review} need${s.needs_review === 1 ? "s" : ""} a second look from a person.`;
  } else {
    const busy = state.upload && state.upload.inspection_id === insp.id;
    sentence = s.frames ? "No hazards found in the photos so far."
      : busy ? "Analyzing the first photo." : "No photos yet. Use Add photos to bring some in.";
  }
  $("insp-sentence").textContent = sentence;

  // photos can be added to an inspection made from photos, not to a demo flight
  $("add-btn").hidden = insp.kind === "demo";
  $("add-btn").disabled = Boolean(state.upload);

  renderInspectionFlow();
  renderSteps();
  renderViewer();
  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
  renderOutputs();
}

// add, analyze, review ---------------------------------------------------
// What a person does with photos, as three steps. The start screen shows them
// before anything has happened, and a photo inspection shows which one it is
// at. The bar over a step fills as that step gets done.

const CHECK_MARK = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" ' +
  'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6.4 5 8.8l4.5-5.4"/></svg>';

// steps: [{title, sub, at: "done" | "now" | "next", share}], share being how much of the step is done
function renderFlow(el, steps) {
  if (el.children.length !== steps.length) {
    // built once and updated in place after that, so the bars can animate
    el.innerHTML = steps.map(() => '<li><span class="flow-title"><span class="n"></span><span class="t"></span>' +
      '<span class="sr-only"></span></span><span class="flow-sub"></span></li>').join("");
  }
  steps.forEach((step, i) => {
    const li = el.children[i];
    li.className = `flow-step is-${step.at}`;
    if (step.at === "now") li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    li.style.setProperty("--share", step.at === "done" ? 1 : step.at === "now" ? (step.share ?? 1) : 0);
    li.querySelector(".n").innerHTML = step.at === "done" ? CHECK_MARK : String(i + 1);
    li.querySelector(".t").textContent = step.title;
    li.querySelector(".sr-only").textContent = step.at === "done" ? ", done" : step.at === "now" ? ", this is the current step" : "";
    li.querySelector(".flow-sub").textContent = step.sub;
  });
}

function renderStartFlow() {
  const n = chosenFiles().length;
  renderFlow($("start-flow"), [
    { title: "Add photos", at: "now",
      sub: n ? `${plural(n, "photo")} ready. Press Analyze to go on.`
             : "Straight down from a known height is best, so sizes can be measured." },
    { title: "Analyze", at: "next", sub: "Blurry photos are set aside. Potholes and cracks are outlined in the rest." },
    { title: "Review", at: "next", sub: "Confirm what was found, then print or export the repair list." },
  ]);
}

function renderInspectionFlow() {
  const el = $("insp-flow");
  const insp = state.inspection;
  // a demo flight has its own five steps further down
  el.hidden = insp.kind === "demo";
  if (el.hidden) return;
  const u = state.upload && state.upload.inspection_id === insp.id ? state.upload : null;
  const have = state.images.length;
  const setAside = state.images.filter((i) => i.skipped_reason).length;
  const n = state.hazards.length;
  const confirmed = state.hazards.filter((h) => h.review_status === "confirmed").length;
  let add, analyze, review;
  if (u) {
    add = { at: "done", sub: `${plural(have + u.total - u.done, "photo")} added` };
    analyze = { at: "now", share: Math.max(0.03, u.done / u.total),
                sub: `Analyzing photo ${Math.min(u.done + 1, u.total)} of ${u.total}` };
    review = { at: "next", sub: "The repair list fills in as photos finish" };
  } else if (!have) {
    add = { at: "now", sub: "No photos yet. Use Add photos, or drop them anywhere on this page." };
    analyze = { at: "next", sub: "Each photo is searched for potholes and cracks" };
    review = { at: "next", sub: "Confirm what was found, then print or export" };
  } else {
    add = { at: "done", sub: `${plural(have, "photo")} added` };
    analyze = { at: "done", sub: setAside ? `${have - setAside} analyzed, ${setAside} set aside`
                                          : have === 1 ? "Analyzed" : `All ${have} analyzed` };
    review = !n ? { at: "done", sub: "Nothing was found, so there is nothing to review" }
      : confirmed === n ? { at: "done", sub: n === 1 ? "The one hazard is confirmed" : `All ${n} hazards confirmed` }
      : { at: "now", share: Math.max(0.03, confirmed / n), sub: `${confirmed} of ${plural(n, "hazard")} confirmed` };
  }
  renderFlow(el, [{ title: "Add photos", ...add }, { title: "Analyze", ...analyze }, { title: "Review", ...review }]);
}

// the steps ------------------------------------------------------------

// The pipeline as five counts. Each one is a tab, and the chart under the
// tabs shows how that count built up photo by photo. "before" names the step
// that feeds it, drawn as a thin line so the drop between two steps shows.
const STEPS = [
  { key: "taken", label: "Photos taken", title: "Photos taken", unit: ["photo", "photos"] },
  { key: "usable", label: "Sharp enough to check", title: "Photos sharp enough to check", unit: ["photo", "photos"], before: "taken" },
  { key: "spotted", label: "Defects spotted", title: "Defects spotted", unit: ["defect", "defects"] },
  { key: "hazards", label: "Hazards on record", title: "Hazards on record", unit: ["hazard", "hazards"], before: "spotted" },
  { key: "high", label: "To fix first", title: "High severity hazards", unit: ["hazard", "hazards"], before: "hazards" },
];

// running totals for every step, one value per photo in the order they were taken
function stepSeries() {
  const imgs = state.images;
  const index = new Map(imgs.map((img, i) => [img.id, i]));
  const each = {
    taken: imgs.map(() => 1),
    usable: imgs.map((img) => (img.skipped_reason ? 0 : 1)),
    spotted: imgs.map((img) => (img.skipped_reason ? 0 : img.defect_count || 0)),
    hazards: imgs.map(() => 0),
    high: imgs.map(() => 0),
  };
  // a hazard entered by hand has no photo, so it counts from the start
  const loose = { hazards: 0, high: 0 };
  for (const h of state.hazards) {
    const i = index.get(h.first_image_id ?? h.image_id);
    const into = i === undefined ? loose : null;
    if (into) into.hazards += 1; else each.hazards[i] += 1;
    if (h.severity === "high") { if (into) into.high += 1; else each.high[i] += 1; }
  }
  const totals = {};
  for (const [key, values] of Object.entries(each)) {
    let sum = loose[key] || 0;
    totals[key] = values.map((v) => (sum += v));
  }
  return totals;
}

// one or two plain sentences about what the step does and what came of it
function stepNote(key) {
  const s = state.summary;
  const imgs = state.images;
  if (key === "taken") {
    if (!imgs.length) return "No photos yet. Use Add photos at the top of the page.";
    return s.route_length_m
      ? `Taken along about ${Math.round(s.route_length_m)} m of road, in the order the drone flew.`
      : "Uploaded by hand, in the order they arrived.";
  }
  if (key === "usable") {
    const setAside = Object.entries(s.skipped_reasons || {}).map(([why, n]) => `${n} ${why}`).join(", ");
    return "Every photo is checked for blur and exposure before anything else. " +
      (setAside ? `Set aside: ${setAside}. A photo that fails is kept on record but never searched for damage.`
                : "None were set aside.");
  }
  if (key === "spotted") {
    const withDefects = imgs.filter((i) => !i.skipped_reason && i.defect_count > 0).length;
    return "Potholes and cracks the detector marked, counted each time one shows up in a photo. " +
      `${plural(withDefects, "photo")} had at least one.`;
  }
  if (key === "hazards") {
    const repeats = state.hazards.reduce((n, h) => n + Math.max(0, (h.observations || 1) - 1), 0);
    return "A defect seen in two overlapping photos is one hazard, not two. " +
      (repeats ? `${plural(repeats, "repeat sighting")} merged.` : "No repeat sightings so far.");
  }
  if (s.hazards && (s.by_severity.uncertain || 0) === s.hazards) {
    return "No height was recorded with these photos, so sizes are unknown and nothing can be graded high.";
  }
  return "Graded high from their measured size, not from how sure the detector is. These go to the top of the repair list.";
}

function renderSteps() {
  const series = stepSeries();
  state.series = series;
  const s = state.summary;
  const last = (key) => (series[key].length ? series[key][series[key].length - 1] : 0);
  const totals = {
    taken: state.images.length, usable: last("usable"), spotted: last("spotted"),
    hazards: s.hazards, high: s.by_severity.high || 0,
  };
  const tabs = $("stops");
  const focused = tabs.contains(document.activeElement) ? document.activeElement.id : null;
  tabs.innerHTML = "";
  STEPS.forEach((step, i) => {
    const selected = step.key === state.step;
    const b = document.createElement("button");
    b.type = "button";
    b.id = `tab-${step.key}`;
    b.className = "tab" + (totals[step.key] ? "" : " dim");
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(selected));
    b.setAttribute("aria-controls", "step-panel");
    b.tabIndex = selected ? 0 : -1;
    b.innerHTML = `<span class="tab-label"><span class="n">${i + 1}</span><span class="t">${esc(step.label)}</span></span>
      <span class="tab-value">${step.key === "high" && totals.high ? SEVERITY.glyph("high", { size: 16 }) : ""}${totals[step.key]}</span>`;
    b.onclick = () => pickStep(step.key);
    tabs.appendChild(b);
  });
  if (focused && $(focused)) $(focused).focus();
  $("step-panel").setAttribute("aria-labelledby", `tab-${state.step}`);
  renderStepBody();
}

function pickStep(key) {
  state.step = key;
  state.cursor = null;
  renderSteps();
  $(`tab-${key}`).focus();
}

// the readout and the chart for the open step
function renderStepBody() {
  if (!state.inspection) return;
  const step = STEPS.find((x) => x.key === state.step) || STEPS[0];
  const series = state.series || stepSeries();
  const main = series[step.key];
  const count = main.length;
  const running = progress();
  const at = state.cursor !== null && state.cursor < count ? state.cursor : null;
  const value = at !== null ? main[at] : (count ? main[count - 1] : 0);

  $("step-title").textContent = step.title;
  let where = "";
  if (at !== null) {
    const img = state.images[at];
    where = `by photo ${at + 1}` + (img.skipped_reason ? `, which was ${img.skipped_reason} and set aside` : "");
  } else if (count) {
    where = count === 1 ? "in the one photo" : `across all ${count} photos`;
  }
  $("step-where").textContent = where;
  $("step-value").innerHTML = `${value}<span class="unit">${esc(step.unit[value === 1 ? 0 : 1])}</span>`;
  $("step-note").textContent = stepNote(step.key);

  const picked = state.selected && state.selected.type === "frame"
    ? state.images.findIndex((i) => i.id === state.selected.id) : -1;
  const target = at !== null ? state.images[at] : state.images[picked >= 0 ? picked : 0];
  const link = $("walk-link");
  link.hidden = !target;
  if (target) link.href = `/frames/${target.id}`;

  FLIGHTCHART.render($("plot"), {
    main,
    before: step.before ? series[step.before] : null,
    slots: running ? running.slots : 0,
    cursor: at,
    picked: picked >= 0 ? picked : null,
    empty: "Photos show up here as they are analyzed.",
  });
  $("plot").setAttribute("aria-label", `${step.title}, photo by photo. The left and right arrow keys move along ` +
    "the flight, Enter opens that photo.");

  // one line needs no key, the title already names it
  const key = [];
  if (step.before) {
    key.push(`<li><i></i>${esc(step.label)}</li>`,
             `<li class="before"><i></i>${esc(STEPS.find((x) => x.key === step.before).label)}, the step before</li>`);
  }
  if (picked >= 0) key.push(`<li class="picked"><i></i>Photo ${picked + 1}, selected</li>`);
  $("plot-key").innerHTML = count ? key.join("") : "";
}

// the chart's pointer moved to another photo (or left)
function hoverPhoto(index) {
  if (index === state.cursor) return;
  state.cursor = index;
  renderStepBody();
  const id = index === null ? null : (state.images[index] || {}).id;
  for (const [imageId, dot] of state.dots) dot.setStyle(dotStyle(imageId, imageId === id));
}

// what is running for the open inspection, if anything: photos being analyzed or a demo flight
function progress() {
  const u = state.upload;
  if (u && u.inspection_id === state.currentId) {
    return {
      label: `Analyzing photo ${Math.min(u.done + 1, u.total)} of ${u.total}`,
      share: u.done / u.total,
      slots: state.images.length + (u.total - u.done),
    };
  }
  const m = state.mission;
  if (!m || m.inspection_id !== state.currentId || m.state === "complete") return null;
  const total = m.frames_total || 0;
  return {
    label: {
      queued: "Starting the demo mission",
      preparing: "Building the road and the flight path",
      flying: `Flying: photo ${m.frames_done} of ${total}`,
      failed: `Demo mission stopped: ${m.error || "unknown error"}`,
    }[m.state] || m.state,
    share: m.state === "failed" ? 0 : (total ? m.frames_done / total : 0.02),
    slots: m.state === "failed" ? 0 : total,
  };
}

function renderMission() {
  const fill = $("progress-fill");
  const label = $("mission-label");
  const running = progress();
  if (!running) {
    // clear the bar at once, animating it back to zero looks like a rewind
    fill.style.transition = "none";
    fill.style.width = "0";
    label.textContent = "";
    return;
  }
  fill.style.transition = "";
  label.textContent = running.label;
  fill.style.width = `${100 * running.share}%`;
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
}

// the key sits under the map, so it never covers a hazard
function renderMapKey() {
  $("map-key").innerHTML = SEVERITY.order.map((k) =>
    `<li>${SEVERITY.glyph(k, { size: 12 })}<b>${SEVERITY.names[k]}</b><span class="muted">${SEVERITY.meaning[k]}</span></li>`).join("") +
    '<li><span class="path"></span>Drone path</li><li><span class="dot"></span>Photo taken</li>';
}

// a photo's dot on the map: larger when it is selected or under the chart's pointer
function dotStyle(imageId, hovered = false) {
  const selected = state.selected && state.selected.type === "frame" && state.selected.id === imageId;
  return { radius: selected ? 7 : hovered ? 6 : 3.5, weight: selected ? 4 : hovered ? 3 : 1.5 };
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
  state.dots = new Map();
  frames.forEach((img) => {
    const dot = L.circleMarker([img.latitude, img.longitude], { className: "route-dot", fillOpacity: 1, ...dotStyle(img.id) })
      .bindTooltip(`Photo ${state.images.indexOf(img) + 1}`).on("click", () => select("frame", img.id)).addTo(route);
    state.dots.set(img.id, dot);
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

// the photo viewer -------------------------------------------------------
// Photos that came without GPS can't be placed on a map. For those the map's
// spot shows the photo itself, large, with what the detector found outlined.

function hasPositions() {
  return state.images.some((i) => i.latitude != null && i.longitude != null) ||
         state.hazards.some((h) => h.latitude != null && h.longitude != null);
}

// the photo to show: the selected one, the selected hazard's, or the first with something in it
function viewerImage() {
  const item = selectedItem();
  if (item && state.selected.type === "frame") return item;
  if (item && state.selected.type === "hazard") {
    // a hazard picked in a photo stays in that photo, even if it was also seen in another
    return state.images.find((i) => i.id === (state.selected.image ?? item.image_id)) || null;
  }
  return state.images.find((i) => i.defect_count > 0) || state.images[0] || null;
}

// what to outline in a photo: every box the detector kept, minus the ones a person dismissed
function viewerMarks(img) {
  return (img.detections || []).filter((d) =>
    Array.isArray(d.bbox) && d.bbox.length === 4 && d.review_status !== "dismissed");
}

// The outlines are drawn by the page, not baked into the picture. That keeps
// them sharp at any size, lets each one be selected, and takes a dismissed
// hazard off the photo the moment it is dismissed.
function drawMarks(stage, img, marks) {
  const picked = state.selected && state.selected.type === "hazard" ? state.selected.id : null;
  const focused = stage.contains(document.activeElement) ? document.activeElement.dataset.detection : null;
  stage.querySelectorAll(".mark").forEach((el) => el.remove());
  let anyPicked = false;
  // largest first, so a small box inside a large one ends up on top and can still be pressed
  const area = (d) => (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]);
  for (const d of [...marks].sort((p, q) => area(q) - area(p))) {
    const [x1, y1, x2, y2] = d.bbox;
    const unsure = awaitsCheck(d);
    const isPicked = d.hazard_id != null && d.hazard_id === picked;
    anyPicked = anyPicked || isPicked;
    const sure = d.confidence != null ? `${Math.round(d.confidence * 100)}%` : "";
    const confirmed = d.review_status === "confirmed";
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.detection = d.id;
    b.className = `mark ${d.category === "crack" ? "crack" : "pothole"}` + (unsure ? " review" : "") +
      (isPicked ? " is-picked" : "") + (y1 / img.height < 0.08 ? " tag-in" : "") + (x1 / img.width > 0.72 ? " tag-right" : "");
    b.style.left = `${(100 * x1) / img.width}%`;
    b.style.top = `${(100 * y1) / img.height}%`;
    b.style.width = `${(100 * (x2 - x1)) / img.width}%`;
    b.style.height = `${(100 * (y2 - y1)) / img.height}%`;
    b.disabled = d.hazard_id == null;
    b.setAttribute("aria-pressed", String(isPicked));
    b.setAttribute("aria-label", `${titleCase(d.category)} #${d.hazard_id}` + (sure ? `, ${sure} sure` : "") +
      (unsure ? ", the detector was unsure" : "") + (confirmed ? ", confirmed" : ""));
    b.innerHTML = `<span class="mark-tag">${esc(titleCase(d.category))}${sure ? ` ${sure}` : ""}${confirmed ? ", confirmed" : ""}</span>`;
    b.onclick = () => select("hazard", d.hazard_id, { image: img.id });
    stage.appendChild(b);
  }
  stage.classList.toggle("has-pick", anyPicked);
  if (focused) stage.querySelector(`.mark[data-detection="${focused}"]`)?.focus();
}

function renderViewer() {
  const mapped = state.mapped;
  $("map-panel").hidden = !mapped;
  $("view-panel").hidden = mapped;
  // A flight reads top down as steps, map, lists, photos. Photos on their own
  // read better with the photo first, since what was found is right there in
  // it, then the repair list to review, and the counts last.
  const root = $("inspection");
  const wanted = mapped ? ["steps-panel", "where", "lists", "photos-panel"] : ["where", "photos-panel", "lists", "steps-panel"];
  const now = [...root.children].map((el) => el.id).filter((id) => wanted.includes(id));
  if (now.join() !== wanted.join()) wanted.forEach((id) => root.appendChild($(id)));
  if (mapped) return;
  const img = viewerImage();
  const at = img ? state.images.indexOf(img) : -1;
  const box = $("viewer");
  $("view-prev").disabled = at <= 0;
  $("view-next").disabled = at < 0 || at >= state.images.length - 1;
  if (!img) {
    const busy = state.upload && state.upload.inspection_id === state.currentId;
    $("view-title").textContent = "Photos";
    $("view-sub").textContent = "Each photo opens here as it is analyzed";
    box.innerHTML = `<p class="none">${busy ? "Analyzing the first photo." : "No photos yet."}</p>`;
    return;
  }
  const marks = viewerMarks(img);
  $("view-title").textContent = `Photo ${at + 1} of ${state.images.length}`;
  $("view-sub").textContent = img.skipped_reason
    ? `Set aside because it is ${img.skipped_reason}, so it was not checked`
    : marks.length ? `${plural(marks.length, "defect")} outlined. Select one to see its details.`
    : "Nothing found in this one";
  let stage = box.querySelector(".stage");
  if (!stage || Number(stage.dataset.image) !== img.id) {
    // the stage is exactly as large as the photo is drawn, so a box given in
    // percent of the photo lands on the right spot at any panel size
    box.innerHTML = `<div class="stage" data-image="${img.id}" style="--w:${img.width};--h:${img.height}">` +
      `<img alt="" title="Open full size" src="/images/${img.id}/file?variant=original&width=1600"></div>`;
    stage = box.firstElementChild;
    stage.querySelector("img").onclick = () =>
      window.open(`/images/${img.id}/file?variant=annotated`, "_blank", "noopener");
  }
  stage.querySelector("img").alt = `Photo ${at + 1}`;
  drawMarks(stage, img, marks);
}

function stepViewer(by) {
  const img = viewerImage();
  const next = img ? state.images[state.images.indexOf(img) + by] : null;
  if (next) select("frame", next.id);
}

// left and right arrows turn the pages while the viewer has the keyboard
function viewerKeys(e) {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  if (e.target.closest("input, select, textarea")) return;
  e.preventDefault();
  stepViewer(e.key === "ArrowRight" ? 1 : -1);
  // the outline that had the focus belongs to the photo that just left
  if (!$("view-panel").contains(document.activeElement)) $("viewer").focus();
}

// photos ---------------------------------------------------------------

function positionNote(img) {
  if (!state.mapped) return "";
  if (img.location_quality === "unavailable" || img.latitude == null) return "no GPS";
  if (img.location_quality === "stale") return "stale GPS";
  if (img.location_quality === "approximate") return "rough GPS";
  return img.altitude_m != null ? `${img.altitude_m.toFixed(0)} m up` : "no height";
}

// Outlines on a thumbnail. The thumbnail crops the photo to 16:10 around its
// middle, so a box is placed by where it falls inside that crop.
const THUMB_SHAPE = 16 / 10;
function drawThumbMarks(thumb, img) {
  thumb.querySelectorAll(".tmark").forEach((el) => el.remove());
  if (!img.width || !img.height) return;
  const shape = img.width / img.height;
  // the share of the photo the crop keeps, and where the crop starts, on each axis
  const keepX = Math.min(1, THUMB_SHAPE / shape);
  const keepY = Math.min(1, shape / THUMB_SHAPE);
  const fromX = (1 - keepX) / 2;
  const fromY = (1 - keepY) / 2;
  for (const d of viewerMarks(img)) {
    const [x1, y1, x2, y2] = d.bbox;
    const mark = document.createElement("i");
    mark.className = `tmark ${d.category === "crack" ? "crack" : "pothole"}` + (awaitsCheck(d) ? " review" : "");
    mark.style.left = `${(100 * (x1 / img.width - fromX)) / keepX}%`;
    mark.style.top = `${(100 * (y1 / img.height - fromY)) / keepY}%`;
    mark.style.width = `${(100 * (x2 - x1)) / img.width / keepX}%`;
    mark.style.height = `${(100 * (y2 - y1)) / img.height / keepY}%`;
    thumb.appendChild(mark);
  }
}

function renderFrames() {
  const strip = $("filmstrip");
  $("frame-count").textContent = state.images.length ? `(${state.images.length})` : "";
  const flown = state.inspection.kind === "demo";
  $("photos-name").textContent = flown ? "Photos from the drone" : "Photos";
  $("photos-sub").textContent = state.mapped ? "Select a photo to see what the camera saw" : "Select one to open it above";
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
      el.innerHTML = `<span class="thumb"><img alt="" loading="lazy" src="/images/${img.id}/file?variant=original&width=380"></span><span class="badge"></span><span class="cap"></span>`;
      el.onclick = () => select("frame", img.id);
      strip.appendChild(el);
    }
    const skipped = Boolean(img.skipped_reason);
    el.classList.toggle("skipped", skipped);
    el.setAttribute("aria-pressed", String(state.selected?.type === "frame" && state.selected.id === img.id));
    el.querySelector("img").alt = `Photo ${index + 1}`;
    drawThumbMarks(el.querySelector(".thumb"), img);
    // what is still on the record: a dismissed defect no longer counts
    const found = viewerMarks(img).length;
    const badge = el.querySelector(".badge");
    badge.className = "badge" + (skipped ? " skip" : found ? "" : " zero");
    badge.textContent = skipped ? titleCase(img.skipped_reason) : plural(found, "defect");
    el.querySelector(".cap").innerHTML = `<b>Photo ${index + 1}</b><span>${esc(skipped ? "set aside, not checked" : positionNote(img))}</span>`;
    existing.delete(img.id);
  });
  existing.forEach((el) => el.remove());
}

// repair list ------------------------------------------------------------

// the one thing worth saying about a hazard next to its name, if anything
function hazardSub(h) {
  if (h.detection_status === "review") return { text: "detector was unsure", flag: true };
  // a missing position is only worth flagging when the rest of the inspection has them
  if (state.mapped) {
    if (h.review_status === "needs_review") return { text: "needs a second look", flag: true };
    if (h.latitude == null) return { text: "no GPS", flag: true };
    const q = h.location_quality || "good";
    if (q !== "good") return { text: (POSITION_LABELS[q] || q).toLowerCase(), flag: true };
  }
  return h.observations > 1 ? { text: `seen in ${h.observations} photos`, flag: false } : null;
}

function renderHazards() {
  const list = $("hazard-rows");
  const n = state.hazards.length;
  const confirmed = state.hazards.filter((h) => h.review_status === "confirmed").length;
  // with no sizes at all (photos without a flying height) the bar and the number show confidence instead
  const measured = state.hazards.some((h) => h.length_m != null);
  $("hazard-count").textContent = !n ? "Hazards appear here, worst first, as photos are analyzed"
    : measured ? `${plural(n, "hazard")}, worst first. ${confirmed} confirmed so far`
    : `${plural(n, "hazard")}. The bar is how sure the detector is. ${confirmed} confirmed so far`;
  list.innerHTML = "";
  if (!n) {
    list.innerHTML = '<li class="none">Nothing to repair yet.</li>';
    updateFades();
    return;
  }
  // the bar behind each name compares size, the longest hazard fills the row
  const longest = Math.max(...state.hazards.map((h) => h.length_m || 0));
  state.hazards.forEach((h, i) => {
    const current = Boolean(state.selected && state.selected.type === "hazard" && state.selected.id === h.id);
    const sub = hazardSub(h);
    const share = !measured ? Math.round(100 * (h.confidence || 0))
      : longest && h.length_m ? Math.max(4, Math.round((100 * h.length_m) / longest)) : 0;
    const value = measured ? fmtSize(h.length_m) : fmtConfidence(h.confidence);
    const level = SEVERITY.names[h.severity] || SEVERITY.names.uncertain;
    const li = document.createElement("li");
    li.className = "row hazard-row";
    li.setAttribute("aria-current", String(current));
    li.innerHTML = `
      <button type="button" class="hazard-pick" aria-pressed="${current}" title="${esc(level)} severity">
        <span class="rank">${i + 1}</span>
        <span class="meter"><span class="bar" style="width:${share}%"></span>
          <span class="row-title">${SEVERITY.glyph(h.severity)}<span class="sr-only">${esc(level)} severity,</span>
            <span class="t">${esc(hazardName(h))}</span>${sub ? `<span class="row-sub${sub.flag ? " flag" : ""}">${esc(sub.text)}</span>` : ""}</span></span>
        <span class="row-value${measured && h.length_m == null ? " unknown" : ""}">${esc(value)}</span>
      </button>
      <span class="row-action"></span>`;
    li.querySelector(".hazard-pick").onclick = () => select("hazard", h.id, { pan: true });
    const action = li.querySelector(".row-action");
    if (h.review_status === "confirmed") action.innerHTML = '<span class="status-word on">Confirmed</span>';
    else action.appendChild(actionButton("Confirm", () => review(h, "confirmed")));
    list.appendChild(li);
  });
  updateFades();
}

// fade the edge of the repair list where there are more rows to scroll to
function updateFades() {
  const box = $("hazard-scroll");
  const wrap = $("hazard-fade");
  wrap.classList.toggle("more-above", box.scrollTop > 1);
  wrap.classList.toggle("more-below", Math.ceil(box.scrollTop + box.clientHeight) < box.scrollHeight - 1);
}

// export and storage -----------------------------------------------------

const ICONS = {
  report: '<path d="M4 1.75h5.25l3 3v9.5H4z"/><path d="M9.25 1.75v3h3M6.25 8.5h3.75M6.25 11h3.75"/>',
  layers: '<path d="M8 2.25 14 5.5 8 8.75 2 5.5z"/><path d="M2 9.25 8 12.5l6-3.25"/>',
  globe: '<circle cx="8" cy="8" r="6.25"/><path d="M1.75 8h12.5M8 1.75c2.4 2.2 2.4 10.3 0 12.5M8 1.75c-2.4 2.2-2.4 10.3 0 12.5"/>',
  database: '<ellipse cx="8" cy="4" rx="5.25" ry="2.25"/><path d="M2.75 4v8c0 1.25 2.35 2.25 5.25 2.25s5.25-1 5.25-2.25V4M2.75 8c0 1.25 2.35 2.25 5.25 2.25s5.25-1 5.25-2.25"/>',
  tag: '<path d="M2.25 2.25h5.5l6 6-5.5 5.5-6-6z"/><circle cx="5.4" cy="5.4" r="0.9"/>',
};

function icon(name) {
  return '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" ' +
         `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
}

// what can be taken out of this inspection, and where its records are kept
function renderOutputs() {
  if (!state.inspection) return;
  const id = state.inspection.id;
  const n = state.hazards.length;
  const sync = state.sync || {};
  const stored = state.hazards.filter((h) => h.sync_status === "synced").length;
  const confirmed = state.hazards.filter((h) => h.review_status === "confirmed").length;

  let remote;
  const push = sync.last_push;
  if (!sync.remote) {
    remote = { desc: "No remote server is set up, so records stay on this computer", status: "Not set up", cls: "" };
  } else if (push && (push.error || (push.images && push.images.error))) {
    remote = { desc: "The last upload did not go through. It is tried again every few seconds", status: "Not reachable", cls: " flag" };
  } else if (stored < n) {
    remote = { desc: `${stored} of ${plural(n, "hazard")} from this inspection stored there so far`, status: "Uploading", cls: "" };
  } else {
    remote = { desc: n ? `All ${plural(n, "hazard")} from this inspection are stored there` : "Connected, nothing to send yet", status: "Up to date", cls: " on" };
  }

  const rows = [
    { icon: "report", title: "Printable report", desc: "Close-ups, sizes and positions for a road crew, worst first",
      action: `<a id="report-link" class="btn btn-small" href="/inspections/${id}/report" target="_blank" rel="noopener">Open</a>` },
    { icon: "layers", title: "GeoJSON", desc: "The hazards as a map layer for GIS tools",
      action: `<a id="geojson-link" class="btn btn-small" href="/inspections/${id}/export.geojson" download>Download</a>` },
    { icon: "globe", title: "KML", desc: "The same hazards for Google Earth",
      action: `<a id="kml-link" class="btn btn-small" href="/inspections/${id}/export.kml" download>Download</a>` },
    { icon: "database", title: "Remote database", desc: remote.desc,
      action: `<span class="status-word${remote.cls}">${remote.status}</span>` },
    { icon: "tag", title: "Training labels",
      desc: confirmed ? `${plural(confirmed, "confirmed hazard")} here can train the next model`
                      : "Confirm hazards in the repair list to turn them into labels",
      action: `<span class="status-word${confirmed ? " on" : ""}">${confirmed ? `${confirmed} ready` : "None yet"}</span>` },
  ];
  $("outputs").innerHTML = rows.map((r) => `<li class="row out-row"><span class="row-icon">${icon(r.icon)}</span>
    <span class="row-content"><span class="row-title"><span class="t">${esc(r.title)}</span></span>
      <span class="row-desc" title="${esc(r.desc)}">${esc(r.desc)}</span></span>${r.action}</li>`).join("");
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

function select(type, id, { pan = false, image = null } = {}) {
  state.selected = { type, id };
  if (image != null) state.selected.image = image;
  renderViewer();
  renderMap();
  renderFrames();
  renderHazards();
  renderDetail();
  renderStepBody();
  if (pan && state.map) {
    const item = selectedItem();
    if (item && item.latitude != null) state.map.panInside([item.latitude, item.longitude], { padding: [60, 60] });
  }
}

function renderDetail() {
  const head = $("detail-head");
  const panel = $("detail");
  const item = selectedItem();
  if (!item) {
    head.innerHTML = "<div><h2>Pick a hazard or a photo</h2>" +
      "<p>Select a marker on the map, a row in the repair list, or a photo. This is what the shapes mean.</p></div>";
    panel.innerHTML = `<ul class="key">${SEVERITY.order.map((k) =>
      `<li>${SEVERITY.glyph(k, { size: 18 })}<b>${SEVERITY.names[k]}</b><span>${SEVERITY.meaning[k]}</span></li>`).join("")}</ul>`;
    return;
  }
  if (state.selected.type === "hazard") renderHazardDetail(head, panel, item);
  else renderFrameDetail(head, panel, item);
}

function renderHazardDetail(head, panel, h) {
  const loc = h.latitude == null ? '<span class="flag">No usable position</span>'
    : `${h.latitude.toFixed(6)}, ${h.longitude.toFixed(6)}` +
      (h.location_quality && h.location_quality !== "good" ? ` <span class="flag">(${esc(POSITION_LABELS[h.location_quality] || h.location_quality)})</span>` : "");
  head.innerHTML = `<div><h2><span>${esc(hazardName(h))}</span>${SEVERITY.tag(h.severity)}</h2>
    ${h.severity_reason ? `<p>${esc(titleCase(h.severity_reason.replace(/\.$/, "")))}</p>` : ""}</div>`;
  panel.innerHTML = `
    ${h.image_id ? `<div class="detail-media"><img src="/hazards/${h.id}/crop.jpg?v=${h.image_id}" alt="Close-up of ${esc(hazardName(h))}"></div>` : ""}
    <dl class="facts">
      <div><dt>Size</dt><dd>${esc(fmtSize(h.length_m))}${h.area_m2 ? `, ${h.area_m2.toFixed(2)} m&sup2;` : ""}</dd></div>
      <div><dt>Confidence</dt><dd>${h.confidence != null ? fmtConfidence(h.confidence) : "entered by hand"}</dd></div>
      <div><dt>Seen in</dt><dd class="sightings" id="sightings">${plural(h.observations || 1, "photo")}</dd></div>
      ${state.mapped ? `<div><dt>Position</dt><dd>${loc}</dd></div>` : ""}
      <div><dt>Review</dt><dd>${esc(REVIEW_LABELS[h.review_status] || h.review_status)}</dd></div>
      <div><dt>Found by</dt><dd>${esc(h.model || h.source)}</dd></div>
      ${state.remote ? `<div><dt>Upload</dt><dd>${h.sync_status === "synced"
        ? "Stored in the remote database" + (h.transmission_s != null ? `, ${h.transmission_s.toFixed(1)} s after it was found` : "")
        : '<span class="flag">Waiting to upload</span>'}</dd></div>` : ""}
    </dl>
    <div class="actions"></div>`;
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

function renderFrameDetail(head, panel, img) {
  const index = state.images.indexOf(img) + 1;
  const q = img.quality || {};
  const pos = img.latitude == null ? '<span class="flag">No GPS fix</span>'
    : `${img.latitude.toFixed(6)}, ${img.longitude.toFixed(6)}`;
  const gpsNote = img.location_quality === "stale"
    ? ` <span class="flag">(reading ${Math.round(img.telemetry_delta_ms)} ms old)</span>` : "";
  const when = img.captured_at ? new Date(img.captured_at * 1000).toLocaleTimeString() : "not recorded";
  const shownLarge = !$("view-panel").hidden;
  const marks = viewerMarks(img);
  const dismissed = (img.detections || []).length - marks.length;
  head.innerHTML = `<div><h2>Photo ${index}</h2><p>${img.skipped_reason
    ? `Set aside because it is ${esc(img.skipped_reason)}. Kept on record but not checked for damage`
    : shownLarge ? `${plural(marks.length, "defect")} in it${dismissed > 0 ? `, ${dismissed} dismissed` : ""}`
    : `${plural(img.defect_count, "defect")} spotted in it`}</p></div>`;
  // Next to the large photo: what was found in it, one row each. A row opens
  // its defect, and pointing at a row shows which outline it is.
  const found = !shownLarge || !marks.length ? "" : `<ul class="rows found">${marks.map((d) => {
    const unsure = awaitsCheck(d);
    const note = d.review_status === "confirmed" ? "confirmed" : unsure ? "detector was unsure" : "";
    return `<li><button type="button" class="found-pick" data-detection="${d.id}" data-hazard="${d.hazard_id}">
      <span class="box ${d.category === "crack" ? "crack" : "pothole"}${unsure ? " review" : ""}"></span>
      <span class="t">${esc(titleCase(d.category))} #${d.hazard_id}</span>
      ${note ? `<span class="row-sub${unsure ? " flag" : ""}">${note}</span>` : ""}
      <span class="row-value">${d.confidence != null ? Math.round(d.confidence * 100) + "%" : ""}</span></button></li>`;
  }).join("")}</ul>`;
  panel.innerHTML = `
    ${shownLarge ? found : `<div class="detail-media"><img class="frame-img" src="/images/${img.id}/file?variant=annotated" alt="Photo ${index} with detections outlined" title="Open full size"></div>`}
    <dl class="facts">
      ${shownLarge && img.original_name ? `<div><dt>File</dt><dd>${esc(img.original_name)}</dd></div>` : ""}
      <div><dt>Taken</dt><dd>${esc(when)}</dd></div>
      ${shownLarge ? "" : `<div><dt>Drone at</dt><dd>${pos}${gpsNote}</dd></div>
      <div><dt>Height</dt><dd>${img.altitude_m != null ? img.altitude_m.toFixed(1) + " m above the road" : "unknown"}</dd></div>
      <div><dt>Defects</dt><dd>${img.defect_count}</dd></div>`}
      <div><dt>Image</dt><dd>${img.width} &times; ${img.height}, sharpness ${q.sharpness ?? "?"}</dd></div>
      <div><dt>Analysis</dt><dd>${img.processing_ms != null ? Math.round(img.processing_ms) + " ms" : "skipped"} with ${esc(img.detector || "")}</dd></div>
    </dl>
    <div class="actions">
      <a class="btn btn-small btn-primary" href="/frames/${img.id}">See every step</a>
      <a class="btn btn-small" href="/images/${img.id}/file?variant=original" target="_blank" rel="noopener">Original photo</a>
    </div>`;
  const small = panel.querySelector(".frame-img");
  if (small) small.onclick = () => window.open(`/images/${img.id}/file?variant=annotated`, "_blank", "noopener");
  panel.querySelectorAll(".found-pick").forEach((row) => {
    const mark = () => document.querySelector(`#viewer .mark[data-detection="${row.dataset.detection}"]`);
    row.onclick = () => select("hazard", Number(row.dataset.hazard), { image: img.id });
    row.onmouseenter = row.onfocus = () => mark()?.classList.add("is-hot");
    row.onmouseleave = row.onblur = () => mark()?.classList.remove("is-hot");
  });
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

// the start screen: the first thing shown, and where "Inspect road photos" leads
function showStart() {
  stopPolling();
  state.currentId = null;
  state.inspection = null;
  state.selected = null;
  state.mission = null;
  if (location.hash !== "#/new") history.replaceState(null, "", "#/new");
  $("inspection").hidden = true;
  $("start").hidden = false;
  renderStartFlow();
  renderInspectionList();
  window.scrollTo(0, 0);
}

function chosenFiles() { return [...$("files").files]; }

// Put dropped files into the file input, photos only. Returns how many were kept.
function choose(fileList) {
  const all = [...fileList];
  const photos = all.filter((f) => f.type.startsWith("image/"));
  if (!photos.length) {
    toast("Those are not photos. Use JPEG or PNG files.", { error: true });
    return 0;
  }
  const kept = new DataTransfer();
  photos.forEach((f) => kept.items.add(f));
  $("files").files = kept.files;
  updateDropText();
  const others = all.length - photos.length;
  if (others) toast(`${plural(others, "file")} left out because ${others === 1 ? "it is not a photo" : "they are not photos"}.`);
  return photos.length;
}

// small previews of the chosen photos, so it is plain what is about to be analyzed
let previewUrls = [];
function renderPreviews(files) {
  previewUrls.forEach((url) => URL.revokeObjectURL(url));
  previewUrls = [];
  const box = $("drop-thumbs");
  box.innerHTML = "";
  box.hidden = !files.length;
  const shown = files.slice(0, 6);
  for (const file of shown) {
    const url = URL.createObjectURL(file);
    previewUrls.push(url);
    const img = document.createElement("img");
    img.alt = "";
    // a photo the browser can't draw (a format it doesn't know) just gets no preview
    img.onerror = () => { img.remove(); box.hidden = !box.children.length; };
    img.src = url;
    box.appendChild(img);
  }
  if (files.length > shown.length) {
    box.insertAdjacentHTML("beforeend", `<span class="more">+${files.length - shown.length}</span>`);
  }
}

function updateDropText() {
  const files = chosenFiles();
  renderPreviews(files);
  $("drop-title").textContent = files.length ? `${plural(files.length, "photo")} ready` : "Drop road photos here";
  $("drop-text").textContent = files.length
    ? `${files.map((f) => f.name).slice(0, 3).join(", ")}${files.length > 3 ? ` and ${files.length - 3} more` : ""}. Choose again to change them.`
    : "or choose files. JPEG or PNG, as many as you like.";
  $("upload-btn").disabled = !files.length;
  $("upload-btn").textContent = files.length ? `Analyze ${plural(files.length, "photo")}` : "Analyze photos";
  renderStartFlow();
}

// where and how high the photos were taken, if the person filled any of it in
function gpsFields() {
  const form = $("upload-form");
  const fields = {};
  for (const name of ["latitude", "longitude", "altitude_m", "heading_deg", "tilt_deg"]) {
    const v = form.elements[name].value.trim();
    if (v) fields[name] = v;
  }
  return fields;
}

// "Analyze photos": make an inspection for them, open it, and start sending them
async function startInspection(e) {
  e.preventDefault();
  const files = chosenFiles();
  if (!files.length) return;
  const stamp = new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  const name = $("new-location").value.trim() || `Road photos, ${stamp}`;
  const fields = gpsFields();
  $("upload-btn").disabled = true;
  let insp;
  try {
    insp = await api("/inspections", { method: "POST", json: { location: name, notes: "Photos uploaded by hand" } });
  } catch (err) {
    toast(err.status === 401 ? "Enter the API key in the top bar first." : err.message, { error: true });
    updateDropText();
    return;
  }
  $("upload-form").reset();
  updateDropText();
  await loadInspections();
  await selectInspection(insp.id);
  analyzeInto(insp.id, files, fields);
}

// Send photos to an inspection one at a time. Each result is shown as it
// lands, the same way a demo flight fills in, so nothing has to be reloaded.
async function analyzeInto(inspectionId, files, fields = {}) {
  if (state.upload) {
    toast("Photos are still being analyzed. Add more when they finish.", { error: true });
    return;
  }
  state.upload = { inspection_id: inspectionId, done: 0, total: files.length };
  const open = () => state.currentId === inspectionId;
  const setStatus = async (status) => {
    try { await api(`/inspections/${inspectionId}`, { method: "PATCH", json: { status } }); } catch (_) { /* cosmetic */ }
  };
  let defects = 0;
  const failures = [];
  await setStatus("in_progress");
  renderInspectionList();
  if (open() && state.inspection) { renderInspection(); renderMission(); }

  for (const file of files) {
    const body = new FormData();
    body.append("image", file);
    body.append("captured_at", String(file.lastModified / 1000));
    for (const [k, v] of Object.entries(fields)) body.append(k, v);
    try {
      const result = await api(`/inspections/${inspectionId}/images`, { method: "POST", body });
      defects += result.hazards.length;
      // follow along: open each photo as its result arrives
      if (open()) state.selected = { type: "frame", id: result.image.id };
    } catch (err) {
      failures.push(`${file.name}: ${err.status === 401 ? "the API key in the top bar is missing or wrong" : err.message}`);
    }
    state.upload.done += 1;
    if (open()) {
      try { await loadInspection(inspectionId, { quiet: true }); } catch (_) { /* tried again on the next photo */ }
      renderMission();
    }
  }

  state.upload = null;
  await setStatus("complete");
  try { await loadInspections(); } catch (_) { /* the list refreshes on the next action */ }
  if (open()) {
    try { await loadInspection(inspectionId, { quiet: true }); } catch (_) { /* keep what is shown */ }
    renderMission();
    if (state.hazards.length) select("hazard", state.hazards[0].id);
  }
  const done = files.length - failures.length;
  if (failures.length) {
    toast(`${failures.length} of ${plural(files.length, "photo")} could not be analyzed. ${failures[0]}`, { error: true });
  } else {
    toast(`${plural(done, "photo")} analyzed and saved to the database. ${plural(defects, "defect")} found.`);
  }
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
    if (e.dataTransfer.files.length) choose(e.dataTransfer.files);
  });
  $("files").addEventListener("change", updateDropText);

  // photos dropped anywhere else on the page: add them to the open photo
  // inspection, or take them to the start screen ready to analyze
  const carriesFiles = (e) => Boolean(e.dataTransfer) && [...e.dataTransfer.types].includes("Files");
  window.addEventListener("dragover", (e) => { if (carriesFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (!carriesFiles(e) || e.target.closest("#drop")) return;
    e.preventDefault();
    const photos = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
    if (!photos.length) return;
    if (state.inspection && state.inspection.kind !== "demo") {
      analyzeInto(state.currentId, photos);
    } else {
      showStart();
      choose(e.dataTransfer.files);
    }
  });
}

// #/inspection/<id> opens that inspection, anything else is the start screen
async function route() {
  const m = location.hash.match(/^#\/inspection\/(\d+)/);
  const id = m ? Number(m[1]) : null;
  if (id && state.inspections.some((i) => i.id === id)) {
    if (id !== state.currentId) await selectInspection(id);
  } else {
    showStart();
  }
}

// --------------------------------------------------------------- start

async function init() {
  initMap();
  renderMapKey();
  wireDropZone();
  FLIGHTCHART.attach($("plot"), {
    onHover: hoverPhoto,
    onPick: (i) => state.images[i] && select("frame", state.images[i].id),
    cursor: () => state.cursor,
  });
  // arrow keys move between the step tabs
  $("stops").addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const at = STEPS.findIndex((x) => x.key === state.step);
    pickStep(STEPS[(at + (e.key === "ArrowRight" ? 1 : STEPS.length - 1)) % STEPS.length].key);
  });
  $("hazard-scroll").addEventListener("scroll", updateFades);
  new ResizeObserver(() => { renderStepBody(); updateFades(); }).observe($("plot"));
  document.querySelectorAll("#demo-btn, [data-demo]").forEach((b) => { b.onclick = startDemo; });
  $("upload-form").onsubmit = startInspection;
  $("view-prev").onclick = () => stepViewer(-1);
  $("view-next").onclick = () => stepViewer(1);
  $("view-panel").addEventListener("keydown", viewerKeys);
  $("add-btn").onclick = () => $("more-files").click();
  $("more-files").onchange = (e) => {
    const photos = [...e.target.files];
    e.target.value = "";
    if (photos.length && state.currentId) analyzeInto(state.currentId, photos);
  };
  $("api-key").onchange = (e) => {
    state.apiKey = e.target.value.trim();
    sessionStorage.setItem("medicApiKey", state.apiKey);
  };
  window.addEventListener("hashchange", route);

  await loadHealth();
  try {
    await loadInspections();
  } catch (err) {
    toast(`Could not load inspections: ${err.message}`, { error: true });
  }
  await route();
}

init();
