// Frame walkthrough: one section per pipeline step, built from
// GET /images/<id>/walkthrough. Arrow keys step through, N/P change frame.
"use strict";

const SEV_COLORS = { high: "#c62d26", moderate: "#e2701a", low: "#3f7f55", uncertain: "#8b9096" };
const imageId = Number(document.body.dataset.imageId);
const $ = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}
const titleCase = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const meters = (m) => (m == null ? "not measured" : m < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(2)} m`);
const fixed = (v, n = 6) => (v == null ? "" : Number(v).toFixed(n));

function facts(rows) {
  return `<dl>${rows.filter(Boolean).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`;
}

function figure(src, caption, alt) {
  return `<figure><img src="${src}" alt="${esc(alt || caption)}" loading="lazy" data-full="${src}">
          <figcaption>${esc(caption)}</figcaption></figure>`;
}

function stage(name) { return `/images/${imageId}/stage/${name}.jpg`; }

// ------------------------------------------------------------ steps

function buildSteps(d) {
  const f = d.frame;
  const t = d.telemetry;
  const q = d.quality;
  const th = q.thresholds;
  const skipped = Boolean(f.skipped_reason);
  const steps = [];

  const when = f.captured_at ? new Date(f.captured_at * 1000).toLocaleString() : "not recorded";
  steps.push({
    title: "Camera frame",
    result: `${f.width} × ${f.height} picture from the drone camera`,
    body: [figure(`/images/${imageId}/file?variant=original&width=1280`, "Original frame as uploaded", "Original frame"),
      `<div class="explain"><p>This is the picture exactly as it came off the drone, together with where the
       drone was and how high it was flying when it was taken.</p>${facts([
        ["Taken", esc(when)],
        ["Drone position", t.latitude != null ? `${fixed(t.latitude)}, ${fixed(t.longitude)}` : '<span class="fail">no GPS fix</span>'],
        ["Altitude", t.altitude_m != null ? `${t.altitude_m.toFixed(1)} m above the road` : "unknown"],
        ["Heading", t.heading_deg != null ? `${Math.round(t.heading_deg)}° from north` : "unknown"],
        ["Camera tilt", t.tilt_deg != null ? `${t.tilt_deg}° from straight down` : "not reported"],
        ["File", `${esc(f.original_name || "")}, SHA-256 ${esc((f.sha256 || "").slice(0, 16))}...`],
      ])}</div>`],
  });

  const sharpOk = q.sharpness >= th.min_sharpness;
  const brightOk = q.brightness >= th.min_brightness && q.brightness <= th.max_brightness;
  steps.push({
    title: "Image quality check",
    result: skipped ? `Skipped: the frame is ${f.skipped_reason}. It is kept as a record but not analyzed.`
                    : "Sharp and well exposed, so it goes on to detection",
    resultClass: skipped ? "stop" : "",
    body: [figure(stage("edges"), "Fine detail in the frame. A sharp frame is full of texture, a blurred one goes flat.", "Edge detail"),
      `<div class="explain"><p>Before looking for damage, every frame is checked for blur and exposure, so a bad
       picture never turns into a bad hazard report.</p>${facts([
        ["Sharpness", `${q.sharpness} <span class="${sharpOk ? "pass" : "fail"}">${sharpOk ? "pass" : "too blurry"}</span> (needs ${th.min_sharpness} or more)`],
        ["Brightness", `${q.brightness} <span class="${brightOk ? "pass" : "fail"}">${brightOk ? "pass" : "out of range"}</span> (needs ${th.min_brightness} to ${th.max_brightness})`],
        ["Overexposed pixels", `${(q.saturated_fraction * 100).toFixed(1)}%`],
        q.warnings.length ? ["Note", esc(q.warnings.join(", ").replace(/_/g, " "))] : null,
      ])}</div>`],
  });

  if (d.detector.has_maps) {
    steps.push({
      title: "Find the road surface",
      result: `Road surface is ${d.surface.pavement_pct}% of the frame`,
      skip: skipped,
      body: [figure(stage("surface"), "Darkened areas are ignored, yellow is lane paint", "Road surface mask"),
        `<div class="explain"><p>Grass and other colored areas are blacked out so they can't be mistaken for damage.
         Lane paint, shown in yellow, is ignored so painted lines aren't read as cracks.</p>${facts([
          ["Road surface", `${d.surface.pavement_pct}% of the frame`],
          ["Lane paint", `${d.surface.paint_pct}% of the frame`],
        ])}</div>`],
    });
    steps.push({
      title: "Look for potholes",
      result: `${plural(d.potholes.found, "pothole")} found from ${d.potholes.patches_checked} dark ${d.potholes.patches_checked === 1 ? "patch" : "patches"} checked`,
      skip: skipped,
      body: [figure(stage("potholes"), "Brighter color means darker than the road around it. White: patches checked. Yellow: potholes.", "Pothole darkness map"),
        `<div class="explain"><p>Each spot is compared with the normal road brightness around it. Potholes show up
         as patches that are clearly darker than their surroundings.</p><p>A patch only counts as a pothole if it is
         big enough, compact and solid, and has a sharp edge. That last test is what rules out soft shadows.</p>${facts([
          ["Dark patches checked", d.potholes.patches_checked],
          ["Potholes found", d.potholes.found],
        ])}</div>`],
    });
    steps.push({
      title: "Look for cracks",
      result: `${plural(d.cracks.found, "crack")} found`,
      skip: skipped,
      body: [figure(stage("cracks"), "Glow shows thin dark lines on the road. Light blue traces became cracks, dull blue ones were thrown out.", "Crack filter response"),
        `<div class="explain"><p>A filter lights up lines that are thin and darker than the road on both sides.
         Long, perfectly straight lines are removed because those are almost always curbs, joints or paint
         edges. Real cracks wander.</p><p>The remaining traces are joined into cracks, even where paint or a
         pothole interrupts them.</p>${facts([
          ["Pixels in cracks", d.cracks.trace_pixels.toLocaleString()],
          ["Cracks found", d.cracks.found],
        ])}</div>`],
    });
  } else {
    steps.push({
      title: "Run the detection model",
      result: `Model ${esc(d.detector.name)} ${esc(d.detector.version || "")}`,
      skip: skipped,
      body: [figure(stage("model_input"), "What the model sees: the frame scaled to 640 × 640 with gray padding", "Model input"),
        `<div class="explain"><p>The frame is scaled down to the model's input size with gray padding. The
         model returns boxes, which are mapped back onto the full-size frame.</p></div>`],
    });
  }

  const reported = d.decisions.filter((x) => x.outcome === "reported").length;
  const review = d.decisions.filter((x) => x.outcome === "review").length;
  const rows = d.decisions.map((x) => `<tr><td>${esc(titleCase(x.label))}</td><td>${x.confidence.toFixed(2)}</td>
      <td class="decision ${x.outcome}">${{ reported: "Reported", review: "Flagged for review", dropped: "Dropped" }[x.outcome]}</td>
      <td>${esc(x.reason)}</td></tr>`).join("");
  steps.push({
    title: "Decide what to report",
    result: d.decisions.length ? `${reported} reported, ${review} flagged for a person to check, ${d.decisions.length - reported - review} dropped`
                               : "Nothing detected in this frame",
    skip: skipped,
    body: [figure(stage("decisions"), "Solid boxes are reported, dashed boxes need review, gray boxes were dropped", "Detection decisions"),
      `<div class="explain"><p>Every detection has a confidence score. At ${d.thresholds.accept.toFixed(2)} or above it is
       reported. Between ${d.thresholds.review.toFixed(2)} and ${d.thresholds.accept.toFixed(2)} it is kept but flagged for a
       person to look at. Anything lower is dropped. Two boxes on the same defect are merged.</p>
       ${d.decisions.length ? `<table class="plain"><thead><tr><th>Defect</th><th>Confidence</th><th>Decision</th><th>Why</th></tr></thead><tbody>${rows}</tbody></table>` : ""}
      </div>`],
  });

  const cards = d.defects.map((x) => {
    const m = x.measurement;
    const px = x.pixels.length;
    return `<div class="defect-card"><img src="/images/${imageId}/defect/${x.n}.jpg" alt="${esc(x.category)} close-up">
      <div><h3>${esc(titleCase(x.category))} <span class="chip ${esc(x.severity.level)}">${esc(x.severity.level)}</span></h3>
      ${facts([
        ["Scale", x.m_per_px ? `1 pixel = ${(x.m_per_px * 100).toFixed(2)} cm` : '<span class="fail">unknown, no altitude</span>'],
        ["Size", px ? `${Math.round(px)} px = ${meters(m.length_m)}` : meters(m.length_m)],
        m.area_m2 ? ["Area", `${m.area_m2.toFixed(2)} m²`] : null,
        ["Confidence", x.confidence.toFixed(2)],
      ])}
      <p class="rule">${esc(x.severity.reason)}. Rule: ${esc(x.rule)}.</p></div></div>`;
  }).join("");
  steps.push({
    title: "Measure and grade",
    result: d.defects.length ? d.defects.map((x) => `${titleCase(x.category)} ${meters(x.measurement.length_m)} (${x.severity.level})`).join(", ")
                             : "Nothing to measure",
    skip: skipped || !d.defects.length,
    body: [`<div class="explain" style="max-width:none"><p style="max-width:70ch">The altitude and the camera's
       field of view tell us how much road each pixel covers, so a size in pixels becomes a size in meters.
       Severity comes from that real size, not from how confident the detector was.</p>
       <div class="defect-cards">${cards}</div></div>`],
  });

  const located = d.defects.filter((x) => x.location.latitude != null);
  const mapRows = d.defects.map((x) => {
    if (x.location.latitude == null) return [titleCase(x.category), `<span class="fail">no location</span> (${esc(x.location.reason)})`];
    const o = x.offset;
    const dir = o ? `${Math.abs(o.forward_m).toFixed(1)} m ${o.forward_m >= 0 ? "ahead" : "behind"}, ${Math.abs(o.right_m).toFixed(1)} m ${o.right_m >= 0 ? "right" : "left"}` : "";
    const flag = x.location.quality !== "good" ? ` <span class="fail">(${esc(x.location.quality)})</span>` : "";
    return [titleCase(x.category), `${dir} → ${fixed(x.location.latitude)}, ${fixed(x.location.longitude)}${flag}`];
  });
  steps.push({
    title: "Place it on the map",
    result: d.aircraft ? (d.telemetry.location_quality === "stale"
      ? `Located, but the GPS reading was ${Math.round(d.telemetry.telemetry_delta_ms)} ms old, so positions are flagged`
      : `${plural(located.length, "defect")} placed on the map`)
      : "No GPS fix for this frame, so hazards are saved without a location and flagged for review",
    resultClass: d.aircraft && d.telemetry.location_quality === "good" ? "" : "warn",
    skip: skipped,
    body: [`<div id="mini-map" class="mini-map" aria-label="Where this frame and its defects are"></div>`,
      `<div class="explain"><p>The defect's position in the picture becomes a distance from the drone on the
       ground, using the altitude and camera angle. That distance is turned by the drone's heading and added to
       its GPS position, so the pin marks the defect, not the drone.</p><p>The yellow outline is the patch of road
       this frame covers. The white dot is the drone.</p>${facts(mapRows)}</div>`],
  });

  const recs = d.defects.map((x) => {
    const r = x.record;
    if (!r) return `<li class="${esc(x.severity.level)}">${esc(titleCase(x.category))}: no stored record matched (it may have been dismissed)</li>`;
    const what = r.observations > 1
      ? (r.best_view ? `seen ${r.observations} times, and this frame is its clearest view` : `already on record from an earlier frame, now seen ${r.observations} times`)
      : "first recorded from this frame";
    const review = r.review_status === "needs_review" ? " Flagged for review." : "";
    const sync = r.sync_status === "synced" ? " Sent to the remote database." : " Waiting to be sent to the remote database.";
    return `<li class="${esc(r.severity || x.severity.level)}"><b><a href="/#/inspection/${d.frame.inspection.id}">${esc(titleCase(x.category))} #${r.id}</a></b>: ${what}.${review}${sync}</li>`;
  }).join("");
  steps.push({
    title: "Save the record",
    result: d.defects.length ? `${plural(d.defects.length, "record")} updated in the database` : "No records from this frame",
    skip: skipped || !d.defects.length,
    body: [`<div class="explain" style="max-width:70ch"><p>Each defect becomes a database record with a permanent ID.
       If the same defect was already recorded from an earlier frame, this sighting is added to that record
       instead of creating a duplicate. Records wait locally until the remote database confirms it has them,
       so nothing is lost if the network drops.</p><ul class="record-list">${recs}</ul></div>`],
  });
  return steps;
}

// --------------------------------------------------------- rendering

function render(d) {
  const f = d.frame;
  document.title = `MEDIC: frame ${f.index} of ${f.count}`;
  $("wt-context").textContent = f.inspection.location;
  $("frame-pos").textContent = `Frame ${f.index} of ${f.count}`;
  for (const [id, target] of [["prev-frame", f.prev_id], ["next-frame", f.next_id]]) {
    const a = $(id);
    if (target) { a.href = `/frames/${target}`; a.removeAttribute("aria-disabled"); }
    else { a.removeAttribute("href"); a.setAttribute("aria-disabled", "true"); }
  }
  $("back-link").href = `/#/inspection/${f.inspection.id}`;

  const steps = buildSteps(d);
  const main = $("steps");
  main.innerHTML = `<div class="wt-title"><h1>How frame ${f.index} was processed</h1>
    <p class="muted">Every step below is re-run on the stored frame with the current detector
    (${esc(d.detector.name)} ${esc(d.detector.version || "")}), so the pictures show exactly what the software saw.</p></div>` +
    steps.map((s, i) => `<section class="step${s.skip ? " skipped" : ""}" id="step-${i + 1}">
      <div class="step-head"><span class="num">${i + 1}</span><h2>${esc(s.title)}</h2></div>
      <p class="result ${s.resultClass || ""}">${s.skip && i > 1 ? "Not run for this frame" : s.result}</p>
      ${s.skip && i > 1 ? "" : `<div class="step-body">${s.body.join("")}</div>`}
    </section>`).join("");

  $("step-list").innerHTML = steps.map((s, i) =>
    `<li><a href="#step-${i + 1}" class="${s.skip && i > 1 ? "off" : ""}"><span class="num">${i + 1}</span>${esc(s.title)}</a></li>`).join("");

  main.querySelectorAll("figure img").forEach((img) => {
    img.addEventListener("click", () => window.open(img.dataset.full, "_blank", "noopener"));
  });
  if (!steps[steps.length - 2].skip) drawMap(d);
  watchSteps();
}

function drawMap(d) {
  const el = $("mini-map");
  if (!el) return;
  if (!window.L) { el.innerHTML = '<p class="map-offline">The map needs an internet connection.</p>'; return; }
  if (!d.aircraft) {
    el.innerHTML = '<p class="map-offline">No GPS fix for this frame, so there is nothing to place on the map.</p>';
    return;
  }
  const map = L.map(el, { scrollWheelZoom: false });
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 22, maxNativeZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);
  const pts = [d.aircraft];
  if (d.footprint) {
    L.polygon(d.footprint, { color: "#23272b", weight: 6, opacity: 0.45, fill: false }).addTo(map);
    L.polygon(d.footprint, { color: "#f2c230", weight: 3, dashArray: "10 8", fillColor: "#f2c230", fillOpacity: 0.08 }).addTo(map);
    pts.push(...d.footprint);
  }
  for (const x of d.defects) {
    if (x.location.latitude == null) continue;
    const p = [x.location.latitude, x.location.longitude];
    L.polyline([d.aircraft, p], { color: "#23272b", weight: 2, dashArray: "4 4" }).addTo(map);
    L.circleMarker(p, { radius: 9, color: "#1d2226", weight: 1.5, fillColor: SEV_COLORS[x.severity.level], fillOpacity: 0.95 })
      .bindTooltip(`${titleCase(x.category)}, ${x.severity.level}`).addTo(map);
    pts.push(p);
  }
  L.circleMarker(d.aircraft, { radius: 7, color: "#23272b", weight: 2, fillColor: "#ffffff", fillOpacity: 1 })
    .bindTooltip("Drone position").addTo(map);
  map.fitBounds(L.latLngBounds(pts).pad(0.3), { maxZoom: 21 });
}

// step tracking and keyboard ----------------------------------------------

let currentStep = 1;
function watchSteps() {
  const links = [...document.querySelectorAll(".wt-steps a")];
  const observer = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      currentStep = Number(e.target.id.split("-")[1]);
      links.forEach((a, i) => a.setAttribute("aria-current", i + 1 === currentStep ? "step" : "false"));
    }
  }, { rootMargin: "-20% 0px -60% 0px" });
  document.querySelectorAll(".step").forEach((s) => observer.observe(s));
}

function goTo(n) {
  const total = document.querySelectorAll(".step").length;
  n = Math.max(1, Math.min(total, n));
  const el = $(`step-${n}`);
  if (!el) return;
  const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  el.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
  currentStep = n;
}

document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (["ArrowDown", "ArrowRight", "j"].includes(e.key)) { e.preventDefault(); goTo(currentStep + 1); }
  else if (["ArrowUp", "ArrowLeft", "k"].includes(e.key)) { e.preventDefault(); goTo(currentStep - 1); }
  else if (e.key === "n" && $("next-frame").href) { location.href = $("next-frame").href; }
  else if (e.key === "p" && $("prev-frame").href) { location.href = $("prev-frame").href; }
});

fetch(`/images/${imageId}/walkthrough`)
  .then((r) => (r.ok ? r.json() : r.json().then((b) => Promise.reject(new Error(b.error || r.statusText)))))
  .then(render)
  .catch((err) => { $("steps").innerHTML = `<p class="fail">Could not load this frame: ${esc(err.message)}</p>`; });
