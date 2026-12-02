// Severity marks shared by the dashboard and the frame walkthrough.
// Each level has a traffic sign shape as well as a color, so it still reads
// in grayscale, in print and for color-blind viewers:
//   high = octagon (stop), moderate = diamond (warning),
//   low = circle, uncertain = dashed circle (size could not be measured).
"use strict";

const SEVERITY = {
  order: ["high", "moderate", "low", "uncertain"],
  names: { high: "High", moderate: "Moderate", low: "Low", uncertain: "Uncertain" },
  meaning: {
    high: "repair soon",
    moderate: "schedule a repair",
    low: "keep an eye on it",
    uncertain: "size could not be measured",
  },
  shapes: {
    // the exclamation mark is what tells a small red octagon from a green circle
    high: '<polygon points="6.2,1 13.8,1 19,6.2 19,13.8 13.8,19 6.2,19 1,13.8 1,6.2"/>' +
          '<rect x="8.9" y="4.4" width="2.2" height="7.4" rx="1.1" fill="#fff" stroke="none"/>' +
          '<circle cx="10" cy="14.7" r="1.35" fill="#fff" stroke="none"/>',
    moderate: '<polygon points="10,0.6 19.4,10 10,19.4 0.6,10"/>',
    low: '<circle cx="10" cy="10" r="8.7"/>',
    uncertain: '<circle cx="10" cy="10" r="8" stroke-dasharray="3.3 2.3"/>',
  },

  // an inline SVG mark; outline is the stroke for solid shapes (white on the map).
  // The colors are the --high, --moderate, --low and --uncertain tokens in
  // dashboard.css, so they follow the theme.
  glyph(level, { size = 14, outline = "none", width = 1.6, cls = "glyph" } = {}) {
    const lvl = this.shapes[level] ? level : "uncertain";
    const unsure = lvl === "uncertain";
    const fill = unsure ? "var(--uncertain-fill)" : `var(--${lvl})`;
    const stroke = unsure ? "var(--uncertain)" : outline;
    return `<svg class="${cls}" width="${size}" height="${size}" viewBox="0 0 20 20" aria-hidden="true" ` +
           `style="fill:${fill};stroke:${stroke}" stroke-width="${unsure ? 2.2 : width}">${this.shapes[lvl]}</svg>`;
  },

  // shape plus the word, for lists and tables
  tag(level) {
    const lvl = this.shapes[level] ? level : "uncertain";
    return `<span class="sev sev-${lvl}">${this.glyph(lvl)}${this.names[lvl]}</span>`;
  },
};
