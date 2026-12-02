// Severity marks shared by the dashboard and the frame walkthrough.
// Each level has a traffic sign shape as well as a color, so it still reads
// in grayscale, in print and for color-blind viewers:
//   high = octagon (stop), moderate = diamond (warning),
//   low = circle, uncertain = dashed circle (size could not be measured).
"use strict";

const SEVERITY = {
  order: ["high", "moderate", "low", "uncertain"],
  colors: { high: "#c62d26", moderate: "#dd6b14", low: "#3d7c52", uncertain: "#868c92" },
  names: { high: "High", moderate: "Moderate", low: "Low", uncertain: "Uncertain" },
  meaning: {
    high: "repair soon",
    moderate: "schedule a repair",
    low: "keep an eye on it",
    uncertain: "size could not be measured",
  },
  shapes: {
    // the inner white line is what makes a small red octagon read as a stop sign
    high: '<polygon points="6.2,1 13.8,1 19,6.2 19,13.8 13.8,19 6.2,19 1,13.8 1,6.2"/>' +
          '<polygon points="7.1,3.2 12.9,3.2 16.8,7.1 16.8,12.9 12.9,16.8 7.1,16.8 3.2,12.9 3.2,7.1" ' +
          'fill="none" stroke="#fff" stroke-width="1.3"/>',
    moderate: '<polygon points="10,0.6 19.4,10 10,19.4 0.6,10"/>',
    low: '<circle cx="10" cy="10" r="8.7"/>',
    uncertain: '<circle cx="10" cy="10" r="8" stroke-dasharray="3.3 2.3"/>',
  },

  // an inline SVG mark; outline is the stroke for solid shapes (white on the map)
  glyph(level, { size = 14, outline = "none", width = 1.6, cls = "glyph" } = {}) {
    const lvl = this.shapes[level] ? level : "uncertain";
    const unsure = lvl === "uncertain";
    const fill = unsure ? "#eceeea" : this.colors[lvl];
    const stroke = unsure ? this.colors.uncertain : outline;
    return `<svg class="${cls}" width="${size}" height="${size}" viewBox="0 0 20 20" aria-hidden="true" ` +
           `fill="${fill}" stroke="${stroke}" stroke-width="${unsure ? 2.2 : width}">${this.shapes[lvl]}</svg>`;
  },

  // shape plus the word, for lists and tables
  tag(level) {
    const lvl = this.shapes[level] ? level : "uncertain";
    return `<span class="sev sev-${lvl}">${this.glyph(lvl)}${this.names[lvl]}</span>`;
  },
};
