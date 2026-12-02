// Light gray or dark graphite, shared by every page.
// Loaded in <head> so a page never flashes the wrong one. Follows the
// system setting until someone picks a theme with the switch in the top bar.
"use strict";

const THEME = {
  key: "medicTheme",
  choice: null, // remembered here too, for browsers that block localStorage

  stored() {
    try { return localStorage.getItem(this.key) || this.choice; } catch (_) { return this.choice; }
  },

  current() {
    const picked = this.stored();
    if (picked === "dark" || picked === "light") return picked;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  },

  apply() {
    const theme = this.current();
    document.documentElement.dataset.theme = theme;
    const other = theme === "dark" ? "light" : "dark";
    document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
      button.setAttribute("aria-label", `Switch to the ${other} theme`);
      button.title = `Switch to the ${other} theme`;
    });
  },

  toggle() {
    this.choice = this.current() === "dark" ? "light" : "dark";
    try { localStorage.setItem(this.key, this.choice); } catch (_) { /* kept in memory */ }
    this.apply();
  },
};

THEME.apply();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => THEME.apply());
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
    button.addEventListener("click", () => THEME.toggle());
  });
  THEME.apply();
});
