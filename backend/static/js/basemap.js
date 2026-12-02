// OpenStreetMap base layer shared by the dashboard and the photo walkthrough.
"use strict";

const BASEMAP = {
  // On displays scaled to 120 % or 150 % Leaflet leaves hairline seams between
  // tiles. Drawing each tile one pixel larger lets neighbors overlap; the CSS
  // sets mix-blend-mode back to normal so the overlap doesn't add up to white.
  closeTileGaps() {
    if (L.GridLayer.prototype._medicGapFix) return;
    const init = L.GridLayer.prototype._initTile;
    L.GridLayer.include({
      _medicGapFix: true,
      _initTile(tile) {
        init.call(this, tile);
        const size = this.getTileSize();
        tile.style.width = `${size.x + 1}px`;
        tile.style.height = `${size.y + 1}px`;
      },
    });
  },

  addTo(map, maxZoom = 21) {
    this.closeTileGaps();
    return L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom, maxNativeZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
  },
};
