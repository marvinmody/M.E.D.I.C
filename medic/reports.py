"""Maintenance report data and geospatial exports (SW-FR-5, MM-12, JY-11).

Works on plain dicts (rows from the database) so the same code can be used
by the backend, a script or a test. Dismissed hazards are left out of
everything here. Hazards without a location are counted but cannot be put
on a map, and the exports say how many were skipped.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from xml.sax.saxutils import escape

from medic import __version__
from medic.geo import haversine_m

SEVERITY_ORDER = {"high": 0, "moderate": 1, "low": 2, "uncertain": 3}
KML_COLORS = {  # aabbggrr
    "high": "ff2a2ad6",
    "moderate": "ff1c8cf5",
    "low": "ff3cc4e8",
    "uncertain": "ff9e9e9e",
}


def active(hazards):
    return [h for h in hazards if h.get("review_status") != "dismissed"]


def has_location(h) -> bool:
    return h.get("latitude") is not None and h.get("longitude") is not None


def priority_order(hazards):
    """Worst first: severity, then unreviewed flags, then how often it was seen."""
    return sorted(active(hazards), key=lambda h: (
        SEVERITY_ORDER.get(h.get("severity"), 9),
        h.get("review_status") != "needs_review",
        -(h.get("observations") or 1),
        -(h.get("confidence") or 0),
    ))


def route_length_m(images) -> float:
    pts = [(i["latitude"], i["longitude"]) for i in sorted(images, key=lambda i: i.get("captured_at") or 0)
           if i.get("latitude") is not None and i.get("longitude") is not None]
    return sum(haversine_m(*a, *b) for a, b in zip(pts, pts[1:]))


def summarize(inspection: dict, hazards: list[dict], images: list[dict]) -> dict:
    live = active(hazards)
    skipped = Counter(i["skipped_reason"] for i in images if i.get("skipped_reason"))
    return {
        "inspection": {k: inspection.get(k) for k in ("id", "uuid", "location", "inspected_at", "status", "notes")},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "software_version": __version__,
        "detectors": sorted({i["detector"] for i in images if i.get("detector")}),
        "hazards": len(live),
        "dismissed": len(hazards) - len(live),
        "by_category": dict(Counter(h["category"] for h in live)),
        "by_severity": {s: sum(h["severity"] == s for h in live) for s in SEVERITY_ORDER},
        "needs_review": sum(h.get("review_status") == "needs_review" for h in live),
        "without_location": sum(not has_location(h) for h in live),
        "location_quality": dict(Counter(h.get("location_quality") or "manual" for h in live)),
        "frames": len(images),
        "frames_skipped": sum(skipped.values()),
        "skipped_reasons": dict(skipped),
        "route_length_m": round(route_length_m(images), 1),
        "priority": [h["id"] for h in priority_order(hazards)],
    }


def _properties(h: dict, inspection: dict) -> dict:
    keys = ("id", "uuid", "category", "severity", "severity_reason", "confidence", "observations",
            "length_m", "width_m", "area_m2", "location_quality", "review_status", "source",
            "created_at", "last_seen_at")
    props = {k: h.get(k) for k in keys}
    props["inspection_id"] = inspection.get("id")
    props["inspection_location"] = inspection.get("location")
    return props


def hazards_geojson(inspection: dict, hazards: list[dict]) -> dict:
    live = active(hazards)
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [h["longitude"], h["latitude"]]},
        "properties": _properties(h, inspection),
    } for h in live if has_location(h)]
    return {
        "type": "FeatureCollection",
        "name": f"MEDIC inspection {inspection.get('id')}",
        "features": features,
        "medic": {
            "inspection": inspection.get("location"),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "skipped_without_location": sum(not has_location(h) for h in live),
        },
    }


def hazards_kml(inspection: dict, hazards: list[dict]) -> str:
    live = active(hazards)
    title = escape(f"MEDIC inspection {inspection.get('id')}: {inspection.get('location', '')}")
    styles = "".join(
        f'<Style id="{sev}"><IconStyle><color>{color}</color><scale>1.1</scale>'
        f'<Icon><href>http://maps.google.com/mapfiles/kml/shapes/caution.png</href></Icon>'
        f'</IconStyle></Style>'
        for sev, color in KML_COLORS.items())

    placemarks = []
    for h in live:
        if not has_location(h):
            continue
        size = f"{h['length_m']:.2f} m" if h.get("length_m") is not None else "not measured"
        description = (f"{h['category']} ({h['severity']}), size {size}, "
                       f"seen {h.get('observations') or 1} time(s), "
                       f"location {h.get('location_quality') or 'manual'}")
        data = "".join(f'<Data name="{escape(str(k))}"><value>{escape("" if v is None else str(v))}</value></Data>'
                       for k, v in _properties(h, inspection).items())
        placemarks.append(
            f"<Placemark><name>{escape(h['category'].title())} #{h['id']}</name>"
            f"<description>{escape(description)}</description>"
            f"<styleUrl>#{h['severity'] if h['severity'] in KML_COLORS else 'uncertain'}</styleUrl>"
            f"<ExtendedData>{data}</ExtendedData>"
            f"<Point><coordinates>{h['longitude']:.8f},{h['latitude']:.8f},0</coordinates></Point>"
            f"</Placemark>")

    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f"<name>{title}</name>{styles}{''.join(placemarks)}</Document></kml>\n")
