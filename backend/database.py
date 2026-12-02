"""SQLite storage for inspections, images and hazards.

The first prototype only had the inspections and hazards tables. New
columns are added with ALTER TABLE on startup, so an existing medic.db keeps
its records when the code is upgraded. Every record gets a UUID, which is
the persistent ID used for synchronization (MM-07, MM-10).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

DEFAULT_DATABASE = Path(__file__).resolve().parent / "medic.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    location TEXT NOT NULL,
    inspected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS hazards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    description TEXT DEFAULT '',
    latitude REAL,
    longitude REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id)
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT NOT NULL UNIQUE,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    original_name TEXT,
    stored_name TEXT NOT NULL,
    annotated_name TEXT,
    sha256 TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    captured_at REAL,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    heading_deg REAL,
    tilt_deg REAL,
    location_quality TEXT,
    telemetry_delta_ms REAL,
    quality_ok INTEGER NOT NULL DEFAULT 1,
    quality_json TEXT,
    skipped_reason TEXT,
    detector TEXT,
    processing_ms REAL,
    defect_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Every detection in every photo. A hazard keeps only its clearest view, so
-- this table is what records each separate sighting. It is also what the
-- dataset export reads: box, class and the operator's verdict on the hazard.
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT NOT NULL UNIQUE,
    image_id INTEGER NOT NULL REFERENCES images(id),
    hazard_id INTEGER REFERENCES hazards(id),
    category TEXT NOT NULL,
    confidence REAL,
    detection_status TEXT,
    bbox TEXT NOT NULL,
    length_m REAL,
    width_m REAL,
    area_m2 REAL,
    severity TEXT,
    latitude REAL,
    longitude REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

# Added after the first prototype.
EXTRA_COLUMNS = {
    "inspections": {
        "uuid": "TEXT",
        "notes": "TEXT DEFAULT ''",
        "updated_at": "TEXT",
    },
    "hazards": {
        "uuid": "TEXT",
        "image_id": "INTEGER REFERENCES images(id)",
        "confidence": "REAL",
        "detection_status": "TEXT",
        "bbox": "TEXT",
        "length_m": "REAL",
        "width_m": "REAL",
        "area_m2": "REAL",
        "severity_reason": "TEXT",
        "location_quality": "TEXT",
        "observations": "INTEGER NOT NULL DEFAULT 1",
        # unreviewed, needs_review, confirmed or dismissed
        "review_status": "TEXT NOT NULL DEFAULT 'confirmed'",
        "source": "TEXT NOT NULL DEFAULT 'manual'",
        "model": "TEXT",
        "last_seen_at": "TEXT",
        "sync_status": "TEXT NOT NULL DEFAULT 'pending'",
        "synced_at": "TEXT",
        # the photo the record points at, by an ID and checksum that mean the
        # same thing on both sides of a sync (JA-12)
        "image_uuid": "TEXT",
        "image_sha256": "TEXT",
        # JA-09 timestamps, unix seconds: when the detector classified it, when
        # it was stored here, when its upload started and when the remote side
        # confirmed it. transmission_s is confirmed minus classified.
        "classified_at": "REAL",
        "stored_at": "REAL",
        "upload_started_at": "REAL",
        "confirmed_at": "REAL",
        "transmission_s": "REAL",
    },
    "images": {
        "sync_status": "TEXT NOT NULL DEFAULT 'pending'",
        "synced_at": "TEXT",
    },
}


@contextmanager
def connect(path):
    """Open a connection with foreign keys on. Commits on success, rolls
    back on any exception, and always closes."""
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database(path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")  # readers don't block the uploader
        conn.executescript(SCHEMA)
        for table, columns in EXTRA_COLUMNS.items():
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, ddl in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        for table in ("inspections", "hazards"):
            for row in conn.execute(f"SELECT id FROM {table} WHERE uuid IS NULL").fetchall():
                conn.execute(f"UPDATE {table} SET uuid = ? WHERE id = ?", (str(uuid.uuid4()), row["id"]))
            conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{table}_uuid ON {table}(uuid)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_hazards_inspection ON hazards(inspection_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_images_inspection ON images(inspection_id)")
        # hazards stored before photos had a shared ID: copy it over from the photo
        conn.execute(
            """UPDATE hazards SET
                   image_uuid = (SELECT m.uuid FROM images m WHERE m.id = hazards.image_id),
                   image_sha256 = (SELECT m.sha256 FROM images m WHERE m.id = hazards.image_id)
               WHERE image_id IS NOT NULL AND image_uuid IS NULL""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_detections_image ON detections(image_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_detections_hazard ON detections(hazard_id)")
        # databases from before the detections table: each stored hazard still
        # has the box of its clearest view, so keep that as its one sighting
        conn.execute(
            """INSERT INTO detections (uuid, image_id, hazard_id, category, confidence, detection_status,
                                       bbox, length_m, width_m, area_m2, severity, latitude, longitude)
               SELECT 'legacy-' || h.uuid, h.image_id, h.id, h.category, h.confidence, h.detection_status,
                      h.bbox, h.length_m, h.width_m, h.area_m2, h.severity, h.latitude, h.longitude
               FROM hazards h
               WHERE h.image_id IS NOT NULL AND h.bbox IS NOT NULL
                 AND NOT EXISTS (SELECT 1 FROM detections d WHERE d.hazard_id = h.id)""")


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    if "bbox" in d and isinstance(d["bbox"], str):
        try:
            d["bbox"] = json.loads(d["bbox"])
        except json.JSONDecodeError:
            pass
    if "quality_json" in d:
        raw = d.pop("quality_json")
        d["quality"] = json.loads(raw) if raw else None
    if "quality_ok" in d:
        d["quality_ok"] = bool(d["quality_ok"])
    return d
