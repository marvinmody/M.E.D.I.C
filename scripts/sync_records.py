"""Push pending records and photos from a local database to a remote MEDIC backend.

    python backend/main.py --port 5001 --db backend/remote.db --uploads backend/remote_uploads
    python scripts/sync_records.py --remote http://127.0.0.1:5001
    python scripts/sync_records.py --remote http://127.0.0.1:5001 --verify

Hazard records go first, then the photos with their detections. Safe to run
as often as you like: everything is matched by UUID on the remote side, so
nothing is duplicated, and anything not confirmed stays pending. --verify
compares checksums of every synced record and photo with the remote side.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.database import DEFAULT_DATABASE  # noqa: E402
from backend.sync import push_images, push_pending, verify_remote  # noqa: E402

UPLOADS = Path(__file__).resolve().parent.parent / "backend" / "uploads"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync MEDIC records to a remote backend.")
    parser.add_argument("--db", default=os.environ.get("MEDIC_DB", str(DEFAULT_DATABASE)))
    parser.add_argument("--remote", default=os.environ.get("MEDIC_REMOTE_URL"), required=False)
    parser.add_argument("--api-key", default=os.environ.get("MEDIC_REMOTE_API_KEY"))
    parser.add_argument("--uploads", default=os.environ.get("MEDIC_UPLOAD_DIR", str(UPLOADS)))
    parser.add_argument("--records-only", action="store_true", help="do not send photos")
    parser.add_argument("--verify", action="store_true",
                        help="compare synced records and photos with the remote side instead of pushing")
    args = parser.parse_args()
    if not args.remote:
        sys.exit("pass --remote or set MEDIC_REMOTE_URL")

    if args.verify:
        result = verify_remote(args.db, args.uploads, args.remote, args.api_key)
        print(json.dumps(result, indent=2))
        bad = result["error"] or any(result[k]["mismatched"] or result[k]["missing"] for k in ("records", "images"))
        sys.exit(1 if bad else 0)

    summary = push_pending(args.db, args.remote, args.api_key)
    if summary["error"] is None and not args.records_only:
        summary["images"] = push_images(args.db, args.uploads, args.remote, args.api_key)
    print(json.dumps(summary, indent=2))
    sys.exit(1 if summary["error"] or (summary.get("images") or {}).get("error") else 0)


if __name__ == "__main__":
    main()
