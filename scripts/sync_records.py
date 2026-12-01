"""Push pending hazard records from a local database to a remote MEDIC backend.

    python backend/main.py --port 5001 --db backend/remote.db     # stand-in for the cloud
    python scripts/sync_records.py --remote http://127.0.0.1:5001

Safe to run as often as you like: records are matched by UUID on the remote
side, so nothing is duplicated, and anything not confirmed stays pending.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.database import DEFAULT_DATABASE  # noqa: E402
from backend.sync import push_pending  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync MEDIC records to a remote backend.")
    parser.add_argument("--db", default=os.environ.get("MEDIC_DB", str(DEFAULT_DATABASE)))
    parser.add_argument("--remote", default=os.environ.get("MEDIC_REMOTE_URL"), required=False)
    parser.add_argument("--api-key", default=os.environ.get("MEDIC_REMOTE_API_KEY"))
    args = parser.parse_args()
    if not args.remote:
        sys.exit("pass --remote or set MEDIC_REMOTE_URL")
    summary = push_pending(args.db, args.remote, args.api_key)
    print(json.dumps(summary, indent=2))
    sys.exit(1 if summary["error"] else 0)


if __name__ == "__main__":
    main()
