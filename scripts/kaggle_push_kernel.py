"""Push a Python script to Kaggle as a GPU kernel via the Kaggle REST API.

The Kaggle CLI on this machine authenticates with the wrong header scheme, so this
helper talks to ``/api/v1/kernels/push`` directly with ``Authorization: Bearer``.

Credentials
-----------
The access token is **never** stored in this repository. It is read from, in order:

1. ``KAGGLE_ACCESS_TOKEN`` environment variable;
2. ``~/.kaggle/access_token`` (one-line file).

Usage
-----
    python scripts/kaggle_push_kernel.py --script scripts/kaggle_phase7_eurosat.py \\
        --slug aymencharafedn/phase-7-eurosat-v5 --title "Phase 7 EuroSAT v5" \\
        --dataset apollo2506/eurosat-dataset

Re-running with the same ``--slug`` creates a new version of that kernel; a new
``--slug`` creates a new kernel. Titles must be unique and at most 50 characters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaggle_auth import API, api_headers  # noqa: E402


def build_payload(script: Path, slug: str, title: str, datasets: list[str], gpu: bool) -> dict:
    return {
        "slug": slug,
        "newTitle": title,
        "text": script.read_text(encoding="utf-8"),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": gpu,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": datasets,
        "kernelDataSources": [],
        "competitionDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, type=Path, help="Python file to upload")
    parser.add_argument("--slug", required=True, help="owner/kernel-slug")
    parser.add_argument("--title", required=True, help="Kernel title (unique, <= 50 chars)")
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Kaggle dataset to mount (repeatable)",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU acceleration")
    args = parser.parse_args(argv)

    if not args.script.exists():
        raise SystemExit(f"Script not found: {args.script}")
    if len(args.title) > 50:
        raise SystemExit(f"Title must be <= 50 characters (got {len(args.title)})")

    headers = api_headers({"Content-Type": "application/json"})
    payload = build_payload(args.script, args.slug, args.title, args.dataset, not args.no_gpu)

    response = requests.post(f"{API}/kernels/push", headers=headers, json=payload, timeout=120)
    print("PUSH STATUS:", response.status_code)
    print(response.text[:500])

    if response.status_code != 200:
        return 1

    info = response.json()
    print("URL:", info.get("url"))
    print("VERSION:", info.get("versionNumber"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
