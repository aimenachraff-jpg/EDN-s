"""Kaggle REST authentication helpers.

The token is **never** stored in this repository. It is resolved, in order, from:

1. ``KAGGLE_ACCESS_TOKEN`` environment variable;
2. ``~/.kaggle/access_token`` (one-line file);
3. ``~/.kaggle/kaggle.json`` (the ``key`` field of the standard Kaggle CLI credential file).

Use :func:`api_headers` to build the ``Authorization: Bearer`` header required by the
Kaggle REST API. The installed Kaggle CLI sends a ``Token``/Basic header that the API
rejects with HTTP 401, so scripts here talk to the REST endpoints directly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

API = "https://www.kaggle.com/api/v1"


def load_token() -> str:
    """Return the Kaggle access token from the environment or the local credential files."""
    token = os.environ.get("KAGGLE_ACCESS_TOKEN", "").strip()
    if token:
        return token

    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        if token:
            return token

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        token = str(data.get("key", "")).strip()
        if token:
            return token

    raise SystemExit(
        "No Kaggle access token found.\n"
        "Set KAGGLE_ACCESS_TOKEN, write it to ~/.kaggle/access_token, "
        "or configure ~/.kaggle/kaggle.json."
    )


def api_headers(extra: dict | None = None) -> dict:
    """Return request headers carrying the Bearer token."""
    headers = {"Authorization": "Bearer " + load_token(), "Accept": "application/json"}
    if extra:
        headers.update(extra)
    return headers
