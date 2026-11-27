"""Verify the pushed kernel's effective settings and run status."""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaggle_auth import api_headers  # noqa: E402

h = api_headers()
base = "https://www.kaggle.com/api/v1"
SLUG = "phase-5-edsr-small-x4-training-s2-sim-alsat-2b"

r = requests.get(f"{base}/kernels/status?userName=aymencharafedn&kernelSlug={SLUG}",
                 headers=h, timeout=30)
print("status:", r.json())

r = requests.get(f"{base}/kernels/pull?userName=aymencharafedn&kernelSlug={SLUG}",
                 headers=h, timeout=60)
o = r.json()
meta = o.get("metadata", {})
if isinstance(meta, str):
    try:
        meta = json.loads(meta)
    except Exception:
        pass
k = meta.get("kaggle", meta) if isinstance(meta, dict) else {}
print("accelerator:", k.get("accelerator"))
print("gpu enabled:", k.get("isGpuEnabled"))
print("internet:", k.get("isInternetEnabled"))
print("dataSources:", k.get("dataSources"))
src = o.get("blob", "")
if isinstance(src, dict):
    src = json.dumps(src)
for marker in ("timing probe", "precompute done", "TRAINING DONE", "VERDICT"):
    print(f"  contains {marker!r}:", marker in src)
