"""Report encoding + BOM for tracked Markdown files, and flag non-UTF-8 bytes."""

import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run(["git", "ls-files", "*.md"], capture_output=True, text=True, cwd=ROOT)

for rel in out.stdout.splitlines():
    if not rel.strip():
        continue
    b = (ROOT / rel).read_bytes()
    bom = b.startswith(b"\xef\xbb\xbf")
    try:
        b.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        try:
            b.decode("cp1252")
            enc = "cp1252"
        except UnicodeDecodeError:
            enc = "OTHER"
    if enc != "utf-8" or bom:
        print(f"{enc:8} bom={bom}  {rel}")
