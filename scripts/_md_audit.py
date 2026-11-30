"""Audit every tracked Markdown file: title, dates, phase references, status claims."""

import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run(["git", "ls-files", "*.md"], capture_output=True, text=True, cwd=ROOT)
files = [f for f in out.stdout.splitlines() if f.strip()]

for rel in sorted(files):
    path = ROOT / rel
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    title = next((l.lstrip("# ").strip() for l in lines[:5] if l.startswith("#")), "(no heading)")
    dates = sorted(set(re.findall(r"20\d{2}-\d{2}-\d{2}", text)))
    phases = sorted(set(re.findall(r"[Pp]hase\s*(\d+)", text)), key=int)
    # first 6 non-empty lines after the title, for a status hint
    head = [l.strip() for l in lines[:14] if l.strip()][:4]
    print(f"\n### {rel}")
    print(f"  title: {title[:90]}")
    print(f"  dates: {dates[:6]}{' ...' if len(dates) > 6 else ''}")
    print(f"  phases mentioned: {phases}")
    print(f"  head: {' | '.join(head)[:220]}")
