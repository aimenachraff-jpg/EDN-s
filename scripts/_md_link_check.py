"""Check relative Markdown links resolve to existing files."""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run(["git", "ls-files", "*.md"], capture_output=True, text=True, cwd=ROOT)
files = [f for f in out.stdout.splitlines() if f.strip()]

link_re = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
broken = []
for rel in files:
    text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
    for m in link_re.finditer(text):
        target = m.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = unquote(target.split("#", 1)[0])
        if not path_part:
            continue
        resolved = (ROOT / rel).parent / path_part
        if not resolved.exists():
            line = text.count("\n", 0, m.start()) + 1
            broken.append((rel, line, target))

print(f"checked {len(files)} files; broken links: {len(broken)}")
for rel, line, target in broken:
    print(f"{rel}:{line}: {target}")
