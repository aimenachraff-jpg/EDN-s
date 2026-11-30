"""Scan tracked Markdown for stale status signals: old versions, old test counts, dead branch names."""

import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run(["git", "ls-files", "*.md"], capture_output=True, text=True, cwd=ROOT)
files = [f for f in out.stdout.splitlines() if f.strip()]

PATTERNS = {
    "old-version": r"\b1\.0\.[0-9]+\b",
    "old-tests": r"\b(38|121|142|168|199|214|223|232|246)\s+(unit\s+)?tests?\b",
    "master-branch": r"\borigin/master\b|\bmaster branch\b|\bon `master`\b|\bmain == origin/main == origin/master\b",
    "not-pushed": r"[Nn]othing pushed|[Nn]ot pushed|[Nn]o release created|[Nn]o GitHub release",
    "phase2-status": r"Phase 2 Complete|Phase 2 — Complete|Phase 2 C",
    "pending": r"[Pp]ending [Ss]upervisor|[Rr]eady for Phase 3|[Rr]eady for Supervisor|[Rr]eady for drafting|[Oo]utline complete",
    "placeholder": r"\[Student Name\]|\[Supervisor|\[University|TBD|TODO",
    "old-date": r"2025-11-\d{2}",
}

hits = {k: [] for k in PATTERNS}
for rel in sorted(files):
    text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
    for name, pat in PATTERNS.items():
        for m in re.finditer(pat, text):
            line = text.count("\n", 0, m.start()) + 1
            snippet = text.splitlines()[line - 1].strip()[:140]
            hits[name].append((rel, line, snippet))

for name, rows in hits.items():
    print(f"\n=== {name} ({len(rows)}) ===")
    for rel, line, snip in rows[:40]:
        print(f"{rel}:{line}: {snip}")
    if len(rows) > 40:
        print(f"... {len(rows) - 40} more")
