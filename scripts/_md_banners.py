"""Insert a historical-record banner after the H1 of frozen phase reports.

Idempotent: skips files that already contain 'Historical record.' or 'Archived'.
Preserves the original line endings byte-for-byte.
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]

BANNER = (
    "> **Historical record.** This Phase {phase} report was written on {date} and is kept\n"
    "> as a point-in-time record, not a description of the current project. Current status\n"
    "> (2026-11-30): Phase 9 complete, `edns` 1.1.1 released. See [README]({link}) for the\n"
    "> current state.\n"
)

CUSTOM = {
    "PROJECT_DOCUMENTATION.md": (
        "> **Historical record.** This repository audit was generated on 2026-11-14 and is\n"
        "> kept as a point-in-time record. Findings below that have since been fixed are\n"
        "> recorded in `CHANGELOG.md` (1.1.0). Current status (2026-11-30): Phase 9 complete,\n"
        "> `edns` 1.1.1 released, 266 tests passing. See [README](README.md).\n"
    ),
    "docs/repository_audit.md": (
        "> **Historical record.** This audit was generated on 2026-11-20 at revision\n"
        "> `9957d24`. The version mismatch, stale `setup.py`, root-level clutter and\n"
        "> `master` branch it lists were fixed in 1.1.0 (2026-11-28); the counts below are\n"
        "> the audit snapshot, not current values. See [README](../README.md).\n"
    ),
}

TARGETS = [
    ("docs/archive/PHASE_0_REPORT.md", 0, "2026-11-12", "../../README.md"),
    ("docs/archive/README-Phase3.md", 3, "2026-11-13", "../../README.md"),
    ("docs/archive/STATUS-Phase3-Final.md", 3, "2026-11-13", "../../README.md"),
    ("docs/archive/phase_2_complete.md", 2, "2026-11-12", "../../README.md"),
    ("docs/phase_1_report.md", 1, "2026-11-12", "../README.md"),
    ("docs/phase_2_report.md", 2, "2026-11-12", "../README.md"),
    ("docs/phase_2_scientific_audit.md", 2, "2026-11-12", "../README.md"),
    ("docs/phase_3_data_acquisition.md", 3, "2026-11-13", "../README.md"),
    ("docs/phase_3_data_audit.md", 3, "2026-11-13", "../README.md"),
    ("docs/phase_3_final_audit.md", 3, "2026-11-13", "../README.md"),
    ("docs/phase_3_full_acquisition.md", 3, "2026-11-15", "../README.md"),
    ("docs/phase_3_pilot_validation.md", 3, "2026-11-13", "../README.md"),
    ("docs/phase_3_readiness.md", 3, "2026-11-12", "../README.md"),
    ("docs/phase_3_scaleup_readiness.md", 3, "2026-11-13", "../README.md"),
    ("docs/phase_3_supervisor_review.md", 3, "2026-11-13", "../README.md"),
    ("docs/supervisor_review_checklist.md", 2, "2026-11-12", "../README.md"),
    ("research/feasibility_checklist.md", 1, "2026-11-12", "../README.md"),
]

for rel, phase, date, link in TARGETS:
    path = ROOT / rel
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    if "Historical record." in text or "Archived" in text.splitlines()[0:6].__str__():
        print(f"SKIP  {rel}")
        continue
    lines = text.splitlines(keepends=True)
    h1 = next(i for i, line in enumerate(lines) if line.startswith("# "))
    nl = "\r\n" if lines[h1].endswith("\r\n") else "\n"
    banner = (BANNER.format(phase=phase, date=date, link=link)).replace("\n", nl)
    lines.insert(h1 + 1, nl + banner)
    path.write_bytes("".join(lines).encode("utf-8"))
    print(f"ADD   {rel}")

for rel, banner in CUSTOM.items():
    path = ROOT / rel
    text = path.read_bytes().decode("utf-8")
    if "Historical record." in text:
        print(f"SKIP  {rel}")
        continue
    lines = text.splitlines(keepends=True)
    h1 = next(i for i, line in enumerate(lines) if line.startswith("# "))
    nl = "\r\n" if lines[h1].endswith("\r\n") else "\n"
    lines.insert(h1 + 1, nl + banner.replace("\n", nl))
    path.write_bytes("".join(lines).encode("utf-8"))
    print(f"ADD   {rel}")
