"""Tests use disposable project-local storage and never update the baselines."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "runtime" / "test-results"
REPORTS.mkdir(parents=True, exist_ok=True)
(ROOT / "runtime" / "tmp").mkdir(parents=True, exist_ok=True)
