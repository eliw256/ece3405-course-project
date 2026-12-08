"""Append-only results log: one row per (problem, setup, model, seed, metric).

results/results.csv is the single source of truth for every number in the
report and video.
"""
from __future__ import annotations

import csv
import fcntl
import subprocess
from datetime import datetime, timezone
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "results.csv"
FIELDS = ["time_utc", "git", "problem", "setup", "model", "seed", "metric", "value"]


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def log(problem: str, setup: str, model: str, seed: int, metrics: dict[str, float],
        path: Path = RESULTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    now, sha = datetime.now(timezone.utc).isoformat(timespec="seconds"), _git()
    with path.open("a", newline="") as f:
        # Seeds run as parallel processes that share this file. The lock makes
        # "is the file empty? then write the header" and the row writes happen
        # one process at a time; checking path.exists() before opening let
        # three processes each write a header into a fresh file.
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, 2)                            # end of file, after any other writer
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            w.writeheader()
        for name, val in metrics.items():
            w.writerow(dict(time_utc=now, git=sha, problem=problem, setup=setup,
                            model=model, seed=seed, metric=name, value=f"{val:.6g}"))
        f.flush()                               # rows on disk before the lock is released
