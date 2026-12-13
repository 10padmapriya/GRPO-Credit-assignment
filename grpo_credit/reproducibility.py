"""Reproducibility metadata recorded by experiment scripts."""

from __future__ import annotations

import importlib.metadata
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

from .tasks import problem_key


def _git(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def manifest(repo: Path, packages: tuple[str, ...] = ("torch", "transformers", "datasets", "trl")) -> dict:
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    status = _git(repo, "status", "--porcelain")
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def split_manifest(task: str, splits: dict[str, tuple[int, list]]) -> dict:
    """Record exact generated split identities without duplicating full examples."""
    records = {}
    seen: dict[str, set[str]] = {}
    for name, (seed, problems) in splits.items():
        ordered = sorted(problems, key=lambda problem: problem.id)
        payload = "\n".join(problem.to_json() for problem in ordered).encode()
        ids = [problem.id for problem in ordered]
        records[name] = {
            "seed": seed,
            "n": len(ordered),
            "ids": ids,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        seen[name] = {problem_key(problem) for problem in ordered}
    overlaps = {
        f"{left}:{right}": len(seen[left] & seen[right])
        for i, left in enumerate(seen)
        for right in list(seen)[i + 1:]
    }
    return {"task": task, "splits": records, "overlap_counts": overlaps}
