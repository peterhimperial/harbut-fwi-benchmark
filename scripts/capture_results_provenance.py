#!/usr/bin/env python3
"""Capture repository revisions for a future benchmark production run."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPOSITORIES = {
    "benchmark": ROOT,
    "acoustic-fwi": ROOT.parent / "acoustic-fwi",
    "harbut": ROOT.parent / "harbut",
    "eikonal-solver": ROOT.parent / "eikonal-solver",
}


def git_revision(path: Path) -> str:
    if not path.is_dir():
        raise FileNotFoundError(f"repository checkout not found: {path}")
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def provenance_record(repositories=DEFAULT_REPOSITORIES) -> str:
    lines = [datetime.now().astimezone().strftime("%a %d %b %H:%M:%S %Z %Y")]
    lines.extend(f"{name:<15}{git_revision(path)}" for name, path in repositories.items())
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--append",
        action="store_true",
        help="append the capture to RESULTS_PROVENANCE.txt instead of printing it",
    )
    for name, path in DEFAULT_REPOSITORIES.items():
        parser.add_argument(
            f"--{name}-repo",
            type=Path,
            default=path,
            help=f"path to the {name} Git checkout (default: {path})",
        )
    args = parser.parse_args()
    repositories = {
        name: getattr(args, name.replace("-", "_") + "_repo")
        for name in DEFAULT_REPOSITORIES
    }
    record = provenance_record(repositories)
    if args.append:
        path = ROOT / "RESULTS_PROVENANCE.txt"
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n" + record)
        print(f"Appended {path}")
    else:
        print(record, end="")


if __name__ == "__main__":
    main()
