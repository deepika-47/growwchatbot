"""Compare two eval reports and report metric deltas (PRD §13 optional helper)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return payload


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    base_metrics = baseline.get("metrics") or {}
    cand_metrics = candidate.get("metrics") or {}
    if not isinstance(base_metrics, dict) or not isinstance(cand_metrics, dict):
        raise TypeError("report metrics must be objects")
    for key in sorted(set(base_metrics) | set(cand_metrics)):
        before = base_metrics.get(key)
        after = cand_metrics.get(key)
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            delta = after - before
            lines.append(f"{key}: {before} -> {after} ({delta:+.4f})")
        else:
            lines.append(f"{key}: {before} -> {after}")
    base_gates = baseline.get("gates") or {}
    cand_gates = candidate.get("gates") or {}
    if isinstance(base_gates, dict) and isinstance(cand_gates, dict):
        for key in sorted(set(base_gates) | set(cand_gates)):
            if base_gates.get(key) != cand_gates.get(key):
                lines.append(
                    f"gate {key}: {base_gates.get(key)} -> {cand_gates.get(key)}"
                )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        lines = compare(load_report(args.baseline), load_report(args.candidate))
    except (OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
