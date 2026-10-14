#!/usr/bin/env python3
"""Fail unless two perturbation parameter trees differ only in reference frame."""
import argparse
import json
from pathlib import Path


def compare(first: Path, second: Path):
    left = {p.relative_to(first) for p in first.rglob("*.json")}
    right = {p.relative_to(second) for p in second.rglob("*.json")}
    if left != right:
        raise ValueError(f"parameter file sets differ: missing={left - right}, extra={right - left}")
    for relative in sorted(left):
        a = json.loads((first / relative).read_text())
        b = json.loads((second / relative).read_text())
        a.pop("reference", None)
        b.pop("reference", None)
        if a != b:
            raise ValueError(f"parameters differ beyond reference: {relative}")
    return len(left)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(f"matched {compare(args.first, args.second)} parameter files")


if __name__ == "__main__":
    main()
