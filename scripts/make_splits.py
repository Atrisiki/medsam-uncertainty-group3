"""Validate all ETIS pairs and generate deterministic split manifests."""

import argparse
import csv
import random
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import DEFAULT_ROOT, MANIFEST_COLUMNS, discover_pairs, load_sample


def attach_sequences(records, path):
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row.get("sample_id") or "").strip()
            seq = (row.get("sequence_id") or "").strip()
            if not key or not seq or key in mapping:
                raise ValueError("Expected unique sample_id and nonempty sequence_id")
            mapping[key] = seq
    if set(mapping) != {r.sample_id for r in records}:
        raise ValueError("Sequence mapping must cover exactly the discovered samples")
    return [replace(r, sequence_id=mapping[r.sample_id]) for r in records]


def split_records(records, seed):
    groups = defaultdict(list)
    for record in records:
        groups[record.sequence_id or record.sample_id].append(record)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # Stable sorting keeps seeded tie breaks. Reserve one group per split.
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    splits = {"train": [], "val": [], "test": []}
    target = dict(zip(splits, (0.70, 0.15, 0.15)))
    for i, key in enumerate(keys):
        empty = [name for name in splits if not splits[name]]
        candidates = empty if len(keys) - i == len(empty) else splits
        name = max(candidates, key=lambda s: target[s] * len(records) - len(splits[s]))
        splits[name].extend(groups[key])
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--images", default="images")
    parser.add_argument("--masks", default="masks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-map", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/splits")
    parser.add_argument("--expected-count", type=int, default=196)
    args = parser.parse_args()

    records = discover_pairs(args.root, args.images, args.masks)
    if len(records) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} pairs, found {len(records)}")
    if args.sequence_map:
        records = attach_sequences(records, args.sequence_map)
    splits = split_records(records, args.seed)
    for record in records:
        load_sample(args.root, record)
    splits["smoke"] = splits["test"][:3]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"seed={args.seed}, pairs={len(records)}, grouped={bool(args.sequence_map)}")
    for name, rows in splits.items():
        columns = list(MANIFEST_COLUMNS)
        if args.sequence_map:
            columns.append("sequence_id")
        if name == "smoke":
            columns.append("split")
        path = args.output / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for record in rows:
                writer.writerow(dict(asdict(record), split="test"))
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
