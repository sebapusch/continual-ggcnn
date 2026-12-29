#!/usr/bin/env python3
"""Generate object-disjoint Jacquard V2 CSVs from a JSON split definition."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CSV_FIELDS = ("sample_path", "grasp_path", "object_id", "categories", "group")
DEFAULT_CONFIG = Path(__file__).with_name("split-definitions") / "affordance.json"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "splits"


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def model_id(value: str) -> str:
    return value.strip().removeprefix("wss.").casefold()


def load_definition(path: Path) -> tuple[list[str], dict[str, set[str]], int, float, int, int]:
    with path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    required = {"task_order", "categories", "scene_cap", "test_fraction", "selection_seed", "holdout_seed"}
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError(f"{path}: expected exactly {sorted(required)}")
    order = raw["task_order"]
    if not isinstance(order, list) or not order or not all(isinstance(group, str) and group for group in order):
        raise ValueError(f"{path}: task_order must be a nonempty list of task names")
    if len(set(order)) != len(order) or not all(re.fullmatch(r"[a-z][a-z0-9_]*", group) for group in order):
        raise ValueError(f"{path}: task names must be distinct lowercase identifiers")
    labels = raw["categories"]
    if not isinstance(labels, dict) or set(labels) != set(order):
        raise ValueError(f"{path}: categories must have exactly the tasks in task_order")
    mapping: dict[str, set[str]] = {}
    seen: set[str] = set()
    for group in order:
        values = labels[group]
        if not isinstance(values, list) or not values or not all(isinstance(value, str) and value for value in values):
            raise ValueError(f"{path}: categories for {group} must be a nonempty list of labels")
        normalized = {normalize(value) for value in values}
        if "" in normalized or len(normalized) != len(values) or normalized & seen:
            raise ValueError(f"{path}: category labels must be distinct across all tasks")
        mapping[group] = normalized
        seen.update(normalized)
    cap, fraction = raw["scene_cap"], raw["test_fraction"]
    selection_seed, holdout_seed = raw["selection_seed"], raw["holdout_seed"]
    if type(cap) is not int or cap <= 0:
        raise ValueError(f"{path}: scene_cap must be a positive integer")
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError(f"{path}: test_fraction must be between zero and one")
    if type(selection_seed) is not int or type(holdout_seed) is not int:
        raise ValueError(f"{path}: seeds must be integers")
    return order, mapping, cap, fraction, selection_seed, holdout_seed


def read_metadata(path: Path) -> dict[str, tuple[str, ...]]:
    objects: dict[str, tuple[str, ...]] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"fullId", "category"} <= set(reader.fieldnames):
            raise ValueError("ShapeNetSem metadata needs fullId and category columns")
        for row in reader:
            object_id = model_id(row["fullId"] or "")
            if not object_id:
                continue
            categories = tuple(value.strip() for value in (row["category"] or "").split(",") if value.strip())
            if object_id in objects and objects[object_id] != categories:
                raise ValueError(f"Conflicting categories for {object_id}")
            objects[object_id] = categories
    return objects


def discover_scenes(dataset: Path) -> dict[str, list[tuple[Path, Path]]]:
    objects: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for grasp in sorted(dataset.rglob("*_grasps.txt")):
        rgb = grasp.with_name(grasp.name.removesuffix("_grasps.txt") + "_RGB.png")
        if not rgb.is_file():
            raise FileNotFoundError(f"Missing RGB file for {grasp}")
        object_id = model_id(grasp.parent.name)
        if not object_id:
            raise ValueError(f"Cannot identify object folder for {grasp}")
        objects[object_id].append((rgb.relative_to(dataset), grasp.relative_to(dataset)))
    if not objects:
        raise ValueError(f"No Jacquard grasp files found under {dataset}")
    return objects


def balance_objects(objects: dict[str, list[tuple[Path, Path]]], cap: int, seed: int) -> list[str]:
    ids = sorted(objects)
    random.Random(seed).shuffle(ids)
    selected: list[str] = []
    remaining = cap
    for object_id in ids:
        count = len(objects[object_id])
        if count <= remaining:
            selected.append(object_id)
            remaining -= count
        if remaining == 0:
            break
    return selected


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(config: Path, dataset: Path, metadata: Path, output_root: Path) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", config.stem):
        raise ValueError("The JSON filename must be a lowercase split name")
    order, mapping, scene_cap, test_fraction, selection_seed, holdout_seed = load_definition(config)
    categories = read_metadata(metadata)
    samples = discover_scenes(dataset)
    groups: dict[str, dict[str, list[tuple[Path, Path]]]] = {group: {} for group in order}
    exclusions = Counter()
    for object_id, scenes in samples.items():
        labels = {normalize(value) for value in categories.get(object_id, ())}
        hits = [group for group in order if labels & mapping[group]]
        if len(hits) == 1:
            groups[hits[0]][object_id] = scenes
        else:
            exclusions["ambiguous" if hits else "unmapped"] += 1
    totals = {group: sum(len(scenes) for scenes in objects.values()) for group, objects in groups.items()}
    if not all(totals.values()):
        raise ValueError(f"At least one task has no eligible scenes: {totals}")
    cap = min(scene_cap, *totals.values())
    selected = {group: balance_objects(objects, cap, selection_seed) for group, objects in groups.items()}
    if any(len(ids) < 30 for ids in selected.values()):
        raise ValueError(f"Each task needs at least 30 balanced objects: { {group: len(ids) for group, ids in selected.items()} }")

    output = output_root / config.stem
    output.mkdir(parents=True, exist_ok=True)
    for group in order:
        ids = sorted(selected[group])
        random.Random(holdout_seed).shuffle(ids)
        holdout_count = math.ceil(test_fraction * len(ids))
        test, train = set(ids[:holdout_count]), set(ids[holdout_count:])
        rows = [
            {
                "sample_path": rgb.as_posix(),
                "grasp_path": grasp.as_posix(),
                "object_id": object_id,
                "categories": ",".join(categories[object_id]),
                "group": group,
            }
            for object_id in selected[group]
            for rgb, grasp in groups[group][object_id]
        ]
        rows.sort(key=lambda row: row["sample_path"])
        for subset, objects in (("train", train), ("test", test)):
            part = [row for row in rows if row["object_id"] in objects]
            write_csv(output / f"{group}_{subset}.csv", part)
            print(f"{group} {subset}: {len(objects)} objects, {len(part)} scenes")
    print(f"CSV output: {output}")
    print(f"Excluded objects: {dict(exclusions)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Extracted Jacquard V2 root")
    parser.add_argument("--metadata", type=Path, required=True, help="ShapeNetSem v0 metadata.csv")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON split definition")
    args = parser.parse_args()
    generate(
        args.config.expanduser().resolve(strict=True),
        args.dataset.expanduser().resolve(strict=True),
        args.metadata.expanduser().resolve(strict=True),
        DEFAULT_OUTPUT_ROOT,
    )


if __name__ == "__main__":
    main()
