#!/usr/bin/env python3
"""Generate object-disjoint Jacquard affordance, width, silhouette and pose sequences."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from split_jacquard_v2_ycb import (
    GEOMETRY_TEST_FRACTION,
    balance_objects,
    model_id,
    normalize_category,
    read_metadata,
    split_objects,
    write_csv,
)


TASKS = {
    "affordance": ("broad_bodies", "rims", "handles", "thin_protrusions"),
    "width": ("narrow", "medium", "wide"),
    "complexity": ("compact_convex", "concave_branched", "thin_elongated"),
    "pose": ("low_tilt", "mixed_tilt", "high_tilt"),
}
AFFORDANCE_LABELS = {
    "broad_bodies": {"book", "calculator", "cellphone", "cerealbox", "milkcarton", "paperbox", "tissuebox"},
    "rims": {"bowl", "cup", "foodplate"},
    "handles": {"mug", "pan", "teapot", "kettle"},
    "thin_protrusions": {"fork", "spoon", "knife", "toothbrush", "hammer"},
}
FEATURE_OBJECT_LIMIT = 1800
SCENES_PER_SCORE = 3
MAX_SCENES_PER_TASK = 400
MASK_SIZE = 256
FEATURE_NAMES = ("grasp_width_px", "silhouette_solidity", "silhouette_elongation", "surface_tilt_score")
Scene = tuple[Path, Path]


@dataclass(frozen=True)
class ObjectFeatures:
    width: float
    solidity: float
    elongation: float
    surface_tilt: float

    def scores(self) -> tuple[float, ...]:
        return self.width, self.solidity, self.elongation, self.surface_tilt


def discover_original_scenes(dataset: Path) -> dict[str, list[Scene]]:
    """Scan original partitions, checking RGB names in the same directory listing."""
    objects = defaultdict(list)
    for partition in sorted(dataset.glob("Jacquard_Dataset_*")):
        for folder in sorted(partition.iterdir()):
            if not folder.is_dir():
                continue
            with os.scandir(folder) as entries:
                names = {entry.name for entry in entries}
            relative = folder.relative_to(dataset)
            for grasp in sorted(name for name in names if name.endswith("_grasps.txt")):
                rgb = grasp.removesuffix("_grasps.txt") + "_RGB.png"
                if rgb not in names:
                    raise FileNotFoundError(f"Missing RGB file for {folder / grasp}")
                objects[model_id(folder.name)].append((relative / rgb, relative / grasp))
    if not objects:
        raise ValueError(f"No original Jacquard V2 scenes found under {dataset}")
    return objects


def scene_width(grasp: Path) -> float | None:
    widths = []
    with grasp.open() as stream:
        for line in stream:
            fields = line.strip().split(";")
            if len(fields) == 5:
                try:
                    value = float(fields[3])
                except ValueError:
                    continue
                if np.isfinite(value) and value > 0:
                    widths.append(value)
    return median(widths) if widths else None


def scene_features(grasp: Path) -> ObjectFeatures | None:
    prefix = grasp.name.removesuffix("_grasps.txt")
    mask = cv2.imread(str(grasp.with_name(prefix + "_mask.png")), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(grasp.with_name(prefix + "_perfect_depth.tiff")), cv2.IMREAD_UNCHANGED)
    width = scene_width(grasp)
    if mask is None or depth is None or width is None or depth.shape != mask.shape:
        return None

    size = (MASK_SIZE, MASK_SIZE)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    depth = cv2.resize(depth, size, interpolation=cv2.INTER_AREA)
    y, x = np.where(mask)
    if len(x) < 30:
        return None
    xy = np.column_stack((x, y))
    hull = cv2.convexHull(xy.astype(np.int32))
    hull_mask = np.zeros(size, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    solidity = len(x) / int(hull_mask.sum())
    eigenvalues = np.linalg.eigvalsh(np.cov(xy, rowvar=False))
    elongation = float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 0.25)))

    # Mask erosion prevents object/background transitions from driving the score.
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
    interior &= np.isfinite(depth) & (depth > 0)
    dy, dx = np.gradient(depth)
    slope = (np.hypot(dx, dy)[interior] / depth[interior])
    slope = slope[np.isfinite(slope)]
    if slope.size < 12:
        return None
    return ObjectFeatures(width, solidity, elongation, float(np.quantile(slope, 0.75)))


def extract_features(
    dataset: Path, samples: dict[str, list[Scene]], seed: int
) -> tuple[dict[str, ObjectFeatures], int]:
    ids = sorted(samples)
    random.Random(seed).shuffle(ids)
    candidates = ids[:FEATURE_OBJECT_LIMIT]
    def measure_object(object_id: str) -> ObjectFeatures | None:
        scenes = samples[object_id]
        # Up to three evenly spaced scene indices from the sorted complete object.
        count = min(len(scenes), SCENES_PER_SCORE)
        indices = np.linspace(0, len(scenes) - 1, num=count, dtype=int)
        measurements = [scene_features(dataset / scenes[i][1]) for i in indices]
        valid = [item.scores() for item in measurements if item is not None]
        if valid:
            return ObjectFeatures(*(median(values) for values in zip(*valid)))
        return None

    with ThreadPoolExecutor(max_workers=4) as executor:
        features = {
            object_id: measurement
            for object_id, measurement in zip(candidates, executor.map(measure_object, candidates))
            if measurement is not None
        }
    return features, len(candidates)


def thirds(ids: list[str], key) -> tuple[list[str], list[str], list[str]]:
    ordered = sorted(ids, key=lambda object_id: (key(object_id), object_id))
    first, second = len(ordered) // 3, 2 * len(ordered) // 3
    return ordered[:first], ordered[first:second], ordered[second:]


def assign_affordance(samples: dict, categories: dict) -> tuple[dict[str, list[str]], dict]:
    groups = {name: [] for name in TASKS["affordance"]}
    exclusions = Counter()
    for object_id in samples:
        labels = {normalize_category(c) for c in categories.get(object_id, ())}
        hits = [group for group, allowed in AFFORDANCE_LABELS.items() if labels & allowed]
        if len(hits) == 1:
            groups[hits[0]].append(object_id)
        else:
            exclusions["ambiguous" if hits else "unmapped"] += 1
    return groups, dict(exclusions)


def object_family(categories: tuple[str, ...]) -> str | None:
    labels = (normalize_category(category) for category in categories if not category.startswith("_"))
    return next((label for label in labels if label), None)


def assign_pose(features: dict[str, ObjectFeatures], categories: dict, seed: int) -> tuple[dict[str, list[str]], dict]:
    strata = defaultdict(list)
    exclusions = Counter()
    for object_id in features:
        family = object_family(categories.get(object_id, ()))
        if family is None:
            exclusions["no_family"] += 1
        else:
            strata[family].append(object_id)
    groups = {name: [] for name in TASKS["pose"]}
    rng = random.Random(seed)
    for _, family_ids in sorted(strata.items()):
        if len(family_ids) < 9:
            exclusions["family_below_nine_objects"] += len(family_ids)
            continue
        bins = thirds(family_ids, lambda obj: features[obj].surface_tilt)
        count = min(map(len, bins))
        exclusions["unpaired_family_objects"] += len(family_ids) - len(bins) * count
        for group, ids in zip(groups, bins):
            rng.shuffle(ids)
            groups[group].extend(ids[:count])
    return groups, dict(exclusions)


def balance_pose(groups: dict[str, list[str]], samples: dict, target: int, seed: int) -> dict[str, list[str]]:
    # Equal-sized bins per family were appended in the same order, so each
    # triplet contains one object from the same family in each task.
    triplets = list(zip(*groups.values(), strict=True))
    random.Random(seed).shuffle(triplets)
    selected = {group: [] for group in groups}
    remaining = [target] * len(groups)
    for triplet in triplets:
        counts = [len(samples[obj]) for obj in triplet]
        if all(count <= cap for count, cap in zip(counts, remaining)):
            for selection, obj in zip(selected.values(), triplet):
                selection.append(obj)
            remaining = [cap - count for cap, count in zip(remaining, counts)]
    return selected


def write_sequence(name: str, output: Path, groups: dict[str, list[str]], samples: dict,
                   categories: dict, features: dict[str, ObjectFeatures], exclusions: dict,
                   seed: int) -> None:
    eligible = {group: {obj: samples[obj] for obj in ids} for group, ids in groups.items()}
    totals = {group: sum(map(len, objects.values())) for group, objects in eligible.items()}
    target = min(MAX_SCENES_PER_TASK, *totals.values())
    if name == "pose":
        selected = balance_pose(groups, samples, target, seed)
    else:
        selected = {group: balance_objects(objects, target, seed) for group, objects in eligible.items()}
    if any(len(ids) < 30 for ids in selected.values()):
        raise ValueError(f"{name} needs at least 30 balanced objects per task; eligible scenes: {totals}")

    output.mkdir(parents=True, exist_ok=True)
    family_counts = {}
    summary = {"task_order": list(groups), "scene_cap": target, "exclusions": exclusions, "tasks": {}}
    for group, ids in selected.items():
        train, test = split_objects(ids, GEOMETRY_TEST_FRACTION)
        rows = [
            {"sample_path": rgb.as_posix(), "grasp_path": grasp.as_posix(), "object_id": obj,
             "categories": ",".join(categories.get(obj, ())), "group": group}
            for obj in ids for rgb, grasp in samples[obj]
        ]
        rows.sort(key=lambda row: row["sample_path"])
        result = {"eligible_objects": len(eligible[group]), "eligible_scenes": totals[group]}
        for split, objects in (("train", train), ("test", test)):
            part = [row for row in rows if row["object_id"] in objects]
            write_csv(output / f"{group}_{split}.csv", part)
            result[f"{split}_objects"] = len(objects)
            result[f"{split}_scenes"] = len(part)
        if name != "affordance":
            columns = zip(*(features[obj].scores() for obj in ids))
            result["score_min_median_max"] = {
                feature: [round(value, 9) for value in (min(values), median(values), max(values))]
                for feature, values in zip(FEATURE_NAMES, columns)
            }
        if name == "pose":
            family_counts[group] = Counter(object_family(categories[obj]) for obj in ids)
            result["family_counts"] = dict(sorted(family_counts[group].items()))
        summary["tasks"][group] = result
        print(f"{name}/{group}: {result}", flush=True)
    if family_counts:
        assert all(counts == family_counts["low_tilt"] for counts in family_counts.values())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dataset = args.dataset.expanduser().resolve(strict=True)
    samples = discover_original_scenes(dataset)
    print(f"Discovered {len(samples)} objects in the original dataset.", flush=True)
    categories, _ = read_metadata(args.metadata, geometry=False)

    affordance, excluded = assign_affordance(samples, categories)
    write_sequence("affordance", args.output / "affordance", affordance, samples, categories, {}, excluded, args.seed)
    features, candidates = extract_features(dataset, samples, args.seed)
    exclusions = {"outside_feature_sample": len(samples) - candidates, "no_valid_scene_score": candidates - len(features)}
    if not features:
        raise ValueError("No valid width, silhouette and depth scores")
    object_ids = list(features)
    width = dict(zip(TASKS["width"], thirds(object_ids, lambda obj: features[obj].width)))
    write_sequence("width", args.output / "width", width, samples, categories, features, exclusions, args.seed)

    by_elongation = sorted(object_ids, key=lambda obj: (features[obj].elongation, obj))
    thin_start = 2 * len(by_elongation) // 3
    by_solidity = sorted(by_elongation[:thin_start], key=lambda obj: (features[obj].solidity, obj))
    mid = len(by_solidity) // 2
    complexity = dict(zip(TASKS["complexity"], (by_solidity[mid:], by_solidity[:mid], by_elongation[thin_start:])))
    write_sequence("complexity", args.output / "complexity", complexity, samples, categories, features, exclusions, args.seed)

    pose, excluded = assign_pose(features, categories, args.seed)
    write_sequence("pose", args.output / "pose", pose, samples, categories, features, exclusions | excluded, args.seed)


if __name__ == "__main__":
    main()
