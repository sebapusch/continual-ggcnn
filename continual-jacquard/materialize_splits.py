from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path


SAMPLE_SUFFIXES = (
    "_RGB.png",
    "_grasps.txt",
    "_mask.png",
    "_perfect_depth.tiff",
    "_stereo_depth.tiff",
)


@dataclass(frozen=True)
class CopyItem:
    source: Path
    destination: Path
    size: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy Jacquard V2 scenes listed in split CSVs into group folders"
    )
    parser.add_argument("--dataset-path", type=Path, required=True, help="Extracted Jacquard V2 root")
    parser.add_argument("--splits-dir", type=Path, default=Path(__file__).with_name("splits"))
    parser.add_argument("--output-dir", type=Path, help="Destination root (default: --splits-dir)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing copied files")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and print counts only")
    return parser.parse_args()


def relative_path(value: str, csv_path: Path) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative path in {csv_path}: {value!r}")
    return path


def read_samples(splits_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for csv_path in sorted(splits_dir.glob("*_train.csv")) + sorted(splits_dir.glob("*_test.csv")):
        group = csv_path.stem.rsplit("_", 1)[0]
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"sample_path", "grasp_path", "group"}
            if not reader.fieldnames or not required <= set(reader.fieldnames):
                raise ValueError(f"Missing required columns in {csv_path}")
            samples: list[Path] = []
            for row in reader:
                if row["group"] != group:
                    raise ValueError(f"Group {row['group']!r} does not match {csv_path.name}")
                grasp = relative_path(row["grasp_path"], csv_path)
                if not grasp.name.endswith("_grasps.txt"):
                    raise ValueError(f"Unexpected grasp filename in {csv_path}: {grasp}")
                rgb = grasp.with_name(grasp.name.removesuffix("_grasps.txt") + "_RGB.png")
                if relative_path(row["sample_path"], csv_path) != rgb:
                    raise ValueError(f"RGB and grasp paths differ in {csv_path}: {grasp}")
                samples.append(grasp)
        if not samples:
            raise ValueError(f"No samples in {csv_path}")
        if len(samples) != len(set(samples)):
            raise ValueError(f"Duplicate samples in {csv_path}")
        groups.setdefault(group, []).extend(samples)
    if not groups:
        raise ValueError(f"No split CSV files found in {splits_dir}")
    for group, samples in groups.items():
        if len(samples) != len(set(samples)):
            raise ValueError(f"Duplicate samples across train and test for {group}")
    return groups


def build_copy_plan(
    groups: dict[str, list[Path]], dataset_path: Path, output_dir: Path
) -> list[CopyItem]:
    plan: list[CopyItem] = []
    for group, grasps in groups.items():
        for grasp in grasps:
            scene_prefix = grasp.name.removesuffix("_grasps.txt")
            for suffix in SAMPLE_SUFFIXES:
                relative_file = grasp.with_name(scene_prefix + suffix)
                source = dataset_path / relative_file
                if not source.is_file():
                    raise FileNotFoundError(f"Missing file for {group}: {source}")
                plan.append(CopyItem(source, output_dir / group / relative_file, source.stat().st_size))
    return plan


def copy_files(plan: list[CopyItem], overwrite: bool) -> tuple[int, int]:
    copied = 0
    skipped = 0
    for item in plan:
        if item.destination.exists() and not overwrite:
            if item.destination.stat().st_size != item.size:
                raise FileExistsError(f"Existing file differs in size: {item.destination}; use --overwrite")
            skipped += 1
            continue
        item.destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, item.destination)
        copied += 1
    return copied, skipped


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset_path.expanduser().resolve(strict=True)
    splits_dir = args.splits_dir.expanduser().resolve(strict=True)
    output_dir = (args.output_dir or splits_dir).expanduser().resolve()
    if output_dir == dataset_path or dataset_path in output_dir.parents:
        raise ValueError("Output directory must not be inside the source dataset")

    groups = read_samples(splits_dir)
    plan = build_copy_plan(groups, dataset_path, output_dir)
    for group, samples in groups.items():
        print(f"{group}: {len(samples)} scenes, {len(samples) * len(SAMPLE_SUFFIXES)} files")
    if args.dry_run:
        print(f"Dry run: {len(plan)} files, {sum(item.size for item in plan):,} bytes")
        return
    copied, skipped = copy_files(plan, args.overwrite)
    print(f"Copied {copied} files; skipped {skipped} existing files into {output_dir}")


if __name__ == "__main__":
    main()
