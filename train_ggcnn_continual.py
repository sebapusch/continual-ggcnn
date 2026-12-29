from __future__ import annotations

import argparse
import csv
import datetime
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
import wandb
from torch import Tensor, nn
from torch.optim import Adam, Optimizer
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from models import get_network
from models.common import post_process_output
from utils.data.grasp_data import GraspDatasetBase
from utils.data.jacquard_data import JacquardDataset
from utils.dataset_processing import evaluation


TASK_ORDER = ("broad_bodies", "rims", "handles", "thin_protrusions")


@dataclass(frozen=True)
class Sample:
    rgb_path: Path
    grasp_path: Path
    object_id: str

    @property
    def depth_path(self) -> Path:
        return self.grasp_path.with_name(
            self.grasp_path.name.removesuffix("_grasps.txt") + "_perfect_depth.tiff"
        )


@dataclass(frozen=True)
class Task:
    name: str
    train_samples: list[Sample]
    val_samples: list[Sample]
    holdout_samples: list[Sample]


@dataclass(frozen=True)
class TaskSource:
    name: str
    csv_path: Path
    holdout_csv_path: Path


@dataclass
class Metrics:
    loss: float
    losses: dict[str, float]
    correct: int = 0
    total: int = 0

    @property
    def iou(self) -> float:
        return self.correct / self.total if self.total else 0.0


class CsvJacquardDataset(JacquardDataset):
    def __init__(
        self, samples: list[Sample], use_depth: bool, use_rgb: bool, augment: bool, random_zoom: bool = True
    ) -> None:
        GraspDatasetBase.__init__(
            self,
            include_depth=use_depth,
            include_rgb=use_rgb,
            random_rotate=augment,
            random_zoom=augment and random_zoom,
        )
        self.grasp_files = [str(sample.grasp_path) for sample in samples]
        self.depth_files = [str(sample.depth_path) for sample in samples]
        self.rgb_files = [str(sample.rgb_path) for sample in samples]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GG-CNN on a sequence of Jacquard tasks")
    parser.add_argument("--dataset-path", type=Path, required=True, help="Extracted Jacquard V2 root")
    parser.add_argument("--splits-dir", type=Path, default=Path(__file__).with_name("splits") / "affordance")
    parser.add_argument(
        "--validate-splits", action="store_true", help="Check all requested CSVs and dataset paths, then exit"
    )
    parser.add_argument(
        "--task-order", nargs="+", default=list(TASK_ORDER), help="CSV stems in training order"
    )
    parser.add_argument("--network", default="ggcnn", help="Network name in models")
    parser.add_argument(
        "--mode", choices=("fine_tune", "continual", "multitask"), default="fine_tune",
        help="Training method (continual is an alias for fine_tune)",
    )
    parser.add_argument("--use-depth", type=int, choices=(0, 1), default=1)
    parser.add_argument("--use-rgb", type=int, choices=(0, 1), default=0)
    parser.add_argument("--split", type=float, default=0.9, help="Fraction of objects used for training")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--no-random-zoom", action="store_true", help="Preserve the training scene's pixel scale")
    parser.add_argument("--run-label", help="Prefix the run's checkpoint and W&B run names")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Epochs per task in fine_tune mode; total epochs in multitask mode",
    )
    parser.add_argument("--batches-per-epoch", type=int, default=1000)
    parser.add_argument("--val-batches", type=int, default=250)
    parser.add_argument("--outdir", type=Path, default=Path("output/models"))
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"), help="Local W&B files")
    parser.add_argument("--wandb-project", default="continual-ggcnn")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if not 0 < args.split < 1:
        parser.error("--split must be between 0 and 1")
    if not args.use_depth and not args.use_rgb:
        parser.error("enable --use-depth or --use-rgb")
    if any(value <= 0 for value in (args.batch_size, args.epochs, args.batches_per_epoch, args.val_batches)):
        parser.error("batch size, epochs, and batch counts must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if len(args.task_order) != len(set(args.task_order)):
        parser.error("--task-order cannot contain duplicate tasks")
    if args.run_label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_label):
        parser.error("--run-label must start with an alphanumeric character and contain only letters, digits, _ or -")
    return args


def load_task_sequence(
    sources: list[TaskSource], dataset_root: Path, split: float, seed: int, use_depth: bool
) -> list[Task]:
    dataset_root = dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Missing original Jacquard V2 root: {dataset_root}")
    tasks: list[Task] = []
    seen_objects: set[str] = set()
    for source in sources:
        name = source.name
        rows = read_task_rows(source.csv_path, name)
        holdout_rows = read_task_rows(source.holdout_csv_path, name)

        object_ids = sorted({row["object_id"] for row in rows})
        if len(object_ids) < 2:
            raise ValueError(f"Task {name} needs at least two objects for a train/validation split")
        holdout_ids = {row["object_id"] for row in holdout_rows}
        if set(object_ids) & holdout_ids:
            raise ValueError(f"Training and holdout objects overlap for task {name}")
        task_objects = set(object_ids) | holdout_ids
        if seen_objects & task_objects:
            raise ValueError(f"Objects in task {name} also occur in an earlier task")
        seen_objects.update(task_objects)
        random.Random(seed).shuffle(object_ids)
        train_count = max(1, min(len(object_ids) - 1, int(len(object_ids) * split)))
        train_ids = set(object_ids[:train_count])
        samples = make_samples(rows, dataset_root)
        holdout_samples = make_samples(holdout_rows, dataset_root)
        for sample in samples + holdout_samples:
            required = [sample.grasp_path, sample.rgb_path]
            if use_depth:
                required.append(sample.depth_path)
            missing = next((path for path in required if not path.is_file()), None)
            if missing is not None:
                raise FileNotFoundError(f"Missing Jacquard file for task {name}: {missing}")
        train_samples = [sample for sample in samples if sample.object_id in train_ids]
        val_samples = [sample for sample in samples if sample.object_id not in train_ids]
        tasks.append(Task(name, train_samples, val_samples, holdout_samples))
    return tasks


def read_task_rows(csv_path: Path, name: str) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required_fields = {"sample_path", "grasp_path", "object_id", "group"}
        if not reader.fieldnames or not required_fields <= set(reader.fieldnames):
            raise ValueError(f"Missing required columns in {csv_path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No samples in {csv_path}")
    if any(row["group"] != name for row in rows):
        raise ValueError(f"Group in {csv_path} does not match task name {name}")
    if any(not row["object_id"] for row in rows):
        raise ValueError(f"Missing object ID in {csv_path}")
    return rows


def scene_path(dataset_root: Path, value: str, suffix: str) -> Path:
    path = Path(value or "")
    if path.is_absolute() or ".." in path.parts or not path.name.endswith(suffix):
        raise ValueError(f"Expected a relative Jacquard {suffix} path, got {value!r}")
    return dataset_root / path


def make_samples(rows: list[dict[str, str]], dataset_root: Path) -> list[Sample]:
    samples: list[Sample] = []
    for row in rows:
        rgb = scene_path(dataset_root, row["sample_path"], "_RGB.png")
        grasp = scene_path(dataset_root, row["grasp_path"], "_grasps.txt")
        if rgb != grasp.with_name(grasp.name.removesuffix("_grasps.txt") + "_RGB.png"):
            raise ValueError(f"CSV lists RGB and grasp files from different scenes: {rgb}, {grasp}")
        samples.append(Sample(rgb, grasp, row["object_id"]))
    return samples


def make_loaders(
    task: Task, use_depth: bool, use_rgb: bool, batch_size: int, num_workers: int, random_zoom: bool = True
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = CsvJacquardDataset(
        task.train_samples, use_depth, use_rgb, augment=True, random_zoom=random_zoom
    )
    val_dataset = CsvJacquardDataset(
        task.val_samples, use_depth, use_rgb, augment=False
    )
    holdout_dataset = CsvJacquardDataset(
        task.holdout_samples, use_depth, use_rgb, augment=False
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    holdout_loader = DataLoader(holdout_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, holdout_loader


def train_epoch(
    net: nn.Module,
    device: torch.device,
    loader: DataLoader,
    optimizer: Optimizer,
    batches: int,
) -> Metrics:
    net.train()
    totals: dict[str, float] = {}
    total_loss = 0.0
    iterator = iter(loader)
    for batch_index in range(batches):
        try:
            x, y, _, _, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y, _, _, _ = next(iterator)
        loss_data = net.compute_loss(x.to(device), [target.to(device) for target in y])
        optimizer.zero_grad()
        loss_data["loss"].backward()
        optimizer.step()
        total_loss += loss_data["loss"].item()
        for name, loss in loss_data["losses"].items():
            totals[name] = totals.get(name, 0.0) + loss.item()
        if (batch_index + 1) % 100 == 0:
            logging.info("Batch %d/%d: loss %.4f", batch_index + 1, batches, loss_data["loss"].item())
    return Metrics(total_loss / batches, {name: value / batches for name, value in totals.items()})


def validate(net: nn.Module, device: torch.device, loader: DataLoader, max_batches: int | None) -> Metrics:
    net.eval()
    totals: dict[str, float] = {}
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for x, y, indices, rotations, zooms in loader:
            loss_data = net.compute_loss(x.to(device), [target.to(device) for target in y])
            total_loss += loss_data["loss"].item()
            for name, loss in loss_data["losses"].items():
                totals[name] = totals.get(name, 0.0) + loss.item()
            prediction: dict[str, Tensor] = loss_data["pred"]
            quality, angle, width = post_process_output(
                prediction["pos"], prediction["cos"], prediction["sin"], prediction["width"]
            )
            ground_truth = loader.dataset.get_gtbb(indices.item(), rotations.item(), zooms.item())
            correct += int(evaluation.calculate_iou_match(quality, angle, ground_truth, grasp_width=width))
            count += 1
            if max_batches is not None and count >= max_batches:
                break
    average_losses = {name: value / count for name, value in totals.items()}
    return Metrics(total_loss / count, average_losses, correct, count)


class MetricLogger:
    """Log task metrics on task updates and holdout IoU on both update axes."""

    def __init__(self, run: wandb.sdk.wandb_run.Run) -> None:
        self.run = run
        self.defined: set[str] = set()
        self.run.define_metric("global_step")

    def log_task(self, task: str, task_step: int, metrics: dict[str, float]) -> None:
        step_key = f"{task}/step"
        if step_key not in self.defined:
            self.run.define_metric(step_key)
            self.defined.add(step_key)
        for key in metrics:
            if key not in self.defined:
                self.run.define_metric(key, step_metric=step_key)
                self.defined.add(key)
        self.run.log({step_key: task_step, **metrics})

    def log_holdout(
        self, training_task: str, evaluated_task: str, global_step: int, task_step: int, iou: float
    ) -> None:
        global_key = f"/holdout/{evaluated_task}"
        task_key = f"{training_task}/holdout/{evaluated_task}"
        task_step_key = f"{training_task}/step"
        if global_key not in self.defined:
            self.run.define_metric(global_key, step_metric="global_step")
            self.defined.add(global_key)
        if task_key not in self.defined:
            self.run.define_metric(task_key, step_metric=task_step_key)
            self.defined.add(task_key)
        self.run.log({
            "global_step": global_step,
            task_step_key: task_step,
            global_key: iou,
            task_key: iou,
        })


def log_train_metrics(logger: MetricLogger, task: str, task_step: int, train: Metrics) -> None:
    logger.log_task(task, task_step, {
        f"{task}/loss/train": train.loss,
        **{f"{task}/train/{name}": value for name, value in train.losses.items()},
    })


def log_validation_metrics(
    logger: MetricLogger,
    training_task: str,
    evaluated_task: str,
    task_step: int,
    val: Metrics,
) -> None:
    prefix = f"{training_task}/validation/{evaluated_task}"
    logger.log_task(training_task, task_step, {
        f"{prefix}/loss": val.loss,
        f"{prefix}/iou": val.iou,
        **{f"{prefix}/{name}": value for name, value in val.losses.items()},
    })


def log_holdout_iou(
    logger: MetricLogger,
    holdout_file: TextIO,
    training_task: str,
    evaluated_task: str,
    epoch: int,
    global_step: int,
    task_step: int,
    metrics: Metrics,
) -> None:
    logger.log_holdout(training_task, evaluated_task, global_step, task_step, metrics.iou)
    csv.writer(holdout_file).writerow([
        training_task, epoch + 1, evaluated_task, global_step, task_step,
        metrics.correct, metrics.total, metrics.iou,
    ])


def run_task(
    task: Task,
    task_index: int,
    task_count: int,
    net: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    train_loader: DataLoader,
    validation_loaders: dict[str, DataLoader],
    holdout_loaders: dict[str, DataLoader],
    epochs: int,
    batches_per_epoch: int,
    val_batches: int,
    best_checkpoint: Path,
    final_checkpoint: Path,
    logger: MetricLogger,
    holdout_file: TextIO,
) -> None:
    logging.info("Task %d/%d: %s (%d train, %d validation samples)",
                 task_index, task_count, task.name, len(task.train_samples), len(task.val_samples))
    best_iou = -1.0
    for epoch in range(epochs):
        logging.info("Task %s, epoch %d/%d", task.name, epoch + 1, epochs)
        train = train_epoch(net, device, train_loader, optimizer, batches_per_epoch)
        task_step = (epoch + 1) * batches_per_epoch
        global_step = ((task_index - 1) * epochs + epoch + 1) * batches_per_epoch
        log_train_metrics(logger, task.name, task_step, train)
        results: list[Metrics] = []
        for evaluated_task, loader in validation_loaders.items():
            val = validate(net, device, loader, val_batches)
            results.append(val)
            log_validation_metrics(logger, task.name, evaluated_task, task_step, val)
            logging.info(
                "Validation on %s: %d/%d correct, IoU %.4f, loss %.4f",
                evaluated_task, val.correct, val.total, val.iou, val.loss,
            )
        mean_iou = sum(result.iou for result in results) / len(results)
        mean_loss = sum(result.loss for result in results) / len(results)
        logger.log_task(task.name, task_step, {
            f"{task.name}/validation/average/iou": mean_iou,
            f"{task.name}/validation/average/loss": mean_loss,
        })
        logging.info("Average validation across seen tasks: IoU %.4f, loss %.4f", mean_iou, mean_loss)
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(net.state_dict(), best_checkpoint)
        for evaluated_task, loader in holdout_loaders.items():
            holdout = validate(net, device, loader, None)
            log_holdout_iou(
                logger, holdout_file, task.name, evaluated_task, epoch, global_step, task_step, holdout
            )
            logging.info("Holdout on %s: %d/%d correct, IoU %.4f",
                         evaluated_task, holdout.correct, holdout.total, holdout.iou)
        holdout_file.flush()
    torch.save(net.state_dict(), final_checkpoint)


def train_continual(
    network: nn.Module,
    optimizer: Optimizer,
    sequence: list[Task],
    logger: MetricLogger,
    device: torch.device,
    use_depth: bool,
    use_rgb: bool,
    batch_size: int,
    num_workers: int,
    epochs: int,
    batches_per_epoch: int,
    val_batches: int,
    save_dir: Path,
    holdout_file: TextIO,
    random_zoom: bool = True,
) -> None:
    seen_validation_loaders: dict[str, DataLoader] = {}
    seen_holdout_loaders: dict[str, DataLoader] = {}
    for task_index, task in enumerate(sequence, start=1):
        train_loader, val_loader, holdout_loader = make_loaders(
            task, use_depth, use_rgb, batch_size, num_workers, random_zoom
        )
        seen_validation_loaders[task.name] = val_loader
        seen_holdout_loaders[task.name] = holdout_loader
        run_task(
            task,
            task_index,
            len(sequence),
            network,
            optimizer,
            device,
            train_loader,
            dict(seen_validation_loaders),
            dict(seen_holdout_loaders),
            epochs,
            batches_per_epoch,
            val_batches,
            save_dir / f"{task_index}_best.pt",
            save_dir / f"{task_index}_final.pt",
            logger,
            holdout_file,
        )


def train_multitask(
    network: nn.Module,
    optimizer: Optimizer,
    sequence: list[Task],
    logger: MetricLogger,
    device: torch.device,
    use_depth: bool,
    use_rgb: bool,
    batch_size: int,
    num_workers: int,
    epochs: int,
    batches_per_epoch: int,
    val_batches: int,
    seed: int,
    best_checkpoint: Path,
    final_checkpoint: Path,
    holdout_file: TextIO,
    random_zoom: bool = True,
) -> None:
    train_datasets: list[CsvJacquardDataset] = []
    validation_loaders: dict[str, DataLoader] = {}
    holdout_loaders: dict[str, DataLoader] = {}
    for task in sequence:
        train_loader, val_loader, holdout_loader = make_loaders(
            task, use_depth, use_rgb, batch_size, num_workers, random_zoom
        )
        train_datasets.append(train_loader.dataset)
        validation_loaders[task.name] = val_loader
        holdout_loaders[task.name] = holdout_loader

    # Sample a task uniformly, then a sample uniformly within that task.
    weights = torch.cat([
        torch.full((len(dataset),), 1.0 / len(dataset), dtype=torch.double)
        for dataset in train_datasets
    ])
    sampler = WeightedRandomSampler(
        weights,
        num_samples=batch_size * batches_per_epoch,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        ConcatDataset(train_datasets), batch_size=batch_size, sampler=sampler,
        num_workers=num_workers,
    )

    best_iou = -1.0
    for epoch in range(epochs):
        logging.info("Multitask epoch %d/%d", epoch + 1, epochs)
        train = train_epoch(network, device, train_loader, optimizer, batches_per_epoch)
        task_step = (epoch + 1) * batches_per_epoch
        log_train_metrics(logger, "multitask", task_step, train)
        results: list[Metrics] = []
        for task_name, val_loader in validation_loaders.items():
            val = validate(network, device, val_loader, val_batches)
            results.append(val)
            log_validation_metrics(logger, "multitask", task_name, task_step, val)
            logging.info(
                "Validation on %s: %d/%d correct, IoU %.4f, loss %.4f",
                task_name, val.correct, val.total, val.iou, val.loss,
            )
        mean_iou = sum(result.iou for result in results) / len(results)
        mean_loss = sum(result.loss for result in results) / len(results)
        logger.log_task("multitask", task_step, {
            "multitask/validation/average/iou": mean_iou,
            "multitask/validation/average/loss": mean_loss,
        })
        logging.info("Average validation: IoU %.4f, loss %.4f", mean_iou, mean_loss)
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(network.state_dict(), best_checkpoint)
        for task_name, holdout_loader in holdout_loaders.items():
            holdout = validate(network, device, holdout_loader, None)
            log_holdout_iou(
                logger, holdout_file, "multitask", task_name, epoch, task_step, task_step, holdout
            )
            logging.info("Holdout on %s: %d/%d correct, IoU %.4f",
                         task_name, holdout.correct, holdout.total, holdout.iou)
        holdout_file.flush()
    torch.save(network.state_dict(), final_checkpoint)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    sources = [
        TaskSource(
            name,
            args.splits_dir / f"{name}_train.csv",
            args.splits_dir / f"{name}_test.csv",
        )
        for name in args.task_order
    ]
    tasks = load_task_sequence(
        sources, args.dataset_path, args.split, args.seed, bool(args.use_depth)
    )
    if args.validate_splits:
        for task in tasks:
            logging.info(
                "%s: %d train, %d validation, %d holdout samples",
                task.name, len(task.train_samples), len(task.val_samples), len(task.holdout_samples),
            )
        return
    method = "fine_tune" if args.mode == "continual" else args.mode
    run_name = f"{method}_{args.seed}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if args.run_label:
        run_name = f"{args.run_label}_{run_name}"

    save_dir = args.outdir / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    input_channels = args.use_depth + 3 * args.use_rgb
    net = get_network(args.network)(input_channels=input_channels).to(device)
    optimizer = Adam(net.parameters(), args.lr)
    logging.info("Training on %s; task order: %s", device, ", ".join(task.name for task in tasks))
    args.wandb_dir.mkdir(parents=True, exist_ok=True)
    with (
        wandb.init(
            project=args.wandb_project, name=run_name, dir=str(args.wandb_dir),
            mode=args.wandb_mode,
            config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        ) as run,
        (save_dir / "holdout_iou.csv").open("w", newline="", encoding="utf-8") as holdout_file,
    ):
        logger = MetricLogger(run)
        csv.writer(holdout_file).writerow(
            ["training_task", "epoch", "holdout_task", "global_step", "task_step", "correct", "total", "iou"]
        )
        if method == "fine_tune":
            train_continual(
                net, optimizer, tasks, logger, device,
                bool(args.use_depth), bool(args.use_rgb), args.batch_size, args.num_workers,
                args.epochs, args.batches_per_epoch, args.val_batches, save_dir, holdout_file,
                random_zoom=not args.no_random_zoom,
            )
        else:
            train_multitask(
                net, optimizer, tasks, logger, device,
                bool(args.use_depth), bool(args.use_rgb), args.batch_size, args.num_workers,
                args.epochs, args.batches_per_epoch, args.val_batches, args.seed,
                save_dir / "best.pt", save_dir / "final.pt", holdout_file,
                random_zoom=not args.no_random_zoom,
            )


if __name__ == "__main__":
    main()
