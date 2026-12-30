# Continual Jacquard V2 splits

The default definition is [affordance.json](split-definitions/affordance.json).
The [three-domain definition](split-definitions/kitchen_tools_goods.json) defines
`kitchenware`, `tools_utensils` and `packaged_goods` in training order.

For the [seed 4 checkpoints](../checkpoints/ktg-seed4/), use the
[frozen pilot CSVs](../splits/kitchen_tools_goods_seed4/). The pilot
balanced individual scenes across labels and reserved 12 test objects and
3 validation objects per domain. The `partition` column distinguishes the
128 training scenes from validation scenes in each train CSV. The stock
trainer re-splits the train CSV, so use the explicit partitions for replication.

The three-domain JSON uses the same labels with a 200-scene cap, a 30%
object holdout and seed 4 for **new whole-object splits**. The stock
generator writes these separately under `splits/kitchen_tools_goods/`.
These settings approximate the pilot size and cannot reproduce its scene selection.

The generator processes tasks in the order they appear under `categories`;
training order is set separately by the trainer's defaults or `--task-order`.
The generator excludes an object if its metadata matches more than one task
or none. All scenes of a selected object stay in the same CSV partition.

The affordance sequence is:

1. `broad_bodies`: boxes, books, and phone-like devices
2. `rims`: bowls, cups, and plates
3. `handles`: handled vessels and pans
4. `thin_protrusions`: utensils and tools with narrow projecting parts

These category labels are proxies for grasp regions. They do not identify
where a successful grasp contacts an object. In particular, a tool assigned
to `thin_protrusions` can also be grasped by its body.

## Generate CSVs from the JSON

The generator needs the extracted original Jacquard V2 dataset and
ShapeNetSem v0 `metadata.csv`. The dataset root can contain
`Jacquard_Dataset_0` through `Jacquard_Dataset_11`, each with object folders.
CSV paths remain relative to this dataset root; the generator copies no
images or annotations.

Run from the repository root:

```bash
uv run python continual-jacquard/split_jacquard_v2.py \
  --dataset /path/to/Jacquard_V2 \
  --metadata /path/to/ShapeNetSem/metadata.csv \
  --config continual-jacquard/split-definitions/affordance.json
```

The JSON filename determines the output directory:
`affordance.json` writes eight files under `splits/affordance/`, one train and
one fixed holdout CSV for each task. These CSVs are committed in the
repository. The generator does not write a summary JSON.

The smallest eligible task or the JSON `scene_cap`, whichever is lower,
limits scenes in each task. Whole objects are shuffled with `selection_seed`
and greedily selected within the cap. A second shuffle of the sorted selected
object IDs with `holdout_seed` assigns
`ceil(test_fraction x selected objects)` to the fixed holdout. The trainer
divides training CSV objects into train and validation subsets using
`--split` and `--seed`.

## Validate and train

Validate the CSVs against the dataset before training:

```bash
uv run python train_ggcnn_continual.py \
  --dataset-path /path/to/Jacquard_V2 \
  --splits-dir splits/affordance \
  --task-order broad_bodies rims handles thin_protrusions \
  --validate-splits
```

The trainer and Slurm dispatcher default to this directory and task order.
Use `dispatch/train_ggcnn_continual.sbatch` for a cluster job, or run the
trainer directly on a local GPU. Training reads the original dataset root
directly.

Previous CSVs for semantic, geometry, width, complexity, and pose sequences
were removed. Their split definitions are not part of this active generator.
