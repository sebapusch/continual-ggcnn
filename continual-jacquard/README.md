# Continual Jacquard V2 splits

Use one extracted original dataset at `/scratch/$USER/Jacquard_V2`.
It contains the `Jacquard_Dataset_0` through `Jacquard_Dataset_11` partitions
with object folders and their scene files. A root containing object folders
directly also works when the CSVs were generated from that layout. Both CSV
paths are relative to the same dataset root. The trainer checks both paths
and, for depth input, the matching `_perfect_depth.tiff` before training.
ShapeNetSem metadata is needed for generation only.

The [subdistribution experiments](EXPERIMENTS.md) define four additional
sequences for affordance, gripper width, silhouette complexity, and visible pose.

## Geometry sequence

Use `splits-shapes` and train in the order
`slabs rods round_bodies open_rims`. Inspection used ShapeNetSem v0
`category` and `aligned.dims` for the Jacquard IDs and a five-object sample of
original RGB scenes from each of ten labels. Phone and book scenes showed
flat faces, including books resting on an edge. Pencil and knife scenes
showed a dominant axis, with handles and blades giving different local widths.
Can and bottle scenes showed rounded sides and sometimes a narrow neck.
Bowl, cup, and plate scenes showed rims with different degrees of visibility
and sometimes contents. Mug handles motivated excluding mug labels even when
a model also has a candidate label.

An object first needs a normalized label in exactly one group in the
[geometry category mapping](geometry_category_mapping.json). A match in more
than one group is ambiguous and excludes the object. Candidate objects with
`Mug`, `Pan`, or `Teapot` labels are excluded for possible handles. The
group then checks the following ratios of three finite positive aligned mesh
dimensions sorted as short, middle, and long.

| Task | ShapeNetSem labels | Dimension gate | Expected grasp geometry |
| --- | --- | --- | --- |
| slabs | Book, Calculator, CellPhone, Keyboard | middle / short ≥ 2.5 and long / middle ≤ 3 | Broad face with thin opposing edges |
| rods | Knife, Pen, Pencil, Sword, Toothbrush | long / middle ≥ 4 | Narrow transverse grasps along a dominant axis |
| round_bodies | Bottle, Candle, PillBottle, SodaCan, WineBottle | middle / short ≤ 1.35 and 1.25 ≤ long / middle ≤ 5 | Curved sides with variation at shoulders and necks |
| open_rims | Bowl, Cup, FoodPlate | long / middle ≤ 1.45 | Rim or lip with roughly round footprint expected from the label |

The order starts with planar edges, moves to long narrow objects, and ends
with two curved families. Adjacent families can present similar local depth
edges with different useful grasp directions, widths, or grasp locations.
The semantic sequence mixes geometry within each task, so concentrating
these differences by task may increase interference during sequential
training. This is a hypothesis. Compare per-task held-out IoU over the
sequence with the jointly trained baseline. A controlled comparison against
the semantic sequence also needs matched training budgets and attention to
its different object pool and holdout sizes.

Training applies random quarter turns and isotropic zoom sampled from
`[0.5, 1.0)`. The assignment uses sorted mesh dimension ratios and labels, so
absolute angle and rendered pixel size play no role. Zoom can crop visible
geometry. Pose, occlusion, contents, mesh misalignment, and label noise can
also make a thin face, rim, or neck hard to see. The rules are proxies for
geometry. They do not measure gripper affordances or establish that a cup is
handle-free, a plate is empty, or a mesh cross section is circular. Different
object IDs can represent near-duplicate models.

### Regenerate

Run from the cluster checkout with Python 3.10 or newer.

```bash
cd /scratch/s5488079/continual-ggcnn
dataset=/scratch/s5488079/Jacquard_V2
metadata=/projects/s5488079/ShapeNetSem-backup/metadata.csv
.venv/bin/python continual-jacquard/split_jacquard_v2_ycb.py \
  --dataset "$dataset" --metadata "$metadata" --geometry --output splits-shapes --seed 0
```

All scenes of each eligible selected object stay together. The smallest
eligible group determines the sample cap. Each group sorts its object IDs
and uses the selection seed to shuffle, then greedily includes whole objects
that fit the cap. A second shuffle of the sorted selected IDs with seed
`2026` assigns `ceil(0.15 × N)` objects to the fixed test CSV. The remaining
objects go into the training CSV. Rows are sorted by sample path. The
trainer further divides the training CSV into training and validation
objects using `--split` and `--seed`.

The inspected snapshot had a cap of 283 scenes per task. It excluded 10,575
unmapped objects (47,822 scenes), 105 outside the dimension gates (466
scenes), and 161 missing metadata (729 scenes). There were no cross-group
label matches, invalid dimensions, or handled-label conflicts among matched
candidates in this snapshot. Unmapped objects include broad or unassigned
labels such as `DrinkingUtensil` alone and handle-heavy categories such as
`Mug`. The shape holdouts are small, so report object counts and treat
differences from a single seed as exploratory.

| Task | Eligible objects | Eligible scenes | Train objects | Train scenes | Test objects | Test scenes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| slabs | 214 | 844 | 56 | 237 | 10 | 46 |
| rods | 133 | 544 | 59 | 240 | 11 | 43 |
| round_bodies | 184 | 913 | 48 | 238 | 9 | 45 |
| open_rims | 73 | 283 | 62 | 241 | 11 | 42 |

### Validate and train

From the same checkout, the commands below use the repository's `.venv`,
one A100 per job, and seed 0. Both modes use batch size 8 and 250 updates per
epoch. Twenty epochs per task in `fine_tune` and eighty total in `multitask`
give 20,000 optimizer updates each. The multitask sampler balances expected
updates per task by sampling with replacement. Epochs and holdout evaluations
in sequential mode cover the tasks seen so far.

```bash
cd /scratch/s5488079/continual-ggcnn
export DATASET_PATH=/scratch/s5488079/Jacquard_V2
export SPLITS_DIR="$PWD/splits-shapes"
export GGCNN_PYTHON="$PWD/.venv/bin/python"
order=(slabs rods round_bodies open_rims)
"$GGCNN_PYTHON" train_ggcnn_continual.py --dataset-path "$DATASET_PATH" \
  --splits-dir "$SPLITS_DIR" --task-order "${order[@]}" --validate-splits

mkdir -p "$PWD/output/shapes"
run_root=$(mktemp -d "$PWD/output/shapes/run.XXXXXXXX")
common=(--dataset-path "$DATASET_PATH" --splits-dir "$SPLITS_DIR"
  --task-order "${order[@]}" --seed 0 --batch-size 8 --batches-per-epoch 250)
fine_tune_job=$(sbatch --parsable --partition=gpumedium --time=1-00:00:00 \
  --output="$run_root/fine_tune-%j.out" dispatch/train_ggcnn_continual.sbatch fine_tune \
  "${common[@]}" --epochs 20 --outdir "$run_root/fine_tune/models" --logdir "$run_root/fine_tune/logs")
multitask_job=$(sbatch --parsable --partition=gpumedium --time=1-00:00:00 \
  --output="$run_root/multitask-%j.out" dispatch/train_ggcnn_continual.sbatch multitask \
  "${common[@]}" --epochs 80 --outdir "$run_root/multitask/models" --logdir "$run_root/multitask/logs")
squeue --jobs="${fine_tune_job%%;*},${multitask_job%%;*}"
```

## Semantic sequence

The default order remains `food kitchen tools tasks`, with CSVs in `splits`.
The [default mapping](shapenetsem_category_mapping.json) uses broad ShapeNetSem
labels and treats Bottle as food packaging. The optional
[YCB object-name mapping](ycb_object_name_mapping.json) was sparser on this
dataset (1,028 eligible scenes and a cap of 205). Supply it with `--mapping`
to a separate output directory. Both use a fixed holdout of
`ceil(0.08 × N)` objects and the same balancing procedure as above.

```bash
.venv/bin/python continual-jacquard/split_jacquard_v2_ycb.py \
  --dataset /scratch/s5488079/Jacquard_V2 \
  --metadata /projects/s5488079/ShapeNetSem-backup/metadata.csv --output splits --seed 0
sbatch dispatch/train_ggcnn_continual.sbatch fine_tune
```

| Task | Eligible scenes | Train objects | Train scenes | Test objects | Test scenes |
| --- | ---: | ---: | ---: | ---: | ---: |
| food | 1,593 | 163 | 766 | 15 | 71 |
| kitchen | 1,045 | 169 | 767 | 15 | 70 |
| tools | 837 | 178 | 764 | 16 | 73 |
| tasks | 1,929 | 178 | 757 | 16 | 80 |

[materialize_splits.py](materialize_splits.py) is an optional export utility
for consumers that need task-specific copies of all five scene files. Its
`--dry-run` option reports planned counts and size. Training reads the
original dataset root directly.
