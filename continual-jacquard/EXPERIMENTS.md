# Jacquard subdistribution experiments

These are four independent sequential runs on original Jacquard V2. Each
uses seed 0, depth input, batch size 8, 25 epochs per task, and 1,000 optimizer
updates per epoch. This gives affordance 100,000 updates over four tasks and
each three-task sequence 75,000 updates. The metrics include per-task
validation width loss and fixed-holdout grasp success throughout the sequence.
The original geometry and semantic sequences use their own split files.

| Experiment | Task order | Assignment |
| --- | --- | --- |
| Grasp affordance | Broad bodies → rims → handles → thin protrusions | An object needs a ShapeNetSem label from exactly one candidate group. Boxes, books and phone-like devices, bowls and cups, handled vessels, and utensils or tools with narrow projecting parts are the respective proxies. The generator lists the full mapping. |
| Required gripper width | Narrow → medium → wide | Rank objects by the median of scene medians of grasp opening in pixels, the fourth Jacquard annotation field. Split the ranked list into thirds and break ties with the object ID. |
| Geometric complexity | Compact convex → concave or branched → thin elongated | Put the top third by silhouette elongation in thin elongated. Divide the rest by silhouette solidity. The higher half is compact convex. The lower half is concave or branched. |
| Visible pose | Low tilt → mixed tilt → high tilt | Rank objects within each primary ShapeNetSem family by visible surface gradient and divide into thirds. Select one object from each third in matched triplets, so all three tasks contain the same families in the same object counts before the train/test split. |

Affordance labels describe likely grasp regions and do not identify which
region the successful grasp actually contacts. Objects with conflicting
candidate labels are excluded. The thin group contains objects such as knives,
hammers and toothbrushes that can also be grasped by their bodies. Changes in
holdout success alone cannot establish that the model switched where it grasps.

For the numeric sequences, a seed-0 shuffle of sorted object IDs selects up
to 1,800 candidate objects. Up to three evenly spaced scene indices per object
provide measurement inputs. Object-level scores are the medians of valid scene
scores. An object without valid width, mask and depth measurements is excluded
from that candidate pool. Once an object is selected, all of its original
scenes enter its task, including poses that differ from its representative
scenes. Silhouette solidity is foreground area divided by convex-hull area.
Elongation is the ratio of major to minor standard deviations of foreground
coordinates. Both use a 256×256 binary mask. These are silhouette measures.
They provide no direct label for articulated objects.

The pose score is the 75th percentile of the magnitude of the 256×256
perfect-depth gradient divided by local depth, measured inside an eroded
object mask. It measures visible depth variation after a proxy scale
normalization. Shape, pose and self-occlusion can each affect it. The pose
bins are relative within family. Missing family labels and families with
fewer than nine measured objects are excluded. The pose experiment keeps
object sets disjoint across tasks and matches families, so it tests a
view-related domain shift across objects within shared families.

Tasks use up to 400 scenes each, or the smallest eligible group size if lower.
Selection shuffles whole objects before fitting them to this cap. Pose
selection fits same-family triplets and can leave larger differences in scene
counts. Each task holds out `ceil(0.15 × N)` selected objects using seed 2026.
The trainer creates an additional validation split using only its training
CSV. A row is always relative to the original dataset root. Reports in each
split directory record actual counts, score ranges, and exclusions.

| Experiment | Selected objects | Selected scenes | Held-out objects |
| --- | ---: | ---: | ---: |
| Affordance | 319 | 1,422 | 51 |
| Width | 267 | 1,200 | 41 |
| Complexity | 265 | 1,200 | 41 |
| Pose | 270 | 1,181 | 42 |

The selected objects' median width scores are 43.5, 96.75, and 148.5 pixels.
The low-, mixed-, and high-tilt tasks contain matching object counts from 25
families. The reports give their measured score distributions.

Training keeps random quarter turns for all four experiments. These preserve
the width and the geometry statistics used for assignment. Width training
uses `--no-random-zoom` because changing pixel scale would blur the width bins.
The other experiments retain the existing zoom augmentation, which can crop
context and change which features are visible. Width scores describe rendered
pixel openings and can reflect render scale and pose. They do not measure
physical gripper apertures. The distinct assignments, task counts, and zoom
settings matter when interpreting comparisons across experiments.

## Regeneration and dispatch

```bash
cd /scratch/s5488079/continual-ggcnn
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  continual-jacquard/split_jacquard_v2_experiments.py \
  --dataset /scratch/s5488079/Jacquard_V2 \
  --metadata /projects/s5488079/ShapeNetSem-backup/metadata.csv \
  --output splits-experiments --seed 0
```

For each run, read `task_order` in its `summary.json` and pass the identifiers
in that order. This example submits the width sequence. Use
`--no-random-zoom` for width only. Each label prefixes a run directory under
`output/models` and `tensorboard`, the existing checkpoint and log roots.

```bash
sbatch --parsable --job-name=ggcnn-width dispatch/train_ggcnn_continual.sbatch fine_tune \
  --dataset-path /scratch/s5488079/Jacquard_V2 \
  --splits-dir /scratch/s5488079/continual-ggcnn/splits-experiments/width \
  --task-order narrow medium wide --seed 0 --epochs 25 --batches-per-epoch 1000 \
  --batch-size 8 --run-label width --no-random-zoom
```

## Broad bodies, handles, and open rims

The `bodies_handles_rims` sequence tests for forgetting across two successive
changes in likely grasp location. It links the original broad-body and handle
CSVs from affordance and the open-rim CSVs from geometry. The three tasks have
disjoint object IDs and preserve the original fixed holdouts. Training uses
the same quarter-turn and zoom augmentation as both parent runs. The CSVs
contain 357, 357, and 283 scenes respectively. The run gives each task
25,000 optimizer updates.

For each earlier task, take its mean holdout success over the last five epochs
of its own phase as the reference. Subtract the mean over the last five epochs
of the next phase and, for broad bodies, again of the final phase. Report these
three differences separately and their mean so a final-phase drop is visible
alongside the first transition.

```bash
cd /scratch/s5488079/continual-ggcnn
sbatch --parsable --partition=gpumedium --time=1-00:00:00 --job-name=ggcnn-bodies-handles-rims \
  dispatch/train_ggcnn_continual.sbatch fine_tune \
  --dataset-path /scratch/s5488079/Jacquard_V2 \
  --splits-dir "$PWD/splits-experiments/bodies_handles_rims" \
  --task-order broad_bodies handles open_rims --seed 0 --epochs 25 --batches-per-epoch 1000 \
  --batch-size 8 --run-label bodies_handles_rims
```

## Thin protrusions, open rims, and broad bodies

The `protrusions_rims_bodies` sequence uses the thin-protrusion and broad-body
CSVs from affordance and the open-rim CSVs from geometry. All three source
tasks have disjoint object IDs and preserve the original fixed holdouts.

| Task | ShapeNetSem labels represented | Train objects | Held-out objects |
| --- | --- | ---: | ---: |
| Thin protrusions | Fork, Hammer, Knife, Spoon, Toothbrush | 63 | 12 |
| Open rims | Bowl, Cup, FoodPlate | 62 | 11 |
| Broad bodies | Book, Calculator, CellPhone, CerealBox, MilkCarton, PaperBox, TissueBox | 68 | 13 |

```bash
cd /scratch/s5488079/continual-ggcnn
sbatch --parsable --partition=gpumedium --time=1-00:00:00 --job-name=ggcnn-protrusions-rims-bodies \
  dispatch/train_ggcnn_continual.sbatch fine_tune \
  --dataset-path /scratch/s5488079/Jacquard_V2 \
  --splits-dir "$PWD/splits-experiments/protrusions_rims_bodies" \
  --task-order thin_protrusions open_rims broad_bodies --seed 0 --epochs 25 --batches-per-epoch 1000 \
  --batch-size 8 --run-label protrusions_rims_bodies
```
