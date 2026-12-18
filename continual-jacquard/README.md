# YCB-style Jacquard V2 splits

`split_jacquard_v2_ycb.py` joins Jacquard V2 object folder IDs to the
`fullId` and `category` columns of ShapeNetSem v0 `metadata.csv`. It compares
category names after lowercasing and removing punctuation and whitespace.
Both split mappings assign labels to four approximate YCB groups.

- [ShapeNetSem category mapping](shapenetsem_category_mapping.json) is the
  default and the source for the checked-in splits. It uses broad ShapeNetSem
  labels and treats `Bottle` as food packaging.
- [YCB object name mapping](ycb_object_name_mapping.json) is the four-group
  alternative. To use it, pass `--mapping continual-jacquard/ycb_object_name_mapping.json`
  from the repository root. Many of its YCB names are absent from ShapeNetSem
  metadata. On the dataset used below, it yields 1,028 eligible samples and
  205 samples after balancing.

[The full YCB list](full_categories.json) also includes `shapes`. The splitter
requires exactly `food`, `kitchen`, `tools`, and `tasks`.

Run from the repository root with Python 3.9 or newer.

```bash
python continual-jacquard/split_jacquard_v2_ycb.py \
  --dataset /path/to/JacquardV2 \
  --metadata /path/to/ShapeNetSem.v0/metadata.csv \
  --output splits \
  --seed 0
```

The dataset root can contain extracted partition directories such as
`Jacquard_Dataset_0` or the object folders directly. The script finds every
`*_grasps.txt` and its
matching `_RGB.png`. It writes `<task>_train.csv` and `<task>_test.csv` for
each of `food`, `kitchen`, `tools`, and `tasks` (eight files total). The test
files are fixed hold-outs. Each row has `sample_path`, `grasp_path`,
`object_id`, `categories`, and `group`, with paths relative to `--dataset`.

Balancing uses the group with the fewest eligible images as the target. It
selects complete objects with a reproducible shuffle, so different scenes
of one object never leak between groups. Counts may differ by a few images
because objects are kept intact. Unmapped objects, missing metadata, and
objects matching multiple groups are excluded and counted in the console
summary. If any group has no eligible samples, the script stops before
writing CSVs. Adjust the mapping for your experimental definition of each
YCB group and inspect the reported counts before training.

After object selection, the script sorts each task's object IDs and shuffles
them with the fixed split seed `2026`, independent of the `--seed` used for
balancing. It assigns exactly `ceil(0.08 × N)` of the `N` selected objects to
`<task>_test.csv` and the rest to `<task>_train.csv`. Every scene of an object
stays in one file. Rows are sorted by sample path. The script checks that the
two object sets are disjoint and complete, then prints object and sample counts
for each file. Repeating generation with the same inputs and `--seed` gives
the same object IDs and row order. The trainer currently creates an additional
training-only validation split; consuming the fixed test CSV for evaluation is
part of the next protocol task.

The checked-in CSVs were generated with the default ShapeNetSem mapping and
selection seed `0`.

| Task | Eligible samples | Train objects | Train samples | Test objects | Test samples |
| --- | ---: | ---: | ---: | ---: | ---: |
| food | 1,593 | 163 | 766 | 15 | 71 |
| kitchen | 1,045 | 169 | 767 | 15 | 70 |
| tools | 837 | 178 | 764 | 16 | 73 |
| tasks | 1,929 | 178 | 757 | 16 | 80 |

To materialize the listed scenes into group folders, run from the repository root:

```bash
python continual-jacquard/materialize_splits.py \
  --dataset-path /path/to/Jacquard_V2 \
  --splits-dir splits
```

This creates `splits/<group>/Jacquard_Dataset_*/<object_id>/` and copies each
scene listed in either CSV's RGB image, grasp annotations, mask, perfect depth,
and stereo depth. Use `--dry-run` to check file counts and size before copying;
existing files are skipped unless `--overwrite` is given. The trainer accepts
either the original dataset root or the materialized `splits` directory as
`--dataset-path`.
