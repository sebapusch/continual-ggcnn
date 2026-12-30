# GG-CNN checkpoints for YCB simulation · seed 4

For the primary comparison load **ft-03-packaged-goods.pt** and **multitask-final.pt**. These are final weights from matched training budgets. Use the intermediate fine-tuning checkpoints to measure retention on the same objects as training progresses.

| File | Training completed | Cumulative updates |
|---|---|---:|
| [initial.pt](initial.pt) | Shared random initialization | 0 |
| [ft-01-kitchenware.pt](ft-01-kitchenware.pt) | Kitchenware | 640 |
| [ft-02-tools-utensils.pt](ft-02-tools-utensils.pt) | Kitchenware → Tools and utensils | 1,280 |
| [ft-03-packaged-goods.pt](ft-03-packaged-goods.pt) | Kitchenware → Tools and utensils → Packaged goods | 1,920 |
| [multitask-final.pt](multitask-final.pt) | All three jointly, shuffled without replacement | 1,920 |

The files are PyTorch state dictionaries with no optimizer state. All models use depth only. The two methods used Adam, batch size 8 and 40 exposures per training scene with 128 Jacquard scenes per domain. The base trainer on this branch does not include the local paired training wrapper. These artifacts are for inference.

## Fetch and verify

From a clone of this repository, with a clean working tree, run

```bash
git fetch origin checkpoints/ktg-seed4
git switch checkpoints/ktg-seed4
(cd checkpoints/ktg-seed4 && sha256sum -c SHA256SUMS)
```

## Inference

Run from the repository root in an environment with PyTorch and scikit-image.

```python
from pathlib import Path
import torch
from models.ggcnn import GGCNN
from models.common import post_process_output

def load_model(filename, device="cpu"):
    path = Path("checkpoints/ktg-seed4") / filename
    model = GGCNN(input_channels=1)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()

model = load_model("ft-03-packaged-goods.pt")
# Shape check only. Replace zeros with a preprocessed depth crop for inference.
depth = torch.zeros(1, 1, 300, 300, dtype=torch.float32)
with torch.inference_mode():
    quality, angle_rad, width_px = post_process_output(*model(depth))
```

For simulation use linear depth in meters, with invalid pixels handled before normalization. Subtract the crop mean, clip to [−1, 1] and resize to 300 × 300, following [Jacquard preprocessing](../../utils/data/jacquard_data.py). Pass one float32 depth frame on the model device. The [postprocessor](../../models/common.py) decodes the double angle and scales the predicted opening to pixels. Convert pixels back through the crop and camera geometry before commanding the robot.

## Evaluation scope

The [proposed mapping](ycb_pilot_objects.csv) lists 26 simulator assets for this three-domain pilot. Resolve the URDF paths relative to the parent of the local ycb_assets directory. Assets are separate. Check the simulator's scale handling before evaluation. The original URDFs specify a 10× mesh scale. Packaged goods are matched by packaging type. There is no exact YCB Pencil in this set.

Use identical isolated objects, poses, physics seeds, camera settings, attempt limits and success criteria across checkpoints. Log placement and physics separately from visual randomization. The within-task weights give the ten cups a combined one-third share of Kitchenware. This mapping is provisional and does not replace the four-category metadata deliverable. These checkpoints have not been evaluated in PyBullet.
