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

## Training data

The [Jacquard task definition](../../continual-jacquard/split-definitions/kitchen_tools_goods.json) lists the training labels in sequence order. For the checkpoint partitions, use the [frozen seed 4 CSVs](../../splits/kitchen_tools_goods_seed4/). Each training CSV includes validation rows. Filter by the explicit `partition` column to recover the 128 training scenes per task. The local pilot wrapper respected that column. The base trainer would split the objects again.

These checkpoints have not been evaluated in PyBullet.
