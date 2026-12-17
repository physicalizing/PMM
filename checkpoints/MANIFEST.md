# Released checkpoints

`bash checkpoints/download.sh` fetches both checkpoints. The files are hosted at https://huggingface.co/ANONYMOUS5u439/PMM. The training data is not
shipped: `bash scripts/prepare_data.sh` builds it from [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved).

| file | what | size (bytes) | md5 |
|---|---|---|---|
| `pmm_seed0.pt` | the paper model (G + π + W), `train.py` defaults, seed 0, 200k iterations | 109,920,353 | `6df67390aa9959c6ea207257a79933fb` |
| `tracker_ind.pt` | the independent tracker π_ind (evaluation judge), `train.py --tracker-only true --seed 100`, 200k | 109,920,581 | `42b0dccad10050432e2e2b60b9d75798` |

## Format (`pmm-release-v1`, written by `scripts/export_checkpoint.py`)

A `torch.save` dict: `G_ema` (state dict of `pmm.generator.model.Generator`, G's EMA weights), `policy` (`pmm.physics.world_model.Policy`
with its normalisers), `wm` (`pmm.physics.world_model.WorldModel` MLP + normalisers), `g_meta` (`K`, `F`, `fps`, `bodies`,
`parents`, `offsets`, `root_mean`, `root_std`), `cfg` (the run's full `train.py` configuration, path fields neutral),
`it`, `train_time`, `name`, `format`, `source` (`{file, md5}` of the training checkpoint). Tensors are bitwise those of
the training checkpoint; critic and optimiser states are dropped (no resume). In `tracker_ind.pt`, `G_ema` is untrained
(G is never updated in that mode); use its `policy`.

```python
import torch
from scripts.export_checkpoint import build_networks  # strict loads into pmm's Generator, Policy, WorldModel

G, pi, W = build_networks(torch.load('checkpoints/pmm_seed0.pt', map_location='cpu', weights_only=False))
```
