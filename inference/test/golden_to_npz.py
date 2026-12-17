"""demo/loco/test/golden.mjs's JSON -> inference/test/golden_web.npz (the reference inference/parity.py checks against).

python inference/test/golden_to_npz.py golden_web.json [inference/test/golden_web.npz]
"""

import json
import os
import sys

import numpy as np

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'golden_web.npz')
g = json.load(open(src))
np.savez_compressed(
    dst,
    qpos=np.array(g['qpos'], np.float64),
    modes=np.array(g['modes']),
    script=json.dumps(g['script']),
    seed=g['seed'],
    seconds=g['seconds'],
    falls=len(g['falls']),
)
print(f'{dst}: {np.array(g["qpos"]).shape}, {os.path.getsize(dst) / 1e6:.2f} MB')
