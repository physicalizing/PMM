#!/usr/bin/env bash
# Rebuilds the README media in docs/media/ from scratch: offline inference on the paper's routes (CPU), then the web
# demo's renderer in headless Chrome, and one recording of the live web demo. About 3 minutes on a laptop.
#
#   bash visualize/make_media.sh            # PY=python3 by default; needs requirements.txt (root) incl. playwright, Chrome, ffmpeg
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python3}"
mkdir -p visualize/_work docs/media

# the motion (60 Hz npz), same seed as the web demo
"$PY" inference/run.py --route inference/routes/fast.npz --mode mujoco --model ours --out visualize/_work/fast_ours_mujoco.npz --anchor demo --no-bvh
"$PY" inference/run.py --route inference/routes/sharp.npz --mode mujoco --model ours --out visualize/_work/sharp_ours_mujoco.npz --anchor demo --no-bvh
"$PY" inference/run.py --route inference/routes/sharp.npz --mode kinematic --model baseline --out visualize/_work/sharp_baseline_kinematic.npz --anchor demo --no-bvh

# 1. ours in MuJoCo, skin + ragdoll: sprint at 5 m/s, then an abrupt stop (fast route 15.75-22.25 s)
"$PY" visualize/render.py visualize/_work/fast_ours_mujoco.npz --out docs/media/sprint_stop.mp4 --start 15.75 --seconds 6.5 \
  --azimuth 2.0 --distance 6.5 --gif 640
# 2. ours in MuJoCo, skin + ragdoll: a 135-degree turn at run speed (fast route 29.5-35.5 s)
"$PY" visualize/render.py visualize/_work/fast_ours_mujoco.npz --out docs/media/sharp_turn.mp4 --start 29.5 --seconds 6 \
  --azimuth -1.2 --distance 6.5
# 3. the baseline (G trained alone, kinematic) and ours (G + pi in MuJoCo) on the same command: sprint, reverse, sprint
#    (sharp route 23-29 s); footprints show where a planted foot slides
"$PY" visualize/render.py visualize/_work/sharp_baseline_kinematic.npz visualize/_work/sharp_ours_mujoco.npz \
  --out docs/media/baseline_vs_ours.mp4 --start 23 --seconds 6 --azimuth 1.7 --display=-ragdoll --gif 640
# 4. the live web demo, steered with the keyboard (walk, run, sprint, stop, strafe left / right)
"$PY" visualize/record_demo.py --out docs/media/web_demo.mp4
ls -la docs/media
