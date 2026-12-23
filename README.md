# PMM: Physicalizing the Motion Manifold through Supervised Tracking

<p align="center">
<a href="https://arxiv.org/abs/2612.26671"><img src="https://img.shields.io/badge/arXiv-2612.26671-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
<a href="https://physicalizing.github.io/"><img src="https://img.shields.io/badge/Homepage-PMM-1f6feb?style=for-the-badge&logo=githubpages&logoColor=white" alt="Homepage"></a>
<a href="https://physicalizing.github.io/#video"><img src="https://img.shields.io/badge/Video-Watch-e85d26?style=for-the-badge&logo=airplayvideo&logoColor=white" alt="Video"></a>
<a href="https://anonymous5u439-pmm-demo.static.hf.space/loco/index.html"><img src="https://img.shields.io/badge/Live_demo-In_your_browser-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black" alt="Live demo"></a>
<a href="https://huggingface.co/ANONYMOUS5u439/PMM"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black" alt="Checkpoints"></a>
</p>

<table>
<tr>
<td align="center" width="33%"><img src="docs/media/tasks/loco.gif" width="100%"></td>
<td align="center" width="33%"><img src="docs/media/tasks/terrain.gif" width="100%"></td>
<td align="center" width="33%"><img src="docs/media/tasks/gesture.gif" width="100%"></td>
</tr>
<tr>
<td align="center">Interactive locomotion</td>
<td align="center">Rough terrain</td>
<td align="center">Speech to gesture</td>
</tr>
<tr>
<td align="center" width="33%"><img src="docs/media/tasks/dance.gif" width="100%"></td>
<td align="center" width="33%"><img src="docs/media/tasks/between.gif" width="100%"></td>
<td align="center" width="33%"><img src="docs/media/tasks/swim.gif" width="100%"></td>
</tr>
<tr>
<td align="center">Music to dance</td>
<td align="center">In-betweening</td>
<td align="center">Swimming, 694 muscles</td>
</tr>
</table>

<p align="center"><em>Arrows: the ground reaction force at each loaded foot of the simulated body, from inverse dynamics of the executed motion (0.6 m per body weight); swimming: the simulator's hydrodynamic force on each body segment (1 m per 100 N).</em></p>

PMM trains a kinematic motion generator **G** together with a tracking policy **π** and a learned world model **W**, in one loop. G keeps its denoising loss on motion capture and is also trained *through* π and W, so the body's response to G's motion reaches G as a gradient. At run time G can run alone (purely kinematic), with π + W (no simulator), or with π in MuJoCo. The same loop works for every task above; where two bodies are shown, the skinned one is the generator's motion and the ragdoll the simulated body that performs it.

## Release plan

We release the code task by task. Every task already has its web demo and the network weights the demo runs; the full code is out for interactive locomotion and follows for the others.

| Task | Web demo | Weights | Training and evaluation code |
|---|:---:|:---:|:---:|
| **Interactive locomotion** | ✅ | ✅ | ✅ |
| Rough terrain (phase-functioned generator on uneven ground) | ✅ | ✅ | ⬜ |
| Speech-driven gesture | ✅ | ✅ | ⬜ |
| Music-driven dance | ✅ | ✅ | ⬜ |
| Motion in-betweening | ✅ | ✅ | ⬜ |
| Swimming with a muscle-driven body (MS-Human-700, the policy drives 694 muscles; four strokes) | ✅ | ✅ | ⬜ |

## Interactive locomotion

<p align="center"><img src="docs/media/loco_steer.gif" width="800"><br>
<em>No more physical-artifacts or FootIK: the generator plans (skin), the tracking policy acts and the learned dynamics predict the body (ragdoll).</em></p>

<p align="center"><a href="https://anonymous5u439-pmm-demo.static.hf.space/character/index.html"><img src="docs/media/custom_character.gif" width="800"></a><br>
<em>With customized character <a href="https://anonymous5u439-pmm-demo.static.hf.space/character/index.html">in your browser</a>. Rendering powered by <a href="https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C">Robin-in-C</a>; character © COGNOSPHERE / HoYoverse.</em></p>

More: [try the live demo](https://anonymous5u439-pmm-demo.static.hf.space/loco/index.html) · [screen recording of the demo](docs/media/web_demo.mp4) · [the paper video](https://physicalizing.github.io/#video).

| | | needs |
|---|---|---|
| [Web demo](#web-demo) | `demo/`: all six tasks, live in the browser | a browser |
| [Offline inference](#offline-inference) | `inference/`: generate motion from a route or scripted stick input, export npz / BVH | CPU |
| [Visualisation](#visualisation) | `visualize/`: render results to mp4 / GIF, or view them in the browser | CPU, Chrome |
| [Evaluation](#evaluation) | `eval/`: the paper's two evaluation protocols for the released model | CUDA GPU |
| [Training](#training) | `train.py`, `pmm/`: the full loop | CUDA GPU |

### Install

```bash
git clone https://github.com/physicalizing/PMM.git && cd PMM
pip install -r requirements.txt     # inference / visualisation only: numpy onnxruntime mujoco (+ playwright imageio-ffmpeg)
bash checkpoints/download.sh        # pmm_seed0.pt and tracker_ind.pt from Hugging Face (evaluation; not needed for demo / inference)
```

Training and evaluation run on Linux with a CUDA GPU (MuJoCo Warp); install `torch` for your CUDA version first (see `requirements.txt`). The web demo and offline inference use the ONNX models in `demo/loco/data/pmm/`, which are part of the repository.

### Web demo

Try it online: [live demo](https://anonymous5u439-pmm-demo.static.hf.space/loco/index.html). To run it locally:

```bash
python demo/serve.py                # then open http://127.0.0.1:8000/
python demo/download.py             # optional: fetch all networks and characters (770 MB) for offline use, or name tabs, e.g. gesture swim
```

Six tabs: locomotion, terrain vs PFNN, speech to gesture, music to dance, in-betweening and swimming. Everything runs in the browser (onnxruntime-web, MuJoCo WASM, three.js). The locomotion models and the speech and dance examples are in this repository; the other networks are loaded from [Hugging Face](https://huggingface.co/ANONYMOUS5u439/PMM) and the characters and maps from the demo's [Space](https://huggingface.co/spaces/ANONYMOUS5u439/PMM-Demo) on first use and stay in the browser's cache.

In the locomotion tab, W A S D move, Shift runs, Space sprints. Four characters get the same input: the baseline, ours kinematic (G only), ours with W, and ours in physics; tick them in the left panel.

A separate page, [`demo/character/`](demo/character/README.md) (http://127.0.0.1:8000/character/index.html, [online](https://anonymous5u439-pmm-demo.static.hf.space/character/index.html)), puts the same controller on a customized character. Its files (about 73 MB) are loaded from the [Robin in C](https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C) project and are not part of this repository.

**On your own server:** `python demo/serve.py --host 0.0.0.0 --port 8000`. Browsers allow threads, WebGPU and the cache only on https or localhost, so forward the port (`ssh -L 8000:127.0.0.1:8000 <server>`) or put https in front of it. Plain http works too, but slower.

The dance and speech examples are included with permission, for this demo only. They and the other third-party material keep their own terms: see [demo/THIRD_PARTY.md](demo/THIRD_PARTY.md).

### Offline inference

CPU only; needs numpy, onnxruntime and, for `--mode mujoco`, mujoco. Same models and same loop as the web demo (the offline output matches the browser to 1e-4 m; `python inference/parity.py` checks it).

```bash
python inference/run.py --route inference/routes/fast.npz --mode mujoco --out out/fast.npz
python inference/run.py --input inference/inputs/stop_and_turn.json --mode wm --out out/stick.npz
python inference/run.py --script sharp --mode kinematic --model baseline --out out/baseline.npz
```

- `--mode`: `kinematic` (G alone), `wm` (G + π + W, no simulator) or `mujoco` (G + π in MuJoCo).
- `--model`: `ours` or `baseline` (kinematic only).
- Input: `--route` (routes in `inference/routes/`: `v1` one minute, `fast` sprint / abrupt stop / 135° turn, `sharp`, `random_s2000`), `--input` (a JSON list of stick events, e.g. `{"t": 3, "stick": [1, 0], "gait": "run"}`) or `--script` (built-in inputs).
- A 40-s route takes 7–12 s on a laptop CPU (Apple M3 Max).

Each run writes `out/x.npz` (60 Hz: world poses of the 24 bodies, MuJoCo `qpos`, G's plan, fall flags, the input) and `out/x.bvh` (Geno's skeleton, Y up, cm), which opens in Blender.

### Visualisation

```bash
python visualize/render.py out/fast.npz --out out/fast.mp4 --start 15 --seconds 8 --gif 640
python visualize/render.py out/baseline.npz out/fast.npz --out out/side_by_side.mp4     # one column per file
```

`render.py` renders the skinned Geno character and the ragdoll with the web demo's renderer in headless Chrome. For interactive viewing, run `python demo/serve.py`, open http://127.0.0.1:8000/viewer/ and drop npz files in. `bash visualize/make_media.sh` renders example clips (sprint and stop, a sharp turn, baseline vs ours) into `docs/media/`.

### Evaluation

```bash
bash eval/run_all.sh                # both protocols, about 35 min on one RTX 4090; prints both rows
```

Two protocols from the paper, for the released checkpoint (`pmm_seed0.pt`, training seed 0):

- **Generator alone** (no simulation; 4 test routes × 3 evaluation seeds × 64 characters). Path: path error over 0.33-s windows. F_res: the residual force no contact can supply, in % of body weight. Fall / Err: falls per minute and tracking error of an independent tracker trained on motion capture only (`tracker_ind.pt`), executed in MuJoCo. Sliding, Pen. (floor penetration), Energy (kinetic energy per kg), Div. (diversity across samples).
- **Whole system** (G + π in MuJoCo, replanning every 0.1 s; 3 benchmark routes × 3 evaluation seeds × 64 characters, scored up to each character's first fall). Falls per minute; the commanded progress delivered while upright (Deliv.); the share of the route passed within one stature before the first fall (Cover.); path error over 0.33-s windows; mean distance to the commanded position while upright, in statures ℓ (Dist.); and, descriptively, the delay that best aligns the character's velocity with the command (Latency).

Expected output:

| Generator alone | Path ↓ cm | F_res ↓ %BW | Fall ↓ /min | Err. ↓ cm | Sliding ↓ cm/s | Pen. ↓ % | Energy J/kg | Div. ↑ cm |
|---|---|---|---|---|---|---|---|---|
| pmm_seed0 | 7.9 | 10.4 | 1.01 | 4.63 | 40 | 2.6 | 3.3 | 1.12 |

| Whole system | Fall ↓ /min | Deliv. ↑ % | Cover. ↑ % | Path ↓ cm | Dist. ↓ ℓ | Latency s |
|---|---|---|---|---|---|---|
| pmm_seed0 | 0.016 | 85.9 | 94.3 | 19.2 | 0.77 | 0.378 |

The generator-alone row is the paper's. The paper's whole-system row is the mean of three training seeds (0.009 / 85.8 / 89.9 / 19.3 / 0.89 / 0.378); the row above is seed 0 alone. Generator-alone results are bitwise reproducible. MuJoCo Warp is not bitwise deterministic, so whole-system values vary slightly between runs: within 0.2 % for the continuous metrics, and a couple of falls among the 576 characters (e.g. 0.019 instead of 0.016 /min). `eval/summarize.py` prints your values next to ours (our per-cell values: `eval/reference/paper_cells.json`).

### Training

```bash
bash scripts/prepare_data.sh        # builds data/library.npz from LAFAN1-resolved (~3 min CPU)
python train.py --lib data/library.npz --out runs/pmm_seed0 --seed 0                          # 43 h on one RTX 4090
python train.py --lib data/library.npz --out runs/tracker_ind --seed 100 --tracker-only true  # 12 h; the evaluation's tracker
python -m scripts.export_checkpoint --ckpt runs/pmm_seed0/ckpt_0200000.pt --out checkpoints/pmm_seed0.pt
```

**Data.** [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved), LAFAN1 re-solved onto the Geno character: the 39 clips used by ControlOperators, with mirrors. G trains on their 12 locomotion segments (43 minutes); π and W see every clip. `prepare_data.sh` downloads the BVH release and Geno's bind pose and runs `scripts/build_library.py`, which reproduces the library we trained on (bitwise up to float rounding). The data itself is not redistributed here.

**Configuration.** The defaults of `train.py` are the paper model; `python train.py --print-cfg` prints the full configuration. Training needs about 13 GB of GPU memory.

**What happens in one iteration** (`Trainer.run` in `train.py`):

1. **Collect** (`collect`): π drives 4096 ragdolls in MuJoCo Warp. Three quarters track motion-capture clips; one quarter runs the *deploy loop* (`deploy_reference`, `replan`): G replans every 0.1 s from the simulated character's recent states and a user command, and π tracks the plan, as at run time.
2. **W** (`update_wm`): multi-step prediction loss on the collected transitions.
3. **π** (`update_policy`): back-propagation through time in the frozen W, maximising the tracking return; part of the imagined batch tracks G's plans instead of clips.
4. **G** (`update_g`): G's denoising loss on motion capture, where part of the batch is conditioned on *physical histories* (`g_windows`, `sim_history_window`: the last states of the simulated character instead of a mocap history), plus the *round trip* (`g_objective2`): G's window is tracked by π inside W, and the tracking shortfall beyond what the captured motion itself costs is back-propagated through W and π into G. The round trip's gradient is scaled relative to the denoising gradient and projected so that it never opposes it.

**Code map.** `train.py` holds the loop (`Trainer`); the package `pmm/` is organised by the parts of the loop:

```
train.py              the training loop: collect, update_wm, update_policy, update_g
pmm/
├── bridge.py         G's motion → the 60 Hz reference that π tracks (links the two halves)
├── character/        the Geno body: skeleton and BVH → MuJoCo map (geno), ragdoll forward kinematics, BVH reader
├── data/             clip lists (clips), motion features, G's training windows (gen_library),
│                     the ragdoll's reference motions (ref_library), user-command routes for the deploy loop
├── generator/        G: diffusion model, sampling and losses (model), its rotation helpers (transforms)
└── physics/          the tracking MDP (task), π and its critic (policy), W (world_model), shared layers,
                      replay buffer, simulators: MuJoCo Warp for training (sim_gpu), CPU MuJoCo for evaluation (sim_cpu)
scripts/              data build, checkpoint export
```

## Citation

See the paper on [arXiv](https://arxiv.org/abs/2612.26671) (arXiv:2612.26671).

## Acknowledgements

We thank the authors of the datasets, characters, methods and tools this work builds on.

**Datasets**
- Interactive locomotion: [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge), as re-solved onto the Geno character in [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved), with the clip list of [ControlOperators](https://github.com/gouruiyu/ControlOperators).
- Rough terrain: the motion and terrain data of [PFNN](https://theorangeduck.com/page/phase-functioned-neural-networks-character-control).
- Speech-driven gesture: [BEAT2](https://huggingface.co/datasets/H-Liu1997/BEAT2) from [EMAGE](https://pantomatrix.github.io/EMAGE/), on the [SMPL-X](https://smpl-x.is.tue.mpg.de/) body.
- Music-driven dance: the [Motorica Dance dataset](https://github.com/simonalexanderson/MotoricaDanceDataset), as retargeted in [Motorica Retarget](https://github.com/orangeduck/motorica-retarget).
- Motion in-betweening: [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) on the [SOMA](https://arxiv.org/abs/2603.16858) body.
- Swimming: the swimming-technique captures of LABIOMEP (University of Porto) in the [Qualisys File Library](https://qfl.qualisys.com/#!/project/swimming-techniques), on the [MS-Human-700](https://github.com/LNSGroup/MS-Human-700) musculoskeletal model.

**Characters and methods**
- The Geno character from [GenoViewPython](https://github.com/orangeduck/GenoViewPython).
- [PFNN](https://doi.org/10.1145/3072959.3073663) (Holden et al. 2017), the generator of our rough-terrain task.
- [CAMDM](https://github.com/AIGAnimation/CAMDM) (Chen et al. 2024), the autoregressive diffusion generator our locomotion generator follows, shown as the baseline in the demo.
- [Robin in C](https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C), the renderer and spring physics of the customized character page.

**Tools**: [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [mjlab](https://github.com/mujocolab/mjlab), [onnxruntime](https://github.com/microsoft/onnxruntime) and [three.js](https://github.com/mrdoob/three.js).

## License

Code: [MIT](LICENSE). Third-party material in the web demo keeps its own terms, see [demo/THIRD_PARTY.md](demo/THIRD_PARTY.md). The training data is LAFAN1-resolved; see its repository for terms.
