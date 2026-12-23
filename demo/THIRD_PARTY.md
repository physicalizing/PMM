# Third-party material in the web demo

The code in `demo/` is under the repository's [MIT licence](https://github.com/physicalizing/PMM/blob/main/LICENSE). The material below is not: it belongs to its owners and keeps their terms, as stated at the source. Files marked "hosted" are not in the GitHub repository; its pages (or `download.py`) read the networks from [ANONYMOUS5u439/PMM](https://huggingface.co/ANONYMOUS5u439/PMM) and the rest from the demo's [Space](https://huggingface.co/spaces/ANONYMOUS5u439/PMM-Demo) on Hugging Face.

**The dance music and motion and the speech clips are included with permission, as test examples of this demo only. They are not covered by the MIT licence; do not reuse or redistribute them.**

| Tab | What | Source | Licence as stated by the source |
|---|---|---|---|
| Locomotion, Terrain, Dance | Geno character (`shared/assets/geno/`) | [GenoViewPython](https://github.com/orangeduck/GenoViewPython) | MIT |
| Locomotion, Terrain | standing start poses; training data of the networks | [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), re-solved in [LAFAN1-resolved](https://github.com/orangeduck/lafan1-resolved) | see source |
| Terrain vs PFNN | official PFNN network, its demo's height maps (hosted) and the runtime ported in `pfnn/`; start poses from its data | [PFNN](https://theorangeduck.com/page/phase-functioned-neural-networks-character-control), Holden et al. 2017 | see source |
| Speech to gesture | ten speech clips of speaker 2 with their start poses and audio features (`gesture/data/`) | [BEAT2](https://huggingface.co/datasets/H-Liu1997/BEAT2), from [EMAGE](https://pantomatrix.github.io/EMAGE/) | Apache-2.0; used here with permission |
| Speech to gesture | body mesh (hosted) | [SMPL-X](https://smpl-x.is.tue.mpg.de/) | [SMPL-X model licence](https://smpl-x.is.tue.mpg.de/modellicense.html): non-commercial research, no redistribution |
| Speech to gesture | speech model for uploaded audio (hosted) | [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960) | Apache-2.0 |
| Music to dance | six dance takes: music, features, beats and generated dances (`dance/data/`) | [Motorica Dance Dataset](https://github.com/simonalexanderson/MotoricaDanceDataset). Motion © Motorica AB. Street dance music by M.P.A Mario Perez Amigo; jazz music by Stockholm Swing All Stars | research use, no redistribution without approval, music owned by its copyright holders; included with permission |
| Music to dance | generator, fine-tuned from the LDA network (hosted), and LDA's precomputed dances | [Listen, Denoise, Action!](https://github.com/simonalexanderson/ListenDenoiseAction), Alexanderson et al. 2023; TISA by Ulme Wennberg | academic research only, no redistribution without approval; used with the authors' permission for academic use |
| Music to dance | beat network for uploaded music (hosted) | [madmom](https://github.com/CPJKU/madmom) | CC BY-NC-SA 4.0 for model files (converted to another format, unchanged weights) |
| In-betweening | 40 short motion clips (hosted) | Motion Data by [Bones Studio](https://bones.studio/), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | [BONES-SEED licence](https://bones.studio/info/seed-license): academic use, no redistribution of the dataset |
| In-betweening | networks (hosted) | trained by us | Training data includes Motion Data by [Bones Studio](https://bones.studio/); use of the dataset is subject to its licence agreement |
| In-betweening | body mesh (hosted) | [SOMA](https://github.com/NVlabs/SOMA-X) | Apache-2.0 |
| Swimming | musculoskeletal body (hosted) | [MS-Human-700](https://github.com/LNSGroup/MS-Human-700) | Apache-2.0 |
| Swimming | four stroke loops (hosted) | swimming-technique captures of LABIOMEP (University of Porto), [Qualisys File Library](https://qfl.qualisys.com/#!/project/swimming-techniques) | see source |
| Customized character (`character/`) | Robin: model, rig, animations and textures. Not hosted by us: the page loads them from the Robin in C project | *Honkai: Star Rail*, © COGNOSPHERE / HoYoverse, through [Robin in C](https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C) | not open source; provided there for non-commercial fan, educational and rendering research use only |
| Customized character (`character/`) | renderer and spring physics, compiled with our additions into `robin.wasm` | [Robin in C](https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C) | Apache-2.0 ([LICENSE](character/LICENSE), [NOTICE](character/NOTICE)) |

Libraries loaded from the CDN: [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0), [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT), [three.js](https://github.com/mrdoob/three.js) (MIT).
