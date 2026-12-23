# Physical controller with a customized character

The locomotion demo's controller (the generator G and the tracking policy π in MuJoCo, `../loco/worker.mjs`, unchanged) drives another character: Robin, drawn by [Robin in C](https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C). The policy still acts on the simulated Geno body (small view, bottom left). Every 60 Hz frame of it is retargeted to Robin by joint rotations, with no foot IK and no clean-up, and her hair and skirt springs run on top.

```bash
python demo/serve.py                # then open http://127.0.0.1:8000/character/index.html
```

W A S D move, Shift or Space runs, drag and wheel move the camera. The panel on the right has the camera presets, the source of the motion (ours in physics, with W, G only, or the CAMDM baseline) and the locomotion parameters. Phones get a stick and a run button.

| | |
|---|---|
| `main.mjs` | the page: input, panel, frames from the worker to the character |
| `robin_view.mjs` | loads the character and wraps the compiled module |
| `native/` | the retarget and the outside drive in C, on top of the unmodified Robin in C sources; `native/build.sh` rebuilds `robin.mjs` and `robin.wasm` (needs the Emscripten SDK) |

**The character is not part of this repository.** Robin is from *Honkai: Star Rail*, © COGNOSPHERE / HoYoverse. The browser loads her files (about 73 MB, once) from the Robin in C project, which provides them for non-commercial fan, educational and rendering research use only. This demo is not affiliated with HoYoverse. `robin.mjs`, `robin.wasm` and `native/` are under Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
