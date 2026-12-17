"""Records the live web demo (demo/loco/) in headless Chrome while scripted keys are held: an mp4 of the page as a user
sees it (input HUD, panels, the characters side by side, everything running in the browser in real time).

  python visualize/record_demo.py --out docs/media/web_demo.mp4
  python visualize/record_demo.py --out x.mp4 --keys "w:3,shift+w:3,space+w:3,:2" --size 1280x720

--keys: comma-separated "combo:seconds" (combo keys joined by +; empty = nothing held). The page is captured by
screenshots as fast as the browser gives them (about 15 / s at 1280x720 on a laptop) and resampled to a constant
frame rate. Needs playwright + Google Chrome (WebGPU for G; without a GPU the page falls back to WebAssembly).
"""

import argparse
import functools
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, '..', 'demo')
sys.path.insert(0, DEMO)
sys.path.insert(0, HERE)
from render import ffmpeg_bin  # noqa: E402
from serve import Handler, Server  # noqa: E402

KEYS = {'shift': 'Shift', 'space': ' '}
DEFAULT = ':1,w:2.5,shift+w:2.5,space+w:2.5,:2,shift+a:2.5,shift+d:2.5,:2'


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n', 2)[2],
    )
    ap.add_argument('--out', required=True)
    ap.add_argument('--keys', default=DEFAULT)
    ap.add_argument('--size', default='1280x720')
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--query', default='', help='extra page query, e.g. "show=base,kin,wm,phys"')
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    w, h = (int(x) for x in a.size.split('x'))
    plan, t = [], 0.0
    for item in a.keys.split(','):
        combo, secs = item.rsplit(':', 1)
        plan.append((t, [KEYS.get(k.lower(), k.lower()) for k in combo.split('+') if k]))
        t += float(secs)
    total = t
    srv = Server(('127.0.0.1', 0), functools.partial(Handler, directory=os.path.abspath(DEMO)))
    srv.handle_error = lambda *args: None
    Handler.log_message = lambda *args: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}/loco/index.html?theme=light' + (f'&{a.query}' if a.query else '')
    frames = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome', headless=True,
                                    args=['--use-angle=metal' if sys.platform == 'darwin' else '--use-gl=angle', '--ignore-gpu-blocklist',
                                          '--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU'])  # fmt: skip
        page = browser.new_page(viewport={'width': w, 'height': h}, color_scheme='light')
        page.goto(url)
        page.wait_for_function('window.__loco && window.__loco().ready && window.__loco().frames > 60', timeout=180000)
        page.click('#view')
        t0, held, cur = time.time(), [], -1
        while (t := time.time() - t0) < total:
            k = max(i for i, (s0, _) in enumerate(plan) if s0 <= t)
            if k != cur:
                for key in reversed(held):
                    page.keyboard.up(key)
                held, cur = plan[k][1], k
                for key in held:
                    page.keyboard.down(key)
            frames.append((time.time() - t0, page.screenshot(type='jpeg', quality=92)))
        for key in reversed(held):
            page.keyboard.up(key)
        rate = page.evaluate('window.__loco().timing.rate')
        browser.close()
    srv.shutdown()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        encode(frames, work, a)
    print(f'{len(frames)} screenshots over {total:.1f} s ({len(frames) / total:.1f} / s), page real-time factor x{rate:.2f} -> {a.out} '
          f'({os.path.getsize(a.out) / 1e6:.2f} MB)')  # fmt: skip


def encode(frames, work, a):
    """screenshots with timestamps -> a constant-rate mp4 (ffmpeg concat with per-frame durations)"""
    lines = []
    for i, (ts, data) in enumerate(frames):
        with open(os.path.join(work, f'f{i:05d}.jpg'), 'wb') as f:
            f.write(data)
        d = (frames[i + 1][0] - ts) if i + 1 < len(frames) else 1 / a.fps
        lines += [f"file 'f{i:05d}.jpg'", f'duration {d:.5f}']
    lines.append(f"file 'f{len(frames) - 1:05d}.jpg'")
    with open(os.path.join(work, 'list.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    subprocess.run([ffmpeg_bin(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', os.path.join(work, 'list.txt'),
                    '-vf', f'fps={a.fps:g},format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', '23', '-movflags', '+faststart',
                    '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', a.out], check=True)  # fmt: skip


if __name__ == '__main__':
    main()
