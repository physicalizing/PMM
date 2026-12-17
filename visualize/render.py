"""inference/run.py outputs -> a video (mp4 / gif) of the skinned Geno character, rendered by the web demo's own renderer
(demo/viewer/: three.js, the Geno rig, ragdoll, footprints) in headless Chrome, frame by frame.

  python visualize/render.py out/fast.npz --out out/fast.mp4
  python visualize/render.py out/base.npz out/ours.npz --out out/side_by_side.mp4 --start 4 --seconds 6
  python visualize/render.py out/ours.npz --out out/ours.mp4 --display=-ragdoll,skeleton --gif 640   # + out/ours.gif

One column per file (titled CAMDM / Ours (G only) / Ours (G + π + WM) / Ours (G + π, physics), in that order). Needs
playwright (pip install -r requirements.txt) with Google Chrome installed (--browser chrome, default)
or Playwright's own Chromium (`playwright install chromium`, --browser chromium), and ffmpeg on the PATH (or the
imageio-ffmpeg wheel). For interactive viewing, open demo/viewer/ instead (python demo/serve.py).
"""

import argparse
import base64
import functools
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, '..', 'demo')
sys.path.insert(0, DEMO)
from serve import Handler, Server  # noqa: E402


def ffmpeg_bin():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit(
            'ffmpeg not found: install it (e.g. brew install ffmpeg / apt install ffmpeg) or pip install imageio-ffmpeg'
        )


def encoder(out, fps, w, h):
    """ffmpeg reading PNG frames on stdin; metadata stripped"""
    ff = [
        ffmpeg_bin(),
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-f',
        'image2pipe',
        '-framerate',
        str(fps),
        '-c:v',
        'png',
        '-i',
        '-',
    ]
    if out.endswith('.gif'):
        vf = 'split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle'
        ff += ['-vf', vf, '-loop', '0']
    else:
        ff += ['-c:v', 'libx264', '-preset', 'slow', '-crf', '24', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    ff += ['-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', out]
    return subprocess.Popen(ff, stdin=subprocess.PIPE)


def to_gif(mp4, gif, width, fps=12, colours=48):
    vf = (f'fps={fps},scale={width}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors={colours}:stats_mode=diff[p];'
          '[b][p]paletteuse=dither=none:diff_mode=rectangle')  # fmt: skip
    subprocess.run(
        [
            ffmpeg_bin(),
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-i',
            mp4,
            '-vf',
            vf,
            '-loop',
            '0',
            '-map_metadata',
            '-1',
            gif,
        ],
        check=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n', 2)[2],
    )
    ap.add_argument('files', nargs='+', help='inference/run.py outputs (.npz), one column each')
    ap.add_argument('--out', required=True, help='.mp4 or .gif')
    ap.add_argument('--size', default='1280x720', help='video size, WxH')
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--start', type=float, default=0.0, help='s into the motion')
    ap.add_argument('--seconds', type=float, default=0.0, help='0 = to the end')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed (0.5 = slow motion)')
    ap.add_argument('--display', default='', help='display switches, e.g. --display=-ragdoll,skeleton,-footprints,trajectory (default: mesh, '
                    'ragdoll, footprints, follow on; trajectory = the route)')  # fmt: skip
    ap.add_argument(
        '--gif',
        type=int,
        default=0,
        metavar='WIDTH',
        help='also write a GIF of the mp4 at this width (12 fps, 48 colours)',
    )
    ap.add_argument('--azimuth', type=float, default=0.35, help='camera orbit azimuth (rad)')
    ap.add_argument('--elevation', type=float, default=0.3, help='camera elevation (rad)')
    ap.add_argument('--distance', type=float, default=7.0, help='camera distance (m)')
    ap.add_argument('--browser', default='chrome', choices=('chrome', 'chromium'))
    ap.add_argument('--theme', default='light', choices=('light', 'dark'))
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright

    w, h = (int(x) for x in a.size.split('x'))
    srv = Server(('127.0.0.1', 0), functools.partial(Handler, directory=os.path.abspath(DEMO)))
    srv.handle_error = lambda *args: None
    Handler.log_message = lambda *args: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}/viewer/index.html?clean&noprefetch&theme={a.theme}&display=mesh,ragdoll,footprints,follow,-skeleton,-trajectory'
    files = [{'name': os.path.basename(f), 'b64': base64.b64encode(open(f, 'rb').read()).decode()} for f in a.files]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    with sync_playwright() as p:
        kw = {'channel': 'chrome'} if a.browser == 'chrome' else {}
        browser = p.chromium.launch(
            headless=True,
            args=['--use-angle=metal' if sys.platform == 'darwin' else '--use-gl=angle', '--ignore-gpu-blocklist'],
            **kw,
        )
        page = browser.new_page(viewport={'width': w, 'height': h}, device_scale_factor=1, color_scheme=a.theme)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_function('window.__viewer && window.__viewer.ready', timeout=120000)
        info = page.evaluate('(f) => window.__viewer.load(f)', files)
        page.evaluate(
            '(o) => window.__viewer.orbit(o)', {'azimuth': a.azimuth, 'elevation': a.elevation, 'distance': a.distance}
        )
        if a.display:
            d = {s.lstrip('-'): not s.startswith('-') for s in a.display.split(',') if s}
            page.evaluate('(d) => window.__viewer.display(d)', d)
        page.wait_for_timeout(500)  # fonts and the first frames
        end = info['duration'] if not a.seconds else min(info['duration'], a.start + a.seconds)
        n = max(1, int((end - a.start) / a.speed * a.fps))
        dt = a.speed / a.fps
        page.evaluate('(dt) => window.__viewer.capture(dt)', dt)
        # warm-up: run the footprints and the follow camera from t = 0 (or a second before the start) unrecorded
        t = max(0.0, a.start - 1.0)
        while t < a.start - 1e-9:
            page.evaluate('(t) => window.__viewer.frame(t)', t)
            t += dt
        enc = encoder(a.out, a.fps, w, h)
        for k in range(n):
            page.evaluate('(t) => window.__viewer.frame(t)', a.start + k * dt)
            enc.stdin.write(page.screenshot(type='png'))
        enc.stdin.close()
        enc.wait()
        browser.close()
        if errors:
            print('page errors:', *errors, sep='\n  ')
    srv.shutdown()
    print(f'{n} frames ({n / a.fps:.1f} s at {a.fps:g} fps, {info["columns"]} column(s)) in {time.time() - t0:.1f} s -> {a.out} '
          f'({os.path.getsize(a.out) / 1e6:.2f} MB)')  # fmt: skip
    if a.gif:
        gif = os.path.splitext(a.out)[0] + '.gif'
        to_gif(a.out, gif, a.gif)
        print(f'  + {gif} ({os.path.getsize(gif) / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
