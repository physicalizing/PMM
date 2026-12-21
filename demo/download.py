#!/usr/bin/env python3
"""Downloads the demo's networks, characters and maps into demo/, for offline use or your own host. Without it the pages
fetch them from Hugging Face as they need them. Python's standard library only.

    python demo/download.py                    # every tab (770 MB)
    python demo/download.py gesture swim       # some tabs: pfnn gesture dance between swim terrain (loco is in the repository)

Every file is checked against its sha256 in shared/manifest.json. Run it again after an interruption: finished files are
kept and a partial one continues where it stopped."""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, 'shared', 'local.json')  # the files present, read by shared/fetch.mjs


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, out, size):
    """url -> out, continuing out + '.part'"""
    part = out + '.part'
    if os.path.exists(part) and os.path.getsize(part) >= size:
        os.remove(part)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206:
            have = 0
        with open(part, 'ab' if have else 'wb') as f:
            for chunk in iter(lambda: r.read(1 << 18), b''):
                f.write(chunk)
                have += len(chunk)
                if sys.stdout.isatty():
                    print(f'\r  {have / 1e6:.1f} / {size / 1e6:.1f} MB', end='', flush=True)
    if sys.stdout.isatty():
        print('\r' + ' ' * 40 + '\r', end='')
    return part


def install(entry, remotes):
    out = os.path.join(HERE, *entry['path'].split('/'))
    if os.path.exists(out) and os.path.getsize(out) == entry['bytes'] and sha256(out) == entry['sha256']:
        print(f'{entry["path"]}: present')
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f'{entry["path"]} ({entry["bytes"] / 1e6:.1f} MB)', flush=True)
    for attempt in range(1, 5):
        try:
            part = fetch(remotes[entry['remote']] + entry['path'], out, entry['bytes'])
            if sha256(part) == entry['sha256']:
                os.replace(part, out)
                return
            err = 'the sha256 does not match'
            if os.path.getsize(part) >= entry['bytes']:
                os.remove(part)
        except (urllib.error.URLError, OSError) as e:
            err = e
        print(f'  attempt {attempt}: {err}', flush=True)
        time.sleep(attempt)
    raise SystemExit(f'{entry["path"]}: download failed; run the command again to continue')


def main():
    with open(os.path.join(HERE, 'shared', 'manifest.json')) as f:
        m = json.load(f)
    files = [e for e in m['files'] if e.get('remote')]
    tasks = sorted({e['path'].split('/')[0] for e in files})
    ap = argparse.ArgumentParser(description="Download the web demo's networks, characters and maps.")
    ap.add_argument('task', nargs='*', help=f'tabs to download (default all): {" ".join(tasks)}')
    a = ap.parse_args()
    unknown = set(a.task) - set(tasks)
    if unknown:
        ap.error(f'unknown tab {", ".join(sorted(unknown))}; choose from {" ".join(tasks)}')
    todo = [e for e in files if not a.task or e['path'].split('/')[0] in a.task]
    present = []
    if os.path.exists(LOCAL):
        with open(LOCAL) as f:
            present = json.load(f)
    present = {p for p in present if os.path.exists(os.path.join(HERE, p))}
    for e in todo:
        install(e, m['remotes'])
        present.add(e['path'])
        with open(LOCAL + '.part', 'w') as f:
            json.dump(sorted(present), f, indent=0)
        os.replace(LOCAL + '.part', LOCAL)
    print(f'{len(todo)} files, {sum(e["bytes"] for e in todo) / 1e6:.0f} MB in {HERE}')


if __name__ == '__main__':
    main()
