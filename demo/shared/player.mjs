// Playback clock + timeline for offline motion (viewer/): the page has the frames and plays them back. The player owns only time; the page owns the frames and looks
// them up in onTime(t). With audio, the audio element is the clock (lip-sync and beat-sync stay right); without, the
// wall clock is.
//
//   const player = new Player(view, { onTime: (t) => poseAt(t) });
//   player.load({ duration: 12.0, audio: url | null, spans: [{ from, to, color }], marks: [{ t, color }] });
//   player.setBuffered(seconds)         // how far the motion is computed: playback waits at the edge ("buffering")
//   player.play() / pause() / seek(t) / toggle()
//   player.setRate(0.5)                 // playback speed (the timeline's Speed select: 0.25 / 0.5 / 1 / 2); the audio follows
//
// Space toggles play when the page has no other use for it (pass keys: false to disable).

import { el, fmtTime } from './page.mjs';

const ICON_PLAY = '<svg viewBox="0 0 12 12"><path d="M2 1l9 5-9 5z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 12 12"><path d="M2 1h3v10H2zM7 1h3v10H7z"/></svg>';

export class Player {
  constructor(view, { onTime = () => {}, loop = true, keys = true } = {}) {
    this.onTime = onTime;
    this.loop = loop;
    this.duration = 0;
    this.buffered = 0;
    this.t = 0;
    this.playing = false;
    this.audio = null;
    this.waiting = false;
    this.rate = 1;
    this.btn = el('button', { class: 'play', 'aria-label': 'Play', html: ICON_PLAY, onclick: () => this.toggle() });
    this.buf = el('div', { class: 'buf' });
    this.done = el('div', { class: 'done' });
    this.head = el('div', { class: 'head' });
    this.track = el('div', { class: 'track' }, this.buf, this.done, this.head);
    this.time = el('span', { class: 'time', text: '0:00.0 / 0:00.0' });
    this.status = el('span', { class: 'note', style: { minWidth: '9ch' } });
    this.speed = el('select', { 'aria-label': 'Speed', title: 'playback speed' }, RATES.map((r) => el('option', { value: r, text: `${r}×`, selected: r === 1 })));
    this.speed.addEventListener('change', () => this.setRate(Number(this.speed.value)));
    this.root = el('div', { class: 'timeline', hidden: true }, this.btn, this.track, this.status, this.time, this.speed);
    view.append(this.root);
    let scrubbing = false;
    const scrub = (e) => { const r = this.track.getBoundingClientRect(); this.seek(((e.clientX - r.left) / r.width) * this.duration); };
    this.track.addEventListener('pointerdown', (e) => { scrubbing = true; this.track.setPointerCapture(e.pointerId); scrub(e); });
    this.track.addEventListener('pointermove', (e) => { if (scrubbing) scrub(e); });
    this.track.addEventListener('pointerup', () => { scrubbing = false; });
    if (keys) addEventListener('keydown', (e) => {
      if (e.code !== 'Space' || this.root.hidden || /INPUT|TEXTAREA|SELECT|BUTTON/.test(document.activeElement?.tagName)) return;
      e.preventDefault();
      this.toggle();
    });
    (globalThis.__players ??= []).push(this); // for tools/browser_check.py
    const tick = (now) => { this.advance(now); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  /** A new clip: duration (s), optional audio URL, spans / marks drawn on the track (e.g. history, target). */
  load({ duration, audio = null, spans = [], marks = [] }) {
    this.pause();
    this.duration = duration;
    this.buffered = 0;
    this.t = 0;
    if (this.audio) { this.audio.pause(); this.audio.src = ''; }
    this.audio = audio ? Object.assign(new Audio(audio), { preload: 'auto', crossOrigin: 'anonymous', preservesPitch: true, defaultPlaybackRate: this.rate, playbackRate: this.rate }) : null;
    for (const x of this.track.querySelectorAll('.mark, .span')) x.remove();
    for (const s of spans) this.track.prepend(el('div', { class: 'span', style: { left: pct(s.from / duration), width: pct((s.to - s.from) / duration), '--c': s.color || '' }, title: s.title || null }));
    for (const m of marks) this.track.append(el('div', { class: 'mark', style: { left: pct(m.t / duration), '--c': m.color || '' }, title: m.title || null }));
    this.root.hidden = false;
    this.draw();
  }

  hide() { this.pause(); this.root.hidden = true; }

  /** How far the motion is computed (s). Within a frame (50 ms) of the end counts as all of it: a frame count / fps
   * and an audio duration rarely agree to the millisecond, and playback would otherwise wait at the edge forever. */
  setBuffered(s) {
    this.buffered = this.duration - s < 0.05 ? this.duration : Math.min(this.duration, s);
    this.draw();
  }

  play() {
    if (this.playing || !this.duration) return;
    if (this.t >= this.duration - 1e-3) this.seek(0);
    this.playing = true;
    this.last = performance.now();
    this.btn.innerHTML = ICON_PAUSE;
    this.btn.setAttribute('aria-label', 'Pause');
    this.syncAudio();
  }

  pause() {
    this.playing = false;
    this.audio?.pause();
    this.btn.innerHTML = ICON_PLAY;
    this.btn.setAttribute('aria-label', 'Play');
    this.draw();
  }

  toggle() { this.playing ? this.pause() : this.play(); }

  /** playback speed; the audio element plays at the same rate (pitch kept) and stays the clock */
  setRate(r) {
    this.rate = r;
    this.speed.value = String(r);
    if (this.audio) this.audio.defaultPlaybackRate = this.audio.playbackRate = r;
    this.last = performance.now();
  }

  seek(t) {
    this.t = Math.max(0, Math.min(this.duration, t));
    if (this.audio) this.audio.currentTime = this.t;
    this.onTime(this.t);
    this.draw();
  }

  syncAudio() {
    if (!this.audio || !this.playing) return;
    const canPlay = this.t < this.buffered - 1e-3 || this.buffered >= this.duration;
    if (canPlay && this.audio.paused) { this.audio.currentTime = this.t; this.audio.play().catch(() => {}); }
    if (!canPlay && !this.audio.paused) this.audio.pause();
  }

  advance(now) {
    if (this.playing) {
      const dt = (now - this.last) / 1000;
      this.last = now;
      const edge = this.buffered >= this.duration ? this.duration : this.buffered;
      this.waiting = this.t >= edge - 1e-3 && edge < this.duration;
      if (this.audio && !this.audio.paused) this.t = Math.min(this.audio.currentTime, edge);
      else if (!this.waiting) this.t = Math.min(this.t + dt * this.rate, edge);
      this.syncAudio();
      if (this.t >= this.duration - 1e-3) {
        if (this.loop) { this.seek(0); this.syncAudio(); } else this.pause();
      }
      this.onTime(this.t);
      this.draw();
    }
  }

  draw() {
    const d = this.duration || 1;
    this.buf.style.width = pct(this.buffered / d);
    this.done.style.width = pct(Math.min(this.t, this.buffered) / d);
    this.head.style.left = pct(this.t / d);
    this.time.textContent = `${fmtTime(this.t)} / ${fmtTime(this.duration)}`;
    this.status.textContent = this.playing && this.waiting ? 'computing…' : this.buffered < this.duration ? `${Math.round((100 * this.buffered) / d)}%` : '';
  }
}

const RATES = [0.25, 0.5, 1, 2];
const pct = (x) => `${(100 * Math.max(0, Math.min(1, x))).toFixed(3)}%`;
