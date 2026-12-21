// Recording from the microphone, beside a page's audio drop zone: the take stays in this browser like a
// dropped file. When it stops, onFile(file) receives it as a File and the page's own upload path decodes and analyses
// it (gesture: addUserClip, dance: onFile).
//
//   const btn = recordButton({ maxSeconds: 60, minSeconds: 22, music: true, onFile, onState: (text) => ... });
//
// The container is the first one MediaRecorder supports (Chrome / Firefox: webm with Opus; Safari: mp4 with AAC), which
// is also the one that browser's decodeAudioData reads. music: true turns the browser's voice processing off (echo
// cancellation, noise suppression, gain control would pump and filter a song). The microphone is released when the
// take ends. Needs a secure context and, inside a frame, the frame's allow="microphone".

import { el } from './page.mjs';

const TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export function recordButton({ maxSeconds = 60, minSeconds = 1, music = false, onFile, onState = () => {} }) {
  const idle = '● Record';
  const btn = el('button', { class: 'btn rec', type: 'button', text: idle, title: `Record up to ${fmt(maxSeconds)} with the microphone; it stays in this browser` });
  if (!(navigator.mediaDevices?.getUserMedia && globalThis.MediaRecorder)) {
    btn.disabled = true;
    btn.title = 'This browser gives the page no microphone (it needs HTTPS and MediaRecorder)';
    return btn;
  }
  let rec = null, stream = null, t0 = 0, tick = 0, cap = 0;
  const elapsed = () => (performance.now() - t0) / 1000;
  btn.addEventListener('click', async () => {
    if (rec?.state === 'recording') { rec.stop(); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: music ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false } : true });
    } catch (err) {
      onState(`No microphone: ${err?.name === 'NotAllowedError' ? 'access was not allowed' : err?.message || err}`);
      return;
    }
    const type = TYPES.find((t) => MediaRecorder.isTypeSupported?.(t));
    const chunks = [];
    rec = new MediaRecorder(stream, type ? { mimeType: type } : {});
    rec.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
    rec.onstop = () => {
      const secs = elapsed();
      clearInterval(tick); clearTimeout(cap);
      for (const tr of stream.getTracks()) tr.stop();
      btn.classList.remove('on');
      btn.textContent = idle;
      if (secs < minSeconds || !chunks.length) { onState(`The recording was ${secs.toFixed(1)} s; it needs at least ${minSeconds} s`); return; }
      const mime = rec.mimeType || type || 'audio/webm';
      const ext = mime.includes('mp4') ? 'm4a' : mime.includes('ogg') ? 'ogg' : 'webm';
      const stamp = new Date().toTimeString().slice(0, 8).replaceAll(':', '');
      onFile(new File(chunks, `recording-${stamp}.${ext}`, { type: mime.split(';')[0] }));
    };
    rec.start(250);
    t0 = performance.now();
    btn.classList.add('on');
    const show = () => { btn.textContent = `■ Stop  ${fmt(elapsed())} / ${fmt(maxSeconds)}`; };
    show();
    tick = setInterval(show, 250);
    cap = setTimeout(() => rec?.state === 'recording' && rec.stop(), maxSeconds * 1000);
    onState(music ? `Recording: play the music near the microphone (at least ${minSeconds} s)…` : 'Recording: speak…');
  });
  return btn;
}
