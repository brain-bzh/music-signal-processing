/* Live pedal engine, shared by the S3 demos. Same models as sessions/s3_pedalboard/pedals.py.
   Source (one at a time): the band of S3, looped (8 s), decoded from DEMO_SOUNDS (16-bit WAV at 22.05 kHz,
   base64: demos/_sounds/{riff,bass,drums}.js, written by demos/make_demo_sounds.py and loaded by the demo
   before this file; resampled by a windowed sinc): the recorded guitar ('riff'; Guitar-TECHS, CC BY 4.0), the placeholder
   bass ('bass') and the recorded drums ('drums'), or their sum with three fader gains gG, gB, gD ('mix'; each
   track at -27 dBFS RMS); or a click every clickT seconds (default 1.5 s; an audible 30 ms tick, two damped
   sines at 1.6 and 2.9 kHz with a 5 ms time constant, as pedals.tick), a sine at f, white noise. With clip: 1,
   the sum is clipped at full scale before playback (a master bus at 0 dBFS, S2). fxWav and fxResample also
   decode other sounds of demos/_sounds/ (the S4 autocorrelation demo).
   Chain (each stage off unless set): compressor → overdrive → EQ → low-pass → delay → output.
   - compressor: level L = 20 log10|x|; above THRESHOLD T the gain lowers it to T + (L − T)/R,
     followed with an attack / release time constant (Giannoulis et al. 2012);
   - overdrive: soft clipping y = tanh(G x) / tanh(G), or with hard: 1 hard clipping
     y = max(−1, min(1, G x)) (Reiss & McPherson 2014, ch. 7); then a first-order low-pass TONE, then LEVEL;
   - EQ: y = x + (G − 1) F(x) for each knob: F = first-order low-pass (BASS, at lowF, default 200 Hz),
     resonator with unity gain at midF (default 800 Hz) and Q = 1 (MID; same response as
     scipy.signal.iirpeak), first-order high-pass (TREBLE, at highF, default 2500 Hz);
   - low-pass: second-order Butterworth-like low-pass (cutoff fc), for the frequency-response demo;
   - delay: y[n] = x[n] + g_ff x[n − D] + g_fb y[n − D], D(t) = D0 + depth (1 − cos 2π r t) / 2,
     linear interpolation between samples (Zölzer 2011, ch. 2; Dattorro 1997).
   Parameters glide (τ = 15 ms) so that knobs can move while the sound plays; the loop restarts only on
   Play or a new source. FX.lockWhilePlaying(elements) disables the given controls while the sound plays. Start/stop fades
   τ = 10 ms. The output is protected by a soft limit at −6 dBFS (transparent below −8 dBFS;
   reached when the loop gain of the delay is above 1). Stops when reveal.js leaves the slide ("slide:stop"). */
function fxWav(b64) {          // a 16-bit PCM mono WAV (base64) -> { x: Float32Array, sr }
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  const v = new DataView(u.buffer); let p = 12, sr = 22050, x = new Float32Array(0);
  while (p + 8 <= u.length) {
    const id = String.fromCharCode(u[p], u[p + 1], u[p + 2], u[p + 3]), len = v.getUint32(p + 4, true);
    if (id === 'fmt ') sr = v.getUint32(p + 12, true);
    if (id === 'data') { x = new Float32Array(len >> 1); for (let i = 0; i < x.length; i++) x[i] = v.getInt16(p + 8 + 2 * i, true) / 32768; break; }
    p += 8 + len + (len & 1);
  }
  return { x, sr };
}
function fxResample(x, sr0, sr1, n) {   // windowed sinc (Lanczos, 8 lobes), band-limited to the lower Nyquist; table lookup
  const r = sr0 / sr1, fc = Math.min(1, 1 / r), A = 8, W = Math.ceil(A / fc), F = 512;
  const sinc = z => z === 0 ? 1 : Math.sin(Math.PI * z) / (Math.PI * z);
  const tab = new Float32Array((2 * W) * (F + 1));            // tab[f][j]: weight of sample i0 - W + 1 + j at fraction f / F
  for (let f = 0; f <= F; f++) for (let j = 0; j < 2 * W; j++) { const d = f / F + W - 1 - j;
    tab[f * 2 * W + j] = Math.abs(d) < W ? fc * sinc(fc * d) * sinc(fc * d / A) : 0; }
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i * r, i0 = Math.floor(t), o = Math.round((t - i0) * F) * 2 * W; let a = 0;
    for (let j = 0; j < 2 * W; j++) { const k = i0 - W + 1 + j; if (k >= 0 && k < x.length) a += x[k] * tab[o + j]; }
    y[i] = a;
  }
  return y;
}
function fxBand(sr) {           // the band of S3 from DEMO_SOUNDS (the tracks the demo loaded), each track at -27 dBFS RMS
  const DUR = 8.0, n = Math.round(DUR * sr), D = window.DEMO_SOUNDS || {}, out = {};
  for (const name of ['riff', 'bass', 'drums']) {
    if (!D[name]) { out[name] = new Float32Array(n); continue; }
    const w = fxWav(D[name]), y = fxResample(w.x, w.sr, sr, n);
    let e = 0; for (const v of y) e += v * v; const k = Math.pow(10, -27 / 20) / Math.sqrt(e / n + 1e-20);
    for (let i = 0; i < n; i++) y[i] *= k;
    out[name] = y;
  }
  return out;
}
class PedalFX {
  constructor(sr) {
    this.sr = sr; this.bufs = null; this.pos = 0; this.t = 0; this.src = 'riff'; this.ph = 0; this.clip = 0; this.mPre = -100; this.clickT = 1.5; this.hard = 0;
    this.k = 1 - Math.exp(-1 / (0.015 * sr));
    // targets (P) and smoothed values (S)
    this.P = { f: 220, amp: 0.8, thr: -30, ratio: 1, att: 5, rel: 150, mk: 0, G: 1, tone: 20000, lvl: 1,
      bass: 0, mid: 0, treble: 0, lowF: 200, midF: 800, highF: 2500, lpf: 20000, D: 0.375 * sr, ff: 0, fb: 0, depth: 0, rate: 0.25, master: 1,
      gG: 1, gB: 1, gD: 1 };
    this.S = Object.assign({}, this.P);
    this.on = { comp: 0, drive: 0, eq: 0, lp: 0, delay: 0 };
    this.cg = 0; this.lt = 0; this.lb = 0; this.lh = 0; this.ic1 = 0; this.ic2 = 0; this.l1 = 0; this.l2 = 0;
    this.L = 1 << 17; this.xb = new Float32Array(this.L); this.yb = new Float32Array(this.L); this.w = 0;
    this.mIn = -100; this.mOut = -100; this.cnt = 0; this.report = null;
  }
  set(m) {
    if (m.buffers) { this.bufs = m.buffers; this.pos = 0; }
    if ('clip' in m) this.clip = m.clip ? 1 : 0;
    if ('hard' in m) this.hard = m.hard ? 1 : 0;
    if (m.clickT) this.clickT = m.clickT;
    if (m.restart || (m.src && m.src !== this.src)) { if (m.src) this.src = m.src; this.pos = 0; this.t = 0; }   // restart the loop only on Play or a new source
    for (const s of ['comp', 'drive', 'eq', 'lp', 'delay']) if (s in m) this.on[s] = m[s] ? 1 : 0;
    for (const key in this.P) if (key in m) {
      this.P[key] = key === 'D' ? m[key] * this.sr : m[key];
      if (m.jump) this.S[key] = this.P[key];
    }
    if (m.reset) { this.xb.fill(0); this.yb.fill(0); this.cg = 0; }
  }
  render(out) {
    const sr = this.sr, P = this.P, S = this.S, k = this.k, L = this.L, TP = 2 * Math.PI;
    for (let j = 0; j < out.length; j++) {
      for (const key in P) S[key] += k * (P[key] - S[key]);
      let x = 0;
      if (this.bufs && (this.src === 'riff' || this.src === 'bass' || this.src === 'drums' || this.src === 'mix')) {
        const B = this.bufs, i = this.pos; this.pos = (this.pos + 1) % B.riff.length;
        x = this.src === 'mix' ? S.gG * B.riff[i] + S.gB * B.bass[i] + S.gD * B.drums[i] : B[this.src][i];
      }
      else if (this.src === 'click') { const i = (Math.round(this.t * sr) % Math.round(this.clickT * sr)) - Math.round(0.05 * sr);
        x = i >= 0 && i < 0.03 * sr ? 0.45 * Math.exp(-i / (0.005 * sr)) * (0.75 * Math.sin(TP * 1600 * i / sr) + 0.25 * Math.sin(TP * 2900 * i / sr)) : 0; }
      else if (this.src === 'sine') { this.ph += TP * S.f / sr; if (this.ph > TP) this.ph -= TP; x = S.amp * Math.sin(this.ph); }
      else if (this.src === 'noise') { x = 0.15 * (Math.random() * 2 - 1); }
      const ax = Math.abs(x); this.mIn = Math.max(this.mIn - 20 / (0.3 * sr), 20 * Math.log10(ax + 1e-9));
      if (this.on.comp) {
        const lev = 20 * Math.log10(ax + 1e-9), over = Math.max(lev - S.thr, 0), tgt = -over * (1 - 1 / S.ratio);
        const c = Math.exp(-1 / ((tgt < this.cg ? S.att : S.rel) * 1e-3 * sr));
        this.cg = c * this.cg + (1 - c) * tgt;
        x *= Math.pow(10, (this.cg + S.mk) / 20);
      }
      if (this.on.drive) {
        x = this.hard ? Math.max(-1, Math.min(1, S.G * x)) : Math.tanh(S.G * x) / Math.tanh(S.G);
        this.lt += (1 - Math.exp(-TP * S.tone / sr)) * (x - this.lt); x = this.lt * S.lvl;
      }
      if (this.on.eq) {
        this.lb += (1 - Math.exp(-TP * S.lowF / sr)) * (x - this.lb);
        x = x + (Math.pow(10, S.bass / 20) - 1) * this.lb;
        const g = Math.tan(Math.PI * S.midF / sr), q = 1, c1 = 1 / (1 + g * (g + 1 / q)), c2 = g * c1, c3 = g * c2;
        const v3 = x - this.ic2, v1 = c1 * this.ic1 + c2 * v3, v2 = this.ic2 + c2 * this.ic1 + c3 * v3;
        this.ic1 = 2 * v1 - this.ic1; this.ic2 = 2 * v2 - this.ic2;
        x = x + (Math.pow(10, S.mid / 20) - 1) * v1 / q;
        this.lh += (1 - Math.exp(-TP * S.highF / sr)) * (x - this.lh);
        x = x + (Math.pow(10, S.treble / 20) - 1) * (x - this.lh);
      }
      if (this.on.lp) {
        const g = Math.tan(Math.PI * Math.min(S.lpf, 0.45 * sr) / sr), q = Math.SQRT1_2, c1 = 1 / (1 + g * (g + 1 / q)), c2 = g * c1, c3 = g * c2;
        const v3 = x - this.l2, v1 = c1 * this.l1 + c2 * v3, v2 = this.l2 + c2 * this.l1 + c3 * v3;
        this.l1 = 2 * v1 - this.l1; this.l2 = 2 * v2 - this.l2; x = v2;
      }
      let y = x;
      if (this.on.delay) {
        const D = Math.max(1, S.D + S.depth * sr * 0.5 * (1 - Math.cos(TP * S.rate * this.t)));
        const p = this.w - D, i0 = Math.floor(p), fr = p - i0, a = (i0 % L + L) % L, b = (a + 1) % L;
        const xd = (1 - fr) * this.xb[a] + fr * this.xb[b], yd = (1 - fr) * this.yb[a] + fr * this.yb[b];
        y = x + S.ff * xd + S.fb * yd;
        y = Math.max(-8, Math.min(8, y));
        this.xb[this.w] = x; this.yb[this.w] = y; this.w = (this.w + 1) % L;
      }
      this.mPre = Math.max(this.mPre - 20 / (0.5 * sr), 20 * Math.log10(Math.abs(y) + 1e-9));
      if (this.clip) y = Math.max(-1, Math.min(1, y));        // the master bus clips at full scale (S2)
      y *= S.master;
      const ay = Math.abs(y);                    // protection: transparent below 0.4, never above 0.5 (−6 dBFS)
      if (ay > 0.4) y = Math.sign(y) * (0.4 + 0.1 * Math.tanh((ay - 0.4) / 0.1));
      out[j] = y; this.t += 1 / sr;
      this.mOut = Math.max(this.mOut - 20 / (0.3 * sr), 20 * Math.log10(Math.abs(y) + 1e-9));
      if (++this.cnt >= 1024 && this.report) { this.cnt = 0; this.report({ inDb: this.mIn, gr: this.cg, outDb: this.mOut, preDb: this.mPre, t: this.t }); }
    }
  }
}
const FX = {
  ctx: null, node: null, gain: null, on: false, last: {}, btn: null, onstop: null, onmeter: null, locked: [], lockNote: null,
  async init() {
    if (this.ctx) return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.gain = this.ctx.createGain(); this.gain.gain.value = 0; this.gain.connect(this.ctx.destination);
    const buffers = fxBand(this.ctx.sampleRate);
    try {
      const src = PedalFX.toString() + `
        registerProcessor('pedal-fx', class extends AudioWorkletProcessor {
          constructor() { super(); this.s = new PedalFX(sampleRate);
            this.s.report = m => this.port.postMessage(m); this.port.onmessage = e => this.s.set(e.data); }
          process(i, o) { const ch = o[0]; this.s.render(ch[0]); for (let c = 1; c < ch.length; c++) ch[c].set(ch[0]); return true; }
        });`;
      const url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
      await this.ctx.audioWorklet.addModule(url);
      this.node = new AudioWorkletNode(this.ctx, 'pedal-fx', { outputChannelCount: [1] });
      this.node.port.onmessage = e => { if (this.onmeter) this.onmeter(e.data); };
      this.send = m => this.node.port.postMessage(m);
    } catch (e) {            // fallback for browsers without AudioWorklet
      const s = new PedalFX(this.ctx.sampleRate);
      s.report = m => { if (this.onmeter) this.onmeter(m); };
      this.node = this.ctx.createScriptProcessor(2048, 0, 1);
      this.node.onaudioprocess = ev => s.render(ev.outputBuffer.getChannelData(0));
      this.send = m => s.set(m);
    }
    this.send({ buffers });
    this.node.connect(this.gain);
  },
  set(m) { Object.assign(this.last, m); if (this.send) this.send(m); },
  async start() {
    await this.init(); await this.ctx.resume(); this.send(Object.assign({}, this.last, { jump: true, reset: true, restart: true }));
    const g = this.gain.gain, now = this.ctx.currentTime;
    g.cancelScheduledValues(now); g.setValueAtTime(g.value, now); g.setTargetAtTime(1, now, 0.01);
    this.on = true; this.label();
  },
  stop() {
    if (!this.on) return;
    const g = this.gain.gain, now = this.ctx.currentTime;
    g.cancelScheduledValues(now); g.setValueAtTime(g.value, now); g.setTargetAtTime(0, now, 0.01);
    this.on = false; this.label(); if (this.onstop) this.onstop();
  },
  toggle() { this.on ? this.stop() : this.start(); },
  label() { if (this.btn) { this.btn.textContent = this.on ? '■ Stop' : '▶ Play'; this.btn.classList.toggle('on', this.on); }
    for (const el of this.locked) { el.disabled = this.on; el.style.opacity = this.on ? 0.45 : ''; }
    if (this.lockNote) this.lockNote.style.visibility = this.on ? 'visible' : 'hidden'; },
  // controls that cannot change while the sound plays (the demo would restart or smear): stop, change, play again
  lockWhilePlaying(els) {
    this.locked = els;
    if (this.btn && !this.lockNote) { const n = document.createElement('span'); n.textContent = 'Stop to change the settings';
      n.style.cssText = 'margin-left:10px;color:#8a8f98;font-size:15px;visibility:hidden'; this.btn.after(n); this.lockNote = n; }
    this.label(); },
  bind(btn) { this.btn = btn; btn.onclick = () => this.toggle(); this.label(); },
};
window.addEventListener('message', e => { if (e.data === 'slide:stop') FX.stop(); });
window.addEventListener('pagehide', () => FX.stop());
