/* Live additive engine, shared by every demo.
   x(t) = Σ_i a_i cos(φ_i(t) + θ_i),  dφ_i/dt = 2π f_i (1 + d sin(2π r t))   (sum of partials, optional vibrato)
   Optional sample-and-hold at rate h (aliasing demo): y(t) = x(⌊t h⌋ / h).
   Optional quantisation to b bits on [-1, 1) (quantisation demo): y = Δ round((x + d) / Δ), Δ = 2 / 2^b,
   with d = 0 or TPDF dither of ±1 step; then an optional playback gain g: y ← g y.
   Targets (f_i, a_i, θ_i) glide with a one-pole smoother (τ = 15 ms): parameters can change
   while the sound plays, without clicks. Start/stop fades: τ = 10 ms (AGENT.md §1.5).
   Stops when reveal.js leaves the slide (it posts "slide:stop" to every iframe). */
class LiveSynth {
  constructor(sr) {
    const M = 256; this.sr = sr; this.M = M; this.N = 0; this.t = 0;
    this.f = new Float64Array(M); this.a = new Float64Array(M); this.th = new Float64Array(M);
    this.F = new Float64Array(M); this.A = new Float64Array(M); this.TH = new Float64Array(M);
    this.ph = new Float64Array(M); this.hold = 0; this.hn = -1; this.hv = 0; this.vd = 0; this.vr = 5.5;
    this.qb = 0; this.qd = 0; this.post = 1;
    this.k = 1 - Math.exp(-1 / (0.015 * sr));
  }
  set(m) {
    if (m.partials) {
      const p = m.partials, n = Math.min(p.length, this.M);
      for (let i = 0; i < this.M; i++) {
        if (i < n) { this.f[i] = p[i][0]; this.a[i] = p[i][1]; this.th[i] = p[i][2] || 0; }
        else this.a[i] = 0;
      }
      this.N = Math.max(this.N, n);
    }
    if ('hold' in m) this.hold = m.hold;
    if ('vib' in m) { this.vd = m.vib[0]; this.vr = m.vib[1]; }
    if ('quant' in m) { this.qb = m.quant[0]; this.qd = m.quant[1] ? 1 : 0; }
    if ('post' in m) this.post = m.post;
  }
  render(out) {
    const sr = this.sr, k = this.k, N = this.N, TWO_PI = 2 * Math.PI;
    for (let j = 0; j < out.length; j++) {
      const vib = 1 + this.vd * Math.sin(TWO_PI * this.vr * this.t);
      let v = 0;
      for (let i = 0; i < N; i++) {
        if (this.A[i] < 1e-7 && this.a[i] === 0) { this.A[i] = 0; this.F[i] = this.f[i]; this.TH[i] = this.th[i]; continue; }
        if (this.A[i] === 0) { this.F[i] = this.f[i]; this.TH[i] = this.th[i]; }   // new partial: no glide from 0 Hz
        this.F[i] += k * (this.f[i] - this.F[i]); this.A[i] += k * (this.a[i] - this.A[i]); this.TH[i] += k * (this.th[i] - this.TH[i]);
        let ph = this.ph[i] + TWO_PI * this.F[i] * vib / sr; if (ph > TWO_PI) ph -= TWO_PI; this.ph[i] = ph;
        if (this.F[i] * vib < sr / 2) v += this.A[i] * Math.cos(ph + this.TH[i]);
      }
      if (this.hold > 0) { const n = Math.floor(this.t * this.hold); if (n !== this.hn) { this.hn = n; this.hv = v; } v = this.hv; }
      if (this.qb > 0) { const D = 2 / Math.pow(2, this.qb); if (this.qd) v += (Math.random() - Math.random()) * D; v = Math.round(v / D) * D; }
      v *= this.post;
      out[j] = Math.max(-1, Math.min(1, v));
      this.t += 1 / sr;
    }
  }
}
const Live = {
  ctx: null, node: null, gain: null, on: false, last: {}, btn: null, onstop: null,
  async init() {
    if (this.ctx) return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.gain = this.ctx.createGain(); this.gain.gain.value = 0; this.gain.connect(this.ctx.destination);
    try {
      const src = LiveSynth.toString() + `
        registerProcessor('live-synth', class extends AudioWorkletProcessor {
          constructor() { super(); this.s = new LiveSynth(sampleRate); this.port.onmessage = e => this.s.set(e.data); }
          process(i, o) { const ch = o[0]; this.s.render(ch[0]); for (let c = 1; c < ch.length; c++) ch[c].set(ch[0]); return true; }
        });`;
      const url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
      await this.ctx.audioWorklet.addModule(url);
      this.node = new AudioWorkletNode(this.ctx, 'live-synth', { outputChannelCount: [1] });
      this.send = m => this.node.port.postMessage(m);
    } catch (e) {            // fallback for browsers without AudioWorklet (e.g. some file:// contexts)
      const s = new LiveSynth(this.ctx.sampleRate);
      this.node = this.ctx.createScriptProcessor(2048, 0, 1);
      this.node.onaudioprocess = ev => s.render(ev.outputBuffer.getChannelData(0));
      this.send = m => s.set(m);
    }
    this.node.connect(this.gain);
  },
  set(m) { Object.assign(this.last, m); if (this.send) this.send(m); },
  async start(fade = true) {
    await this.init(); await this.ctx.resume(); this.send(this.last);
    const g = this.gain.gain, now = this.ctx.currentTime;
    g.cancelScheduledValues(now); g.setValueAtTime(g.value, now);
    if (fade) g.setTargetAtTime(1, now, 0.01);
    this.on = true; this.label();
  },
  stop() {
    if (!this.on) return;
    const g = this.gain.gain, now = this.ctx.currentTime;
    g.cancelScheduledValues(now); g.setValueAtTime(g.value, now); g.setTargetAtTime(0, now, 0.01);
    this.on = false; this.label(); if (this.onstop) this.onstop();
  },
  toggle() { this.on ? this.stop() : this.start(); },
  label() { if (this.btn) { this.btn.textContent = this.on ? '■ Stop' : '▶ Play'; this.btn.classList.toggle('on', this.on); } },
  bind(btn, onclick) { this.btn = btn; btn.onclick = onclick || (() => this.toggle()); this.label(); },
};
// Normalise a list of amplitudes: target RMS 0.12, peak (zero phases: Σ|a|) at most 0.5 (≈ −6 dBFS).
const liveNorm = (amps, rms = 0.12) => {
  let s1 = 0, s2 = 0; for (const a of amps) { s1 += Math.abs(a); s2 += a * a / 2; }
  return s2 > 0 ? Math.min(rms / Math.sqrt(s2), 0.5 / s1) : 0;
};
window.addEventListener('message', e => { if (e.data === 'slide:stop') Live.stop(); });
window.addEventListener('pagehide', () => Live.stop());
