/* Onset detection core of demos/onset-picking.html, tested with node against
   sessions/s4_estimation/estimators.py. */
// Spectral flux on a log-mel spectrogram (Bello et al. 2005; Müller 2021, FMP §6.1), same parameters
// as sessions/s4_estimation/estimators.py: Hann window 2048, hop 441 (10 ms at 44.1 kHz), centred
// frames (zero padding), 80 mel bands (HTK mel m = 2595 log10(1 + f / 700), triangles with
// Slaney area normalisation, as librosa htk=True), Y = log(1 + 100 |X_mel|),
// flux[m] = sum_k max(0, Y[m, k] - Y[m - 1, k]), normalised to a maximum of 1.
// Peak picking: a local maximum above (moving average over +-0.1 s) + delta, peaks closer than 50 ms merged.
// Evaluation: one-to-one matching within +-50 ms (closest pairs first), P, R, F (as mir_eval.onset).
const OnsetCore = (() => {
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
    for (let len = 2; len <= n; len <<= 1) {
      const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let i = 0; i < n; i += len) { let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) { const p = i + k, q = p + len / 2, vr = re[q] * cr - im[q] * ci, vi = re[q] * ci + im[q] * cr;
          re[q] = re[p] - vr; im[q] = im[p] - vi; re[p] += vr; im[p] += vi; const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t; } }
    }
  }
  const mel = f => 2595 * Math.log10(1 + f / 700), imel = m => 700 * (Math.pow(10, m / 2595) - 1);
  function melBank(sr, nfft, nm) {
    const pts = [], m1 = mel(sr / 2), nb = nfft / 2 + 1, W = [];
    for (let i = 0; i < nm + 2; i++) pts.push(imel(m1 * i / (nm + 1)));
    for (let b = 0; b < nm; b++) {
      const w = new Float64Array(nb), lo = pts[b], c = pts[b + 1], hi = pts[b + 2], s = 2 / (hi - lo);
      for (let k = 0; k < nb; k++) { const f = k * sr / nfft; w[k] = s * Math.max(0, Math.min((f - lo) / (c - lo), (hi - f) / (hi - c))); }
      W.push(w);
    }
    return W;
  }
  function flux(x, sr, nfft = 2048, hop = 441, nm = 80, gamma = 100) {
    const L = x.length, P = nfft / 2, xp = new Float64Array(L + 2 * P);
    xp.set(x, P);                                   // centred frames, zero padding (librosa default)
    const win = new Float64Array(nfft); for (let n = 0; n < nfft; n++) win[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / nfft);
    const W = melBank(sr, nfft, nm), M = 1 + Math.floor(L / hop), Y = [], nov = new Float64Array(M);
    for (let m = 0; m < M; m++) {
      const re = new Float64Array(nfft), im = new Float64Array(nfft);
      for (let n = 0; n < nfft; n++) re[n] = xp[m * hop + n] * win[n];
      fft(re, im);
      const p2 = new Float64Array(P + 1); for (let k = 0; k <= P; k++) p2[k] = re[k] * re[k] + im[k] * im[k];
      const y = new Float64Array(nm);
      for (let b = 0; b < nm; b++) { let s = 0; const w = W[b]; for (let k = 0; k <= P; k++) if (w[k]) s += w[k] * p2[k]; y[b] = Math.log1p(gamma * Math.sqrt(s)); }
      Y.push(y);
      if (m > 0) { let s = 0; for (let b = 0; b < nm; b++) s += Math.max(0, y[b] - Y[m - 1][b]); nov[m] = s; }
    }
    let mx = 1e-12; for (const v of nov) mx = Math.max(mx, v);
    for (let m = 0; m < M; m++) nov[m] /= mx;
    return { nov, dt: hop / sr, Y };
  }
  function average(nov, dt, avgS = 0.1) {
    const w = Math.max(1, Math.floor(avgS / dt + 1e-9)), M = nov.length, avg = new Float64Array(M);
    for (let m = 0; m < M; m++) { let s = 0; for (let j = -w; j <= w; j++) s += nov[Math.min(M - 1, Math.max(0, m + j))]; avg[m] = s / (2 * w + 1); }
    return avg;
  }
  // merged (optional array): receives the peaks above the threshold dropped because a higher peak is closer than minGap
  function peaks(nov, avg, dt, delta, minGap = 0.05, merged = null) {
    const out = [];
    for (let m = 1; m < nov.length - 1; m++) {
      if (nov[m] >= nov[m - 1] && nov[m] > nov[m + 1] && nov[m] > avg[m] + delta) {
        if (out.length && (m - out[out.length - 1]) * dt < minGap) {
          if (nov[m] > nov[out[out.length - 1]]) { if (merged) merged.push(out[out.length - 1]); out[out.length - 1] = m; }
          else if (merged) merged.push(m);
          continue;
        }
        out.push(m);
      }
    }
    return out;
  }
  function evaluate(ref, est, tol = 0.05) {
    const pairs = [];
    ref.forEach((r, i) => est.forEach((e, j) => { const d = Math.abs(r - e); if (d <= tol) pairs.push([d, i, j]); }));
    pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const ur = new Set(), ue = new Set();
    for (const [, i, j] of pairs) if (!ur.has(i) && !ue.has(j)) { ur.add(i); ue.add(j); }
    const tp = ur.size, P = est.length ? tp / est.length : 0, R = ref.length ? tp / ref.length : 0;
    return { tp, fp: est.length - tp, fn: ref.length - tp, P, R, F: P + R ? 2 * P * R / (P + R) : 0, refHit: ur, estHit: ue };
  }
  return { flux, average, peaks, evaluate };
})();
if (typeof module !== 'undefined') module.exports = OnsetCore;
