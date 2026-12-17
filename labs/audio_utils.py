"""audio_utils.py: small helpers shared by the labs of Music Signal Processing.

Put this file next to your lab notebook. It builds sounds as functions of time, plays, plots and
plots: everything the lecture derives, you write yourself in the notebook.

Outside a notebook (a lab run as a Python script, lab.py), play() cannot show a player: it writes
each sound to the folder lab_sounds/ and prints the file name; if the package sounddevice is
installed (uv add sounddevice), it also plays the sound and waits until the end.

    from audio_utils import time_axis, silence, add_at, play, plot_wave, plot_piano_roll
"""
from pathlib import Path

import re

import numpy as np
import matplotlib.pyplot as plt

SR = 44100   # samples per second used in every lab (Session 2 explains this number)
EMBED_STEP = 1   # the course website sets 2 (lighter pages); keep 1 in your notebook
SOUND_DIR = Path("lab_sounds")   # where play() writes the sounds when there is no notebook
_count = 0


# --- A sound as a function of time (Session 1) ----------------------------------------------------
# With these three functions, Session 1 controls every sound as in the lecture: times in seconds,
# frequencies in hertz, amplitudes. They hide how a sound is stored (SR values per second, each one a
# number): Session 2 explains it, and in the Session 2 lab you write these functions yourself.

def time_axis(dur):
    """The time t of a sound lasting dur seconds, from 0 to dur (in seconds).

    Use it as the t of the lecture's formulas: np.cos(2 * np.pi * 440 * t) is the pure tone at
    440 Hz. Two sounds built with the same dur can be added or multiplied.
    """
    return np.arange(int(round(dur * SR))) / SR


def silence(dur):
    """A silent sound of dur seconds, to add other sounds into with add_at."""
    return np.zeros_like(time_axis(dur))


def add_at(out, x, start):
    """Add the sound x into the sound out, `start` seconds after the beginning of out.

    out is changed in place (and returned); the part of x that goes past the end of out is dropped.
    """
    i0 = int(round(start * SR))
    x = np.asarray(x, dtype=float)[:max(len(out) - i0, 0)]
    out[i0:i0 + len(x)] += x
    return out


def in_notebook():
    """True in a Jupyter notebook (browser, VS Code), False in a plain Python script or console."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except ImportError:
        return False


def _play_outside_notebook(x, sr, label, path=None):
    """Write x to lab_sounds/ (unless it is already a file), print its name, play it if possible."""
    global _count
    if path is None:
        from scipy.io import wavfile
        _count += 1
        SOUND_DIR.mkdir(exist_ok=True)
        name = re.sub(r"[^a-z0-9]+", "_", (label or "sound").lower()).strip("_")[:40]
        path = SOUND_DIR / f"{_count:02d}_{name}.wav"
        wavfile.write(path, sr, (0.9 * x / np.max(np.abs(x)) * 32767).astype(np.int16))
    print(f"  sound: {path}")
    try:
        import sounddevice
    except (ImportError, OSError):            # not installed, or no PortAudio library (Linux)
        return                                # open the file to listen
    if x is None:
        import soundfile
        x, sr = soundfile.read(path)                  # .wav or .flac
    sounddevice.play(x / np.max(np.abs(x)), sr)
    sounddevice.wait()


def play(x, sr=SR, label=None):
    """Show an audio player for x: a 1-D numpy array, a list of arrays, or the path of a sound file.

    The player scales the sound so that its largest sample reaches full scale (start with a low
    volume). A list of arrays is played as one sound, one after the other with a short silence in
    between, so the sounds of a list keep their relative levels.
    """
    if label:
        print(label)
    if isinstance(x, (str, Path)):
        if not in_notebook():
            return _play_outside_notebook(None, sr, label, path=x)
        from IPython.display import Audio, display
        display(Audio(filename=str(x)))
        return
    if isinstance(x, (list, tuple)):
        gap = np.zeros(int(0.3 * sr))
        x = np.concatenate([np.concatenate([np.asarray(s, float), gap]) for s in x])
    x = np.asarray(x, dtype=float)
    if np.max(np.abs(x)) < 1e-9:           # e.g. two opposite tones: only rounding errors are left
        print("silence (every sample is 0, up to rounding errors)")
        return
    if not in_notebook():
        return _play_outside_notebook(x, sr, label)
    from IPython.display import Audio, display
    if EMBED_STEP > 1 and sr == SR:        # website only, 44.1 kHz sounds: low-pass, then keep one sample in EMBED_STEP
        from scipy.signal import resample_poly
        x, sr = resample_poly(x, 1, EMBED_STEP), sr // EMBED_STEP
    display(Audio(x, rate=sr, normalize=True))


def plot_wave(x, sr=SR, start=0.0, dur=None, ax=None, **kwargs):
    """Plot x against time (in ms if dur < 0.1 s, else in s), from `start` for `dur` seconds."""
    x = np.asarray(x, dtype=float)
    i0 = int(start * sr)
    i1 = len(x) if dur is None else min(len(x), i0 + int(dur * sr))
    t = np.arange(i0, i1) / sr
    ms = dur is not None and dur < 0.1
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 2.5))
    ax.plot(t * 1000 if ms else t, x[i0:i1], **kwargs)
    ax.set_xlabel("time (ms)" if ms else "time (s)")
    ax.set_ylabel("amplitude")
    if "label" in kwargs:
        ax.legend(loc="upper right")
    return ax


def plot_piano_roll(notes, ax=None):
    """Draw a list of notes as a piano roll.

    Each note is any object with .start and .end (seconds) and .pitch (MIDI note number), such as
    the notes of a pretty_midi instrument. Darker bars are louder notes (higher velocity).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    for n in notes:
        v = getattr(n, "velocity", 100) / 127
        ax.add_patch(plt.Rectangle((n.start, n.pitch - 0.4), n.end - n.start, 0.8,
                                   color=plt.cm.Blues(0.35 + 0.65 * v)))
    ps = [n.pitch for n in notes]
    ax.set_xlim(0, max(n.end for n in notes) + 0.1)
    ax.set_ylim(min(ps) - 2, max(ps) + 2)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("MIDI note number p")
    ax.grid(axis="y", alpha=0.3)
    return ax

