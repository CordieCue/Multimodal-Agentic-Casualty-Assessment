"""Polish for the pipeline's final audio: a 100 Hz high-pass and a de-esser.

Both filters are ordinary scipy Butterworth designs run forwards and backwards
(zero-phase), so nothing is shifted in time and the code stays short.

Everything works on one mono float array.  The de-esser is level-dependent, so
feed it a peak-normalised signal (~0.9) and its thresholds are plain dBFS.
"""

import numpy as np
from scipy.signal import butter, lfilter, sosfiltfilt

EPS = 1e-10


def highpass(x, sr, cutoff=100.0, order=2):
    """Remove everything below `cutoff` Hz: rumble, desk thumps, handling noise."""
    sos = butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def lowpass(x, sr, cutoff, order=2):
    """Keep everything below `cutoff` Hz; used to slice the band for the de-esser."""
    sos = butter(order, cutoff, btype="lowpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def de_esser(x, sr, split=5000.0, threshold_db=-35.0, ratio=4.0, tau_ms=20.0):
    """Stop hard 's' sounds from hissing.

    Split the signal at `split` Hz into a low and a high band.  The high band
    carries the sibilance; follow how loud it is and, whenever it climbs above
    `threshold_db` (dBFS), pull it down by `ratio`:1.  The low band is untouched,
    so the voice itself does not change.
    """
    low = lowpass(x, sr, split)
    high = x - low                                  # sibilance band

    level_db = 20.0 * np.log10(_follow(np.abs(high), sr, tau_ms) + EPS)
    gain_db = np.minimum(0.0, (threshold_db - level_db) * (1.0 - 1.0 / ratio))
    return low + high * 10.0 ** (gain_db / 20.0)


def _follow(rectified, sr, tau_ms):
    """One-pole envelope follower: how strong the band has been recently."""
    a = np.exp(-1.0 / (sr * tau_ms / 1000.0))
    return lfilter([1.0 - a], [1.0, -a], rectified)


def postprocess(x, sr, hp_cutoff=100.0):
    """The final polish, in order: 100 Hz high-pass, then the de-esser."""
    x = highpass(x, sr, cutoff=hp_cutoff)
    x = de_esser(x, sr)
    return x.astype(np.float32)