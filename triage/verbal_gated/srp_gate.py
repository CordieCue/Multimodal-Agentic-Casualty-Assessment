"""Is there audio coming from the steering direction?  MVDR (Capon) power, block by block.

For each BLOCK_S block of the dereverberated mics, an MVDR beam is pointed at every
direction inside the window (within WINDOW_DEG of the look direction in azimuth and
in elevation).  MVDR passes its own direction undistorted and puts nulls on what
comes from elsewhere, so its output power (the Capon spectrum, summed over BAND) is
how much sound arrives from that direction, however loud other directions are.
The window's level in a block is the strongest of its directions.

That level is compared with its own background: its FLOOR_QUANTILE over the take's
blocks.  A block has audio from the steering direction when it is at least
ACTIVE_DB above that background; steady noise from the window sets the background
and does not count.  The gate opens when at least MIN_ACTIVE_S of blocks have audio
from the window.  Nothing else is used: no speech model, no comparison with other
directions.

Directions use mic_array.py's frame (x right, y up, z forward): azimuth degrees
right of straight ahead, elevation degrees up.
"""

import math

import torch

from config import DEVICE, HOP, N_FFT, SR
from mic_array import C_SOUND, MICS

LOOK_AZ, LOOK_EL = 0.0, 0.0 # degrees: where steering_vector() points (straight ahead)
WINDOW_DEG = 15.0           # +- degrees around the look direction, in azimuth and in elevation
ACTIVE_DB = 6.0             # dB above the window's own background that counts as audio from it
FLOOR_QUANTILE = 0.2        # the window's background: this quantile of its level over the take
MIN_ACTIVE_S = 1.0          # s of blocks with audio from the window (counted in whole blocks)
BLOCK_S = 0.5               # s per estimate
BAND = (500.0, 4000.0)      # Hz summed; below ~500 Hz the 18 cm array can't tell directions apart
GRID_DEG = 2.0              # spacing of the window's directions
LOADING = 1e-2              # MVDR diagonal loading, re the mean mic power: stops it nulling a slightly mis-steered source

_grid = {}


def look_of(target):
    """teleops: a point (x, y, z) m in the array's axes -> (azimuth, elevation) degrees, as _window uses
    them (x = cos(el) sin(az), y = sin(el), z = cos(el) cos(az))."""
    x, y, z = (float(c) for c in target)
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))


def _window(channels, freqs, look=None):
    """The window's azimuths, elevations and unit-modulus steering vectors (Dw, Fb, M), cached.
    look: (azimuth, elevation) of the window's centre (teleops: a steering point); None = (LOOK_AZ, LOOK_EL), the only
    one cached (a steered window is built per take: ~3 MB each on the GPU)."""
    key = tuple(channels)
    if look is not None or key not in _grid:
        look_az, look_el = look if look is not None else (LOOK_AZ, LOOK_EL)
        off = torch.arange(-WINDOW_DEG, WINDOW_DEG + 1e-9, GRID_DEG, dtype=torch.float64, device=DEVICE)
        az, el = (g.reshape(-1) for g in torch.meshgrid(look_az + off, look_el + off, indexing="xy"))
        a, e = torch.deg2rad(az), torch.deg2rad(el)
        U = torch.stack([torch.cos(e) * torch.sin(a), torch.sin(e), torch.cos(e) * torch.cos(a)], -1)
        mics = torch.tensor([MICS[c] for c in channels], dtype=torch.float64, device=DEVICE)
        tau = -(U @ mics.T) / C_SOUND                                   # (Dw, M) arrival-time offsets
        A = torch.exp(-2j * math.pi * tau[:, None, :] * freqs[None, :, None])    # (Dw, Fb, M)
        if look is not None:
            return az, el, A
        _grid[key] = (az, el, A)
    return _grid[key]


def window_power(X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Capon power toward each window direction, summed over frequency: (Dw,).

    X : (M, Fb, T) STFT of one block, band only.   A : (Dw, Fb, M) steering vectors.
    P(u) = sum_f 1 / (a_f(u)^H R_f^-1 a_f(u)), R_f the block's loaded spatial covariance.
    """
    m = X.shape[0]
    R = torch.einsum("mft,nft->fmn", X, X.conj()) / X.shape[-1]          # (Fb, M, M)
    load = LOADING * R.diagonal(dim1=-2, dim2=-1).real.mean(-1)         # (Fb,)
    R = R + load[:, None, None] * torch.eye(m, dtype=R.dtype, device=DEVICE)
    q = torch.einsum("dfm,fmn,dfn->df", A.conj(), torch.linalg.inv(R), A).real
    return (1.0 / q.clamp_min(1e-30)).sum(-1)


def activity(Y: torch.Tensor, channels, look=None) -> dict:
    """Check the dereverberated (M, F, T) STFT ``Y`` for audio from the steering direction.

    Returns {"active", "window_s", "active_s", "blocks"}: whether the gate opens,
    the seconds of blocks with audio from the window, the seconds analysed, and
    per block its start (s), the window's strongest direction and its level in
    dB above the window's background.
    """
    freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR, dtype=torch.float64).to(DEVICE)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    az, el, A = _window(channels, freqs[band], look)
    X = Y[:, band]
    per = round(BLOCK_S * SR / HOP)
    starts = list(range(0, X.shape[-1], per))
    P = torch.stack([window_power(X[:, :, b:b + per], A) for b in starts], 1)   # (Dw, B)
    level, best = P.max(0)
    floor = float(level.quantile(FLOOR_QUANTILE))
    blocks, window = [], 0
    for b, lv, k in zip(starts, level.tolist(), best.tolist()):
        db = 10 * math.log10(max(lv, 1e-30) / max(floor, 1e-30))
        ok = db >= ACTIVE_DB
        n = min(per, X.shape[-1] - b)
        window += n if ok else 0
        blocks.append({"start_s": round(b * HOP / SR, 2), "azimuth": float(az[k]), "elevation": float(el[k]),
                       "level_db": round(db, 1), "frames": n, "in_window": ok})
    counted = sum(b["in_window"] for b in blocks)
    return {"active": counted >= round(MIN_ACTIVE_S / BLOCK_S), "window_s": round(window * HOP / SR, 2),
            "active_s": round(X.shape[-1] * HOP / SR, 2), "blocks": blocks}
