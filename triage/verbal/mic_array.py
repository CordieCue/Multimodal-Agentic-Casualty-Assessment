"""The 8-mic array: where the mics are, which ones are used, where it looks."""

import torch

from config import DEVICE, EPS, N_FFT, SR

# Physical mic positions in metres, (x right, y up, z forward).  Row N is WAV
# channel N: channel 0 is the leftmost mic, channel 1 the bottom-left one,
# and the rest follow anticlockwise.
MICS = [
    [-0.0900,  +0.0000,  +0.020],   # 0  left
    [-0.0636,  -0.0636,  -0.020],   # 1  bottom-left
    [+0.0000,  -0.0900,  +0.020],   # 2  bottom
    [+0.0636,  -0.0636,  -0.020],   # 3  bottom-right
    [+0.0900,  +0.0000,  +0.020],   # 4  right
    [+0.0636,  +0.0636,  -0.020],   # 5  top-right
    [+0.0000,  +0.0900,  +0.020],   # 6  top
    [-0.0636,  +0.0636,  -0.020],   # 7  top-left
]
NUM_MICS = len(MICS)
C_SOUND = 343
TARGET_DIST = 1.5           # virtual distance of the boresight target, metres
PREFERRED_REF = 0           # channel 0 is the reference mic when it is in use


def active_channels(ignore) -> list[int]:
    """The 0-based channels left once the ``ignore`` indices are dropped."""
    bad = [i for i in ignore if not 0 <= i < NUM_MICS]
    if bad:
        raise SystemExit(f"--ignore: mic indices must be 0..{NUM_MICS - 1}, got {bad}")
    channels = [c for c in range(NUM_MICS) if c not in ignore]
    if len(channels) < 2:
        raise SystemExit("--ignore: need at least 2 mics left to beamform")
    return channels


def reference_index(channels) -> int:
    """Row of the reference mic within ``channels``."""
    return channels.index(PREFERRED_REF) if PREFERRED_REF in channels else 0


def steering_vector(channels, target=None) -> torch.Tensor:
    """Free-field steering vector toward boresight, normalised to the reference.

    Returns (F, M) complex128 on the pipeline's STFT grid, for the M mics
    in ``channels``.
    target: None = boresight at TARGET_DIST; else a point (x, y, z) in metres, in the array's axes
    (teleops 2026-10-21: the hook for steering; nothing feeds it now).
    """
    mics = torch.tensor([MICS[c] for c in channels], dtype=torch.float64, device=DEVICE)
    target = torch.tensor([0.0, 0.0, TARGET_DIST] if target is None else [float(c) for c in target],
                          dtype=torch.float64, device=DEVICE)
    freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR, dtype=torch.float64, device=DEVICE)

    dists = torch.linalg.norm(mics - target, dim=1)                 # (M,)
    d_ref = dists[reference_index(channels)]
    taus = (dists - d_ref) / C_SOUND
    phase = torch.exp(-2j * torch.pi * freqs[:, None] * taus[None, :])
    return (d_ref / (dists + EPS))[None, :] * phase                 # (F, M)
