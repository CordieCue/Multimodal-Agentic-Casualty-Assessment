"""The 8-mic array: where the mics are, which ones are used, where it looks.

Where it looks is the target: the casualty's face as a point (x, y, z) in metres in
the array's frame, with the origin at the centre of the mic ring, x right, y up and
z forward (the way the array faces).  It changes from take to take (the camera and
LiDAR supply it), so it is passed in, never fixed here.

Two arrays are known (ARRAYS): the first 18 cm ring and, since 2026-10-24, the 20.8 cm one (ARRAY, the
default); use_array() switches, e.g. to replay a take recorded with the first one.

The array may be mounted upside down (turned 180 deg about its forward axis).  Then
flip_array(True) negates every mic's x and y in place, so the steering vectors and
the directions (doa.py imports MICS) come out in the upright frame of the camera and
the target instead of the array's own.
"""

import math

import torch

from config import DEVICE, EPS, N_FFT, SR

# Physical mic positions in metres, (x right, y up, z forward), one table per array.  Row N is WAV
# channel N (Mic N+1): channel 0 is the leftmost mic, channel 1 the bottom-left one, and the rest
# follow anticlockwise (seen from behind the array, looking where it faces).
_R18, _D18 = 0.090, 0.090 / math.sqrt(2)
_R21, _D21 = 0.104, 0.104 / math.sqrt(2)
ARRAYS = {
    # the first array: 18 cm ring, axis mics 2 cm forward, diagonals 2 cm back.  Every take recorded
    # up to 2026-10-23 (Pipeline/runs/, the rover's runs up to then) was made with it.
    "ring18": [
        [-_R18,   0.0,  +0.020],   # 0  Mic 1  left
        [-_D18, -_D18,  -0.020],   # 1  Mic 2  bottom-left
        [  0.0, -_R18,  +0.020],   # 2  Mic 3  bottom
        [+_D18, -_D18,  -0.020],   # 3  Mic 4  bottom-right
        [+_R18,   0.0,  +0.020],   # 4  Mic 5  right
        [+_D18, +_D18,  -0.020],   # 5  Mic 6  top-right
        [  0.0, +_R18,  +0.020],   # 6  Mic 7  top
        [-_D18, +_D18,  -0.020],   # 7  Mic 8  top-left
    ],
    # since 2026-10-24: 20.8 cm ring (radius 10.4 cm), the user's coordinates: axis mics 4 cm forward of the
    # diagonals.  Mic 8 (top-left) is given 4 cm forward too, unlike the other diagonals - as given.
    "ring21": [
        [-_R21,   0.0,  0.040],    # 0  Mic 1  left
        [-_D21, -_D21,  0.000],    # 1  Mic 2  bottom-left
        [  0.0, -_R21,  0.040],    # 2  Mic 3  bottom
        [+_D21, -_D21,  0.000],    # 3  Mic 4  bottom-right
        [+_R21,   0.0,  0.040],    # 4  Mic 5  right
        [+_D21, +_D21,  0.000],    # 5  Mic 6  top-right
        [  0.0, +_R21,  0.040],    # 6  Mic 7  top
        [-_D21, +_D21,  0.040],    # 7  Mic 8  top-left
    ],
}
DEFAULT_ARRAY = "ring21"    # the rover's array since 2026-10-24
ARRAY = DEFAULT_ARRAY        # the array in use; use_array("ring18") to replay takes made with the first one
MICS = [list(m) for m in ARRAYS[ARRAY]]
NUM_MICS = len(MICS)
C_SOUND = 343
MIN_TARGET_DIST = 0.3       # metres; a "target" closer than this is inside or touching the array
PREFERRED_REF = 0           # channel 0 is the reference mic when it is in use
FLIPPED = False             # flip_array(): the array is mounted upside down
MIRRORED = False            # mirror_array(): the array is mounted left-right mirrored
YFLIPPED = False            # yflip_array(): the array's top and bottom are swapped, left/right right


def use_array(name) -> str:
    """Switch MICS, in place so every module that imported it sees the change, to the array ``name``
    (a key of ARRAYS), with no mounting correction; flip / mirror / yflip apply on top afterwards.
    SRP-PHAT's cached direction grid (doa._grid) is built on the geometry, so it is cleared.  -> name."""
    global ARRAY, FLIPPED, MIRRORED, YFLIPPED
    if name not in ARRAYS:
        raise SystemExit(f"array {name!r}: one of {', '.join(ARRAYS)}")
    MICS[:] = [list(m) for m in ARRAYS[name]]
    ARRAY, FLIPPED, MIRRORED, YFLIPPED = name, False, False, False
    import sys
    if "doa" in sys.modules:
        sys.modules["doa"]._grid.clear()
    return name


def flip_array(flipped=True) -> bool:
    """Say whether the array is mounted upside down (turned 180 deg about z).

    Negates every mic's x and y in MICS in place when that changes, so every
    module that imported MICS sees the mics where they really are: left/right
    and top/bottom swapped.  Returns the state.
    """
    global FLIPPED
    if bool(flipped) != FLIPPED:
        for m in MICS:
            m[0], m[1] = -m[0], -m[1]
        FLIPPED = bool(flipped)
    return FLIPPED


def yflip_array(yflipped=True) -> bool:
    """Say whether the array's top and bottom are swapped while left and right are
    right (y negated only): the camera says a face is above the lens, the mics say
    the voice is below.  Negates every mic's y in place.  Returns the state."""
    global YFLIPPED
    if bool(yflipped) != YFLIPPED:
        for m in MICS:
            m[1] = -m[1]
        YFLIPPED = bool(yflipped)
    return YFLIPPED


def mirror_array(mirrored=True) -> bool:
    """Say whether the array is mounted left-right mirrored: its "left" mic on
    the right, the top still at the top (found on rover1 on 2026-10-22, after the
    array was handled: azimuths came out with the right sign only with x negated,
    elevations only with y as it is).  Negates every mic's x in place.  Combines
    with flip_array (both = y negated only).  Returns the state.
    """
    global MIRRORED
    if bool(mirrored) != MIRRORED:
        for m in MICS:
            m[0] = -m[0]
        MIRRORED = bool(mirrored)
    return MIRRORED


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


def check_target(target) -> tuple[float, float, float]:
    """The target as three floats (x, y, z) in metres, or SystemExit if it is not one."""
    try:
        x, y, z = (float(v) for v in target)
    except (TypeError, ValueError):
        raise SystemExit(f"target: need three numbers x y z in metres, got {target!r}")
    if not all(map(math.isfinite, (x, y, z))) or math.hypot(x, y, z) < MIN_TARGET_DIST:
        raise SystemExit(f"target: ({x}, {y}, {z}) m is not a point at least {MIN_TARGET_DIST} m "
                         "from the array")
    return x, y, z


def direction(target) -> tuple[float, float]:
    """Azimuth and elevation of the target, in degrees right of and above straight ahead."""
    x, y, z = check_target(target)
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))


def steering_vector(channels, target) -> torch.Tensor:
    """Free-field steering vector toward the target point, normalised to the reference.

    Returns (F, M) complex128 on the pipeline's STFT grid, for the M mics
    in ``channels``.
    """
    mics = torch.tensor([MICS[c] for c in channels], dtype=torch.float64, device=DEVICE)
    target = torch.tensor(check_target(target), dtype=torch.float64, device=DEVICE)
    freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR, dtype=torch.float64, device=DEVICE)

    dists = torch.linalg.norm(mics - target, dim=1)                 # (M,)
    d_ref = dists[reference_index(channels)]
    taus = (dists - d_ref) / C_SOUND
    phase = torch.exp(-2j * torch.pi * freqs[:, None] * taus[None, :])
    return (d_ref / (dists + EPS))[None, :] * phase                 # (F, M)
