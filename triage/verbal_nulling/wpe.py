"""Dereverberation with nara_wpe's torch implementation."""

import torch
from nara_wpe.torch_wpe import wpe_v8

TAPS = 10               # length of the prediction filter, frames (80 ms)
DELAY = 3               # frames it may not touch: direct sound + early reflections
ITERATIONS = 3


def dereverb(Y: torch.Tensor) -> torch.Tensor:
    """Take the late reverberation out of the mic signals.

    Y : (M, F, T) complex.  Returns the same shape.
    """
    Z = wpe_v8(Y.permute(1, 0, 2), taps=TAPS, delay=DELAY,
               iterations=ITERATIONS, statistics_mode="full")       # (F, M, T)
    return Z.permute(1, 0, 2).contiguous()
