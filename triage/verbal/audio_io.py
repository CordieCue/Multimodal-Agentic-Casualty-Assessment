"""Getting audio in (a wav, or the Pico array) and out (wavs)."""

import soundfile
import torch
import torchaudio

from config import SR
from mic_array import NUM_MICS

PICO_SR = 16000             # mic8.py's SAMPLE_RATE; record_array does not report it
SAVE_PEAK = 0.9             # the array's levels are tiny, so saved stages are scaled to this


def load(path) -> tuple[torch.Tensor, int]:
    """Read an 8-channel wav as a float32 (8, N) tensor and its sample rate."""
    x, sr = torchaudio.load(str(path))
    if x.shape[0] != NUM_MICS:
        raise SystemExit(f"{path} has {x.shape[0]} channel(s), expected {NUM_MICS}")
    return x, sr


def record(seconds: int) -> tuple[torch.Tensor, int]:
    """Record ``seconds`` from the Pico array as a float32 (8, N) tensor."""
    from pico_driver import record_array        # needs pyserial, so only on demand

    return torch.from_numpy(record_array(seconds)).float(), PICO_SR


def save_recording(path, x: torch.Tensor, sr: int) -> None:
    """Keep a take exactly as recorded: 24-bit, no gain.

    (torchaudio.save only writes 16-bit, which would cost the quiet array
    signal most of its resolution.)
    """
    soundfile.write(str(path), x.T.cpu().numpy(), sr, subtype="PCM_24")


def save(path, x: torch.Tensor) -> None:
    """Write a stage's signal at SR, peak-normalised so it is audible."""
    x = x.detach().float().cpu()
    if x.dim() == 1:
        x = x[None]
    torchaudio.save(str(path), x * (SAVE_PEAK / x.abs().max().clamp_min(1e-9)), SR)
