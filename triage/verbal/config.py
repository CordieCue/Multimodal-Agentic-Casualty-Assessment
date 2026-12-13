"""Shared settings: the device, the sample rate and the STFT grid."""

import os
from pathlib import Path

import torch
import torchaudio.transforms as T

# PIPELINE_DEVICE=cpu forces the CPU (e.g. a small test GPU that the vision models already use); default unchanged
DEVICE = torch.device(os.environ.get("PIPELINE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))

# Pretrained models ship inside this package (script_dir/pretrained_models), so
# it stays self-contained after it is copied or moved.  Override with the
# PIPELINE_MODELS_DIR environment variable to point at a different location.
HERE = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("PIPELINE_MODELS_DIR", HERE / "pretrained_models"))

SR = 16000              # everything runs at SepFormer's rate
N_FFT = 512
HOP = 128
EPS = 1e-10

# The array's levels are tiny (peaks of a few hundredths of full scale), so
# the covariance solves are done in double precision.
_spectrogram = T.Spectrogram(n_fft=N_FFT, hop_length=HOP, power=None).to(DEVICE, torch.float64)
_inverse = T.InverseSpectrogram(n_fft=N_FFT, hop_length=HOP).to(DEVICE, torch.float64)


def stft(x: torch.Tensor) -> torch.Tensor:
    """(..., N) real -> (..., F, T) complex128 on DEVICE."""
    return _spectrogram(x.to(DEVICE, torch.float64))


def istft(X: torch.Tensor, length: int) -> torch.Tensor:
    """(..., F, T) complex -> (..., length) float64."""
    return _inverse(X, length)
