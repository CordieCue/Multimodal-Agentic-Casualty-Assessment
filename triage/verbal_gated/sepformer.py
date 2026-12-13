"""SepFormer (WHAM! 16 kHz enhancement) and the mask taken from what it keeps."""

from pathlib import Path

import torch
from speechbrain.inference.separation import SepformerSeparation

from config import DEVICE, EPS

HF_SOURCE = "speechbrain/sepformer-wham16k-enhancement"
SAVE_DIR = Path(__file__).resolve().parent / "pretrained_models/sepformer-wham16k-enhancement"


class Sepformer:
    def __init__(self) -> None:
        self.model = SepformerSeparation.from_hparams(
            source=HF_SOURCE, savedir=str(SAVE_DIR), run_opts={"device": str(DEVICE)})

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance a mono (N,) signal; the result sits at the input's level.

        SepFormer was trained on near-full-scale input with an SI-SNR loss,
        so the input is peak-normalised first and the output, whose gain and
        sign are arbitrary, is least-squares fitted back onto the input.
        """
        scale = 0.9 / (x.abs().max() + EPS)
        xs = (x * scale).float().to(DEVICE)
        s = self.model.separate_batch(xs[None])[0, :, 0]
        g = (xs * s).sum() / (s.pow(2).sum() + EPS)
        return (g * s / scale).to(x.dtype)


def speech_mask(S: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Ideal-ratio speech mask of SepFormer's output ``S`` within its input ``D``.

    ``S`` is first aligned to ``D`` with a per-bin complex least-squares
    gain; the mask is then the share of each cell's energy that the aligned
    estimate accounts for, against the residual.

    S, D : (F, T) complex.  Returns (F, T) in [0, 1].
    """
    a = (D * S.conj()).sum(1) / (S.abs().pow(2).sum(1) + EPS)       # (F,)
    Sa = a[:, None] * S
    target = Sa.abs().pow(2)
    residual = (D - Sa).abs().pow(2)
    return torch.nan_to_num(target / (target + residual + EPS)).clamp(0.0, 1.0)
