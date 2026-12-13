"""Mask -> covariances -> target RTF -> RTF-MVDR, all from torchaudio."""

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

from config import EPS

DELTA = 1e-4            # diagonal loading on the noise covariance, relative to its mean diagonal
RTF_ITERATIONS = 8      # power-method iterations
MIN_TARGET_FRAMES = 3.0 # a bin needs this much mask mass to trust its target stats

_psd = T.PSD()
_rtf_mvdr = T.RTFMVDR()


def target_rtf(Y: torch.Tensor, mask: torch.Tensor, steer: torch.Tensor,
               ref: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The target's relative transfer function, from the masked covariances.

    Bins where the mask found too little target to estimate anything from
    keep the geometric steering vector.

    Y : (M, F, T) complex.   mask : (F, T) speech mask.   steer : (F, M).
    Returns ``(rtf, psd_n)``: (F, M) normalised to the reference mic, and
    the (F, M, M) noise covariance it was whitened with.
    """
    psd_s = _psd(Y, mask)
    psd_n = _psd(Y, 1.0 - mask)
    rtf = F.rtf_power(psd_s, psd_n, ref, n_iter=RTF_ITERATIONS,
                      diagonal_loading=True, diag_eps=_loading(Y))
    rtf = rtf / (rtf[:, ref:ref + 1] + EPS)
    weak = (mask.sum(1) < MIN_TARGET_FRAMES) | ~torch.isfinite(rtf.abs().sum(-1))
    return torch.where(weak[:, None], steer, rtf), psd_n


def rtf_mvdr(Y: torch.Tensor, mask: torch.Tensor, steer: torch.Tensor, ref: int) -> torch.Tensor:
    """RTF-MVDR built from a speech mask.  Returns the (F, T) beamformed STFT."""
    rtf, psd_n = target_rtf(Y, mask, steer, ref)
    return _rtf_mvdr(Y, rtf, psd_n, ref, diagonal_loading=True,
                     diag_eps=_loading(Y), eps=EPS)


def _loading(Y: torch.Tensor) -> float:
    # torchaudio loads with diag_eps * trace; DELTA is relative to trace / M.
    return DELTA / Y.shape[0]
