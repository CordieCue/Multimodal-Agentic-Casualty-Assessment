"""Mask -> covariances -> target RTF -> RTF-MVDR, all from torchaudio."""

import torch
import torchaudio.functional as F
import torchaudio.transforms as T

from config import EPS

DELTA = 1e-4            # diagonal loading on the noise covariance, relative to its mean diagonal
RTF_ITERATIONS = 8      # power-method iterations
MIN_TARGET_FRAMES = 3.0 # a bin needs this much mask mass to trust its target stats
INTERFERER_WEIGHT = 1.0     # the interferers' covariance, relative to the noise's, added to the noise
MIN_INTERFERER_FRAMES = 25  # frames (0.2 s) where only interferers talk; fewer -> no null on them
GEO_NULL_WEIGHT = 10.0      # a geometric null: its rank-1 covariance, relative to the noise's mean eigenvalue

_psd = T.PSD()
_rtf_mvdr = T.RTFMVDR()


def target_rtf(Y: torch.Tensor, mask: torch.Tensor, steer: torch.Tensor, ref: int,
               target_frames=None, interferer_frames=None, null_steer=()) -> tuple[torch.Tensor, torch.Tensor]:
    """The target's relative transfer function, from the masked covariances.

    Bins where the mask found too little target to estimate anything from
    keep the geometric steering vector.

    target_frames (T,) bool, optional: frames an in-window speaker talks in; the
    target's covariance is taken over these frames only, so another talker's
    frames cannot pull the RTF their way.  interferer_frames (T,) bool, optional:
    frames where only speakers outside the window talk; their average covariance,
    times INTERFERER_WEIGHT, is added to the noise covariance, so the MVDR spends
    its freedom on a null toward them.  Fewer than MIN_INTERFERER_FRAMES: no null.
    null_steer: (F, M) steering vectors of interferers with no frames of their own
    (they only ever talk over the target); each adds a rank-1 covariance of
    GEO_NULL_WEIGHT times the noise's mean eigenvalue, a geometric null on its
    direct path.

    Y : (M, F, T) complex.   mask : (F, T) speech mask.   steer : (F, M).
    Returns ``(rtf, psd_n)``: (F, M) normalised to the reference mic, and
    the (F, M, M) noise covariance it was whitened with.
    """
    m_s = mask if target_frames is None else mask * target_frames[None].to(mask.dtype)
    psd_s = _psd(Y, m_s)
    psd_n = _psd(Y, 1.0 - mask)
    if interferer_frames is not None and int(interferer_frames.sum()) >= MIN_INTERFERER_FRAMES:
        w_i = interferer_frames[None].expand_as(mask).to(mask.dtype)
        psd_n = psd_n + INTERFERER_WEIGHT * _psd(Y, w_i)
    if len(null_steer):
        m = Y.shape[0]
        level = psd_n.diagonal(dim1=-2, dim2=-1).real.sum(-1) / m             # (F,) mean eigenvalue
        for s in null_steer:
            s = s / (s.abs().pow(2).sum(-1, keepdim=True).sqrt() + EPS)       # unit norm per bin
            psd_n = psd_n + GEO_NULL_WEIGHT * level[:, None, None] * (s[:, :, None] @ s[:, None, :].conj())
    rtf = F.rtf_power(psd_s, psd_n, ref, n_iter=RTF_ITERATIONS,
                      diagonal_loading=True, diag_eps=_loading(Y))
    rtf = rtf / (rtf[:, ref:ref + 1] + EPS)
    weak = (m_s.sum(1) < MIN_TARGET_FRAMES) | ~torch.isfinite(rtf.abs().sum(-1))
    return torch.where(weak[:, None], steer, rtf), psd_n


def rtf_mvdr(Y: torch.Tensor, mask: torch.Tensor, steer: torch.Tensor, ref: int,
             target_frames=None, interferer_frames=None, null_steer=()) -> torch.Tensor:
    """RTF-MVDR built from a speech mask (and, given, the interferers' frames and
    directions to null: see target_rtf).  Returns the (F, T) beamformed STFT."""
    rtf, psd_n = target_rtf(Y, mask, steer, ref, target_frames, interferer_frames, null_steer)
    return _rtf_mvdr(Y, rtf, psd_n, ref, diagonal_loading=True,
                     diag_eps=_loading(Y), eps=EPS)


def _loading(Y: torch.Tensor) -> float:
    # torchaudio loads with diag_eps * trace; DELTA is relative to trace / M.
    return DELTA / Y.shape[0]
