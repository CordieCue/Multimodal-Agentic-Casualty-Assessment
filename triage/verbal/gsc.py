"""Generalised sidelobe canceller: a null on the target, and the masks it gives."""

import torch
import torch.nn.functional as nnf
import torchaudio.functional as F
import torchaudio.transforms as T

from config import EPS

# Tuned against a ground-truth simulation of this array (speech and fan
# interferers, diffuse noise, reflections, mic position/gain errors).
QUANTILE = 0.3          # per-bin quantile of beam/null power taken as "noise only"
OVERSUB = 1.5           # over-subtraction of the calibrated null-beam noise
SMOOTH_T = 5            # frames of time smoothing on the powers (40 ms)
SMOOTH_F = 5            # bins of median smoothing on the calibration curve
ANC_LOAD = 1e-2         # relative diagonal loading in the noise canceller

_weighted_sum = T.PSD(normalize=False)      # sum_t mask * y y^H


def _smooth_time(p: torch.Tensor, k: int) -> torch.Tensor:
    """Centred moving average along time, (F, T) -> (F, T)."""
    x = nnf.pad(p[:, None, :], (k // 2, k // 2), mode="replicate")
    return nnf.avg_pool1d(x, k, stride=1)[:, 0, :]


def _median_freq(g: torch.Tensor, k: int) -> torch.Tensor:
    """Running median along frequency, (F,) -> (F,)."""
    x = nnf.pad(g[None, None, :], (k // 2, k // 2), mode="replicate")
    return x.unfold(-1, k, 1).median(-1).values[0, 0]


def null_ratio_mask(p_sig: torch.Tensor, p_null: torch.Tensor) -> torch.Tensor:
    """Target-presence mask from a beam's power and the null beam's power.

    The null beam holds noise only, but not at the level the same noise has
    in the beam, and the gap depends on frequency.  It is calibrated per bin
    from the data: cells with no target sit at the low end of the beam/null
    ratio, so a low quantile of that ratio over time is the noise-only level
    ``g(f)``.  The mask is the Wiener gain for a beam whose noise power is
    ``g(f) * p_null``.

    Both inputs are (F, T) real powers.  Returns (F, T) in [0, 1].
    """
    ps = _smooth_time(p_sig, SMOOTH_T)
    pn = _smooth_time(p_null, SMOOTH_T)
    g = _median_freq(torch.quantile(ps / (pn + EPS), QUANTILE, dim=1), SMOOTH_F)
    return (1.0 - OVERSUB * g[:, None] * pn / (ps + EPS)).clamp(0.0, 1.0)


def gsc(Y: torch.Tensor, h: torch.Tensor, adapt: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """GSC steered by the target vector ``h``.

        fixed beam    b = w_q^H y           w_q = h / ||h||^2   (w_q^H h = 1)
        blocking      u = (I - h w_q^H) y   null at the target
        canceller     g = b - w_a^H u       w_a fitted on the noise-only cells

    ``u`` is what the array hears with the target nulled out, so comparing it
    with the upper branch gives the speech mask.  With ``adapt`` off the
    output is the fixed beam alone.

    Y : (M, F, T) complex.   h : (F, M) complex, a steering vector or an RTF.
    Returns ``(out, mask)``, both (F, T).
    """
    m = Y.shape[0]
    w_q = h / (h.abs().pow(2).sum(-1, keepdim=True) + EPS)
    beam = F.apply_beamforming(w_q, Y)                              # (F, T)
    null = Y - h.T[:, :, None] * beam                               # (M, F, T)
    p_null = null.abs().pow(2).sum(0) / (m - 1)
    mask = null_ratio_mask(beam.abs().pow(2), p_null)
    if not adapt:
        return beam, mask

    # Fit the canceller only on the cells the first mask calls noise, so what
    # little target leaks through the null is not cancelled along with it.
    noise = 1.0 - mask
    r_uu = _weighted_sum(null, noise)                               # (F, M, M)
    r_ub = torch.einsum("mft,ft->fm", null, noise * beam.conj())
    # u is rank-deficient by construction, so the loading is what makes this
    # solvable; it also bounds the canceller's norm.
    diag = r_uu.diagonal(dim1=-2, dim2=-1)
    diag += ANC_LOAD * diag.real.mean(-1, keepdim=True) + EPS
    w_a = torch.linalg.solve(r_uu, r_ub)                            # (F, M)
    out = beam - F.apply_beamforming(w_a, null)
    return out, null_ratio_mask(out.abs().pow(2), p_null)
