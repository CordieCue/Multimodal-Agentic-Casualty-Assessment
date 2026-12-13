"""Direction of arrival (DOA) of each diarized speaker, from the dereverberated mics.

SRP-PHAT: over a speaker's frames, every mic pair's cross-spectrum is averaged,
each cell weighted by its speech-to-noise ratio (the speech-free frames set the
noise floor per bin), the average of the speech-free frames is subtracted
(removes a steady noise source), and the result is whitened (phase only); each
candidate direction shifts the pairs by the delays it implies and adds them up,
every bin voting with the speech it carried, and the best-aligned direction wins.
Plane waves, the whole sphere.  The ring's mics sit alternately 2 cm forward and
back, and that stagger is what tells front from back: a talker behind the array
comes out behind (|azimuth| > 90), not folded onto a front direction (checked on
rover1 takes on 2026-10-22: a talker behind-left peaked at +130 deg with 0.48
against 0.26 for the best front direction, a front talker 0.76 against 0.34).

Directions use mic_array.py's frame (x right, y up, z forward):
    azimuth    degrees right of straight ahead (negative = left; beyond +-90 = behind)
    elevation  degrees above straight ahead (negative = below)
"""

import math

import torch

from config import DEVICE, HOP, N_FFT, SR
from mic_array import C_SOUND, MICS

BAND = (300.0, 4000.0)      # Hz used for the search
GRID_DEG = 2.0              # coarse search grid (azimuth -180..180, elevation -90..90)
FINE_DEG, FINE_SPAN = 0.25, 3.0     # refinement grid around the coarse peak
LOUD_FRAC = 0.5             # loudest share of a speaker's frames used (drops pauses inside segments)
MIN_FRAMES = 20             # frames (8 ms) a speaker needs on their own; fewer -> overlapped frames too
LOOK_AZ, LOOK_EL = 0.0, 0.0 # degrees, where the beamformers are steered (mic_array.py: straight ahead)
FRONT_DEG = 12.0            # a speaker this close to the look azimuth is the main talker; elevation is not tested
                            # (a casualty lying below the array or standing over it is still in front)
EDGE_DEG = 3.0              # a speaker within this of the FRONT_DEG edge is "uncertain", not a clear yes/no
MIN_CONFIDENCE = 0.3        # SRP-PHAT peak below this and within 2 x EDGE_DEG of the edge -> uncertain
SNR_WEIGHT = True           # weight every cell by its speech-to-noise ratio (speech_weights); False = plain PHAT
DISPUTE_DEG = 10.0          # weighted and plain estimates further apart than this in azimuth: the direction is disputed
NOISE_QUANTILE = 0.1        # with no speech-free frame in the take, this quantile of a bin's power is its floor

_grid = {}


def _unit(az, el):
    a, e = torch.deg2rad(az), torch.deg2rad(el)
    return torch.stack([torch.cos(e) * torch.sin(a), torch.sin(e), torch.cos(e) * torch.cos(a)], -1)


def _phases(channels, U, freqs):
    """exp(j w (tau_i - tau_j)) per direction, (D, P * F) complex64, for pairs i < j."""
    mics = torch.tensor([MICS[c] for c in channels], dtype=torch.float64, device=DEVICE)
    tau = -(U @ mics.T) / C_SOUND                                       # (D, M)
    i, j = torch.triu_indices(len(channels), len(channels), 1, device=DEVICE)
    dt = tau[:, i] - tau[:, j]                                          # (D, P)
    return torch.exp(2j * math.pi * dt[:, :, None] * freqs).reshape(len(U), -1).to(torch.complex64)


def wrap(deg):
    """An angle difference or azimuth into (-180, 180]."""
    return -((180.0 - deg) % 360.0) + 180.0


def _coarse(channels, freqs):
    key = (tuple(channels), len(freqs), float(freqs[0]))       # the band matters too (doa_tracks uses another)
    if key not in _grid:
        g_az = torch.arange(-180.0, 180.0, GRID_DEG, dtype=torch.float64, device=DEVICE)
        g_el = torch.arange(-90.0, 90.0 + 1e-9, GRID_DEG, dtype=torch.float64, device=DEVICE)
        az, el = torch.meshgrid(g_az, g_el, indexing="xy")
        az, el = az.reshape(-1), el.reshape(-1)
        _grid[key] = (az, el, _phases(channels, _unit(az, el), freqs))
    return _grid[key]


def speech_weights(Y, noise_frames=None):
    """How much speech each cell of the (M, F, T) STFT carries: (F, T) in [0, 1].

    A Wiener gain, 1 - noise floor / power, with the power averaged over the mics
    and the floor per bin the average power of ``noise_frames`` (frames with no
    speaker), or the NOISE_QUANTILE of the bin over all frames when the take has
    no such frame.  Cells that noise or reverberation dominate come out near 0.
    """
    power = Y.abs().pow(2).mean(0)                                      # (F, T)
    if noise_frames is not None and len(noise_frames):
        floor = power[:, noise_frames].mean(1, keepdim=True)
    else:
        floor = power.quantile(NOISE_QUANTILE, dim=1, keepdim=True)
    return (1.0 - floor / (power + 1e-20)).clamp(0.0, 1.0)


def direction(Y, channels, frames, noise_frames=None, weights=None):
    """DOA of whatever dominates ``frames`` of the (M, F, T) STFT ``Y``.

    The pair cross-spectra are averaged over the frames first and whitened
    (PHAT) once afterwards, so loud speech frames outweigh quiet ones; whitening
    per frame would give a steady noise source one vote per bin per frame and let
    it outvote a quiet talker.  When ``noise_frames`` are given (frames with no
    speech), their average cross-spectrum is subtracted before whitening, which
    removes a steady source's signature.  ``weights`` (F, T) in [0, 1], e.g.
    speech_weights(), weight each cell in that average and give each bin a vote
    proportional to the speech it carried over the frames; without them every
    cell and bin counts the same.

    Returns (azimuth, elevation, peak): degrees, and peak in 0..1 (1 = one clean
    plane wave over all pairs and bins).
    """
    freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR, dtype=torch.float64).to(DEVICE)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    X = Y[:, band]                                                      # (M, Fb, T)
    i, j = torch.triu_indices(len(channels), len(channels), 1, device=DEVICE)
    Xi, Xj = X[i][:, :, frames], X[j][:, :, frames].conj()              # (P, Fb, Tf)
    if weights is None:
        G = (Xi * Xj).mean(-1)                                          # (P, Fb)
        vote = torch.ones(X.shape[1], dtype=torch.float64, device=DEVICE)
    else:
        W = weights[band][:, frames].to(torch.float64)                  # (Fb, Tf)
        G = (W * Xi * Xj).sum(-1) / (W.sum(-1) + 1e-12)
        vote = W.mean(-1)                                               # (Fb,)
    if noise_frames is not None and len(noise_frames):
        G = G - (X[i][:, :, noise_frames] * X[j][:, :, noise_frames].conj()).mean(-1)
    G = (G / (G.abs() + 1e-12)) * vote[None, :]                         # whitened, then the bin's vote
    G = G.reshape(-1).to(torch.complex64)                               # (P * Fb,)
    norm = float(vote.sum()) * len(i) + 1e-12
    az, el, E = _coarse(channels, freqs[band])
    srp = (E @ G).real / norm
    k = int(srp.argmax())
    off = torch.arange(-FINE_SPAN, FINE_SPAN + 1e-9, FINE_DEG, dtype=torch.float64, device=DEVICE)
    faz, fel = torch.meshgrid(az[k] + off, (el[k] + off).clamp(-90.0, 90.0), indexing="xy")
    faz, fel = faz.reshape(-1), fel.reshape(-1)
    fine = (_phases(channels, _unit(faz, fel), freqs[band]) @ G).real / norm
    m = int(fine.argmax())
    return wrap(float(faz[m])), float(fel[m]), float(fine[m])


def speaker_frames(diarization, T):
    """Each speaker's activity on the STFT grid: (S, T) bool from the diarization's segments."""
    active = torch.zeros(diarization["num_speakers"], T, dtype=torch.bool, device=DEVICE)
    for s in diarization["segments"]:
        a, b = round(s["start"] * SR / HOP), round(s["end"] * SR / HOP)
        active[s["speaker"], a:min(b, T)] = True
    return active


def speaker_directions(Y, channels, diarization, weights=None, power=None):
    """Each diarized speaker's direction, from the frames only they are active in.

    Y : (M, F, T) complex STFT on the pipeline grid.   diarization : Diarizer output.
    weights : (F, T) cell weights for direction(); None makes them from the
    speech-free frames (speech_weights) when SNR_WEIGHT is set.  power : (T,)
    what "loud" means when picking a speaker's loudest frames; None = the mics'
    own power (see beam_directions for the other choice).
    Returns one {"speaker", "azimuth", "elevation", "confidence", "frames",
    "overlapped"} per speaker; overlapped means too few solo frames, so frames
    shared with other speakers were used as well.
    """
    active = speaker_frames(diarization, Y.shape[-1])
    if power is None:
        power = Y.abs().pow(2).sum((0, 1))                              # (T,)
    silence = (~active.any(0)).nonzero().squeeze(1)                     # no speaker at all
    if weights is None and SNR_WEIGHT:
        weights = speech_weights(Y, silence)
    out = []
    for k in range(diarization["num_speakers"]):
        solo = active[k] & (active.sum(0) == 1)
        overlapped = int(solo.sum()) < MIN_FRAMES
        frames = active[k] if overlapped else solo
        idx = frames.nonzero().squeeze(1)
        if len(idx) == 0:
            continue
        loud = idx[power[idx] >= power[idx].quantile(1.0 - LOUD_FRAC)]
        az, el, peak = direction(Y, channels, loud, silence, weights)
        d = {"speaker": k, "azimuth": round(az, 1), "elevation": round(el, 1),
             "confidence": round(peak, 2), "frames": len(loud), "overlapped": overlapped}
        if weights is not None:                 # the plain estimate too: when the two disagree, say so
            paz, pel, ppeak = direction(Y, channels, loud, silence)
            d.update(azimuth_plain=round(paz, 1), elevation_plain=round(pel, 1), confidence_plain=round(ppeak, 2),
                     disputed=abs(wrap(paz - az)) > DISPUTE_DEG)
        out.append(d)
    return out


def beam_directions(Y, channels, diarization, beam):
    """Directions of the speakers diarized on a beamformed signal.

    Y : (M, F, T) the mics' STFT (the delays come from here).  beam : (F, T) the
    beamformed signal's STFT.  The beam's power picks each speaker's loud frames
    and its speech-to-noise ratio weights the cells, so a talker the beam has
    suppressed (loud on the mics, quiet on the beam) does not set the direction
    of a speaker the beam hears.
    """
    active = speaker_frames(diarization, Y.shape[-1])
    silence = (~active.any(0)).nonzero().squeeze(1)
    B = beam[None]                                                      # (1, F, T)
    return speaker_directions(Y, channels, diarization,
                              weights=speech_weights(B, silence) if SNR_WEIGHT else None,
                              power=B.abs().pow(2).sum((0, 1)))


def in_window(d, look_az=LOOK_AZ, edge=True):
    """Is this speaker's direction within FRONT_DEG (plus EDGE_DEG with edge) of the look azimuth?
    A disputed direction counts when either of its two estimates is."""
    lim = FRONT_DEG + (EDGE_DEG if edge else 0.0)
    if abs(wrap(d["azimuth"] - look_az)) <= lim:
        return True
    return bool(d.get("disputed")) and abs(wrap(d["azimuth_plain"] - look_az)) <= lim


def main_speaker(diarization, look_az=LOOK_AZ, look_el=LOOK_EL):
    """Who, if anyone, speaks from the look direction.

    Returns (speaker, verdict): the speaker within FRONT_DEG of the look
    azimuth with the most speech (elevation is ignored: people over or below
    the array are still in front of it), and
      "main"       a speaker is clearly inside the window
      "none"       nobody is anywhere near it (speaker is None)
      "uncertain"  the best candidate sits within EDGE_DEG of the window's
                   edge, or its direction estimate is weak (confidence below
                   MIN_CONFIDENCE), or only a disputed direction's plain
                   estimate lies in the window; speaker is the candidate, or None
    """
    def off(d):
        return abs(wrap(d["azimuth"] - look_az))

    near = [d for d in diarization["directions"] if off(d) <= FRONT_DEG + EDGE_DEG]
    if not near:
        # A disputed direction whose plain estimate lies in the window: do not close
        # the gate on the weighted one alone -- transcribe, flagged.
        if any(in_window(d, look_az) for d in diarization["directions"]):
            return None, "uncertain"
        return None, "none"
    best = max(near, key=lambda d: diarization["speech_s"][d["speaker"]])
    margin = abs(off(best) - FRONT_DEG)
    if margin <= EDGE_DEG or (margin <= 2 * EDGE_DEG and best["confidence"] < MIN_CONFIDENCE):
        return (best["speaker"] if off(best) <= FRONT_DEG else None), "uncertain"
    return best["speaker"], "main"
