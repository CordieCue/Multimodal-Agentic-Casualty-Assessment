#!/usr/bin/env python3
"""Every talker and their direction, from the mics alone: no diarizer, no model, no
speaker count.

    SRP-PHAT map over the whole sphere, block by block (BLOCK_S of frames)
      -> every local peak of each block that rises above the block's floor
      -> peaks tracked across blocks into sources (a peak joins the nearest track
         within TRACK_DEG, else starts one)
      -> sources: direction (strength-weighted mean), when they were active, how strong

The noise floor comes from the quietest blocks of the take (speech-free by energy),
and their cross-spectrum is subtracted before whitening as in doa.direction(), so a
steady noise source does not become a track.  Cells are weighted by speech-to-noise
ratio (doa.speech_weights).

    .venv/bin/python doa_tracks.py recording.wav [--ignore IDX] [--flip | --mirror]

Prints the tracks and, for comparison, what the diarizer + per-speaker SRP-PHAT of
the pipeline give on the same take.
"""

import argparse
import math

import numpy as np
import torch

import audio_io
import doa
import mic_array
from config import DEVICE, HOP, N_FFT, SR, stft
from wpe import dereverb

BLOCK_S = 0.16          # s per SRP map (20 frames); shorter = finer timing, noisier peaks
BAND = (300.0, 4000.0)  # Hz, as doa.BAND; 800-4000 gave the same tracks with slightly weaker peaks
GHOST_DEG = 20.0        # a weaker peak this close to a stronger peak's mirror image is its ghost
NOISE_FRAC = 0.2        # quietest share of blocks taken as the noise floor
SPEECH_W = 0.25         # a block is searched when this share of its cells rise above the noise floor
PEAK_REL = 0.5          # a peak must reach this share of its block's strongest peak
PEAK_ABS = 0.12         # and this absolute SRP value (1 = one clean plane wave)
MAX_PEAKS = 4           # per block
TRACK_DEG = 15.0        # a peak joins a track within this angle of it
MIN_TRACK_S = 0.4       # tracks active for less than this are dropped
MIN_DOMINANT_S = 0.3    # ... or that were never the strongest peak of a block for at least this long (ghosts, reflections)
MERGE_DEG = 12.0        # tracks closer than this in the end are merged


def _unit_np(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])


def _angle(u, v):
    return math.degrees(math.acos(float(np.clip(np.dot(u, v), -1.0, 1.0))))


def _to_angles(u):
    u = u / (np.linalg.norm(u) + 1e-12)
    return math.degrees(math.atan2(u[0], u[2])), math.degrees(math.asin(float(np.clip(u[1], -1, 1))))


def block_maps(Y, channels, band_hz=None, block_s=None):
    """SRP-PHAT map of every block: (B, n_el, n_az) numpy, plus which blocks hold speech."""
    lo, hi = band_hz or BAND
    block_s = block_s or BLOCK_S
    freqs = torch.fft.rfftfreq(N_FFT, 1.0 / SR, dtype=torch.float64).to(DEVICE)
    band = (freqs >= lo) & (freqs <= hi)
    X = Y[:, band]                                                      # (M, Fb, T)
    i, j = torch.triu_indices(len(channels), len(channels), 1, device=DEVICE)
    T = X.shape[-1]
    nb = max(1, round(block_s * SR / HOP))
    edges = list(range(0, T - nb + 1, nb))
    energy = torch.tensor([float(X[:, :, a:a + nb].abs().pow(2).mean()) for a in edges], device=DEVICE)
    quiet = energy <= energy.quantile(NOISE_FRAC)
    noise_frames = torch.cat([torch.arange(a, a + nb, device=DEVICE) for a, q in zip(edges, quiet) if q])
    floor = float(energy[quiet].mean())
    W = doa.speech_weights(Y, noise_frames)[band]                       # (Fb, T)
    speech = torch.tensor([float(W[:, a:a + nb].mean()) > SPEECH_W for a in edges], device=DEVICE)
    Gn = (X[i][:, :, noise_frames] * X[j][:, :, noise_frames].conj()).mean(-1)
    az, el, E = doa._coarse(channels, freqs[band])
    n_az, n_el = int(round(360 / doa.GRID_DEG)), int(round(180 / doa.GRID_DEG)) + 1
    maps = np.zeros((len(edges), n_el, n_az), np.float32)
    print(f"  [{len(edges)} blocks of {nb * HOP / SR:.2f} s, {int(speech.sum())} with speech, floor {10 * math.log10(floor + 1e-20):.1f} dB]")
    for b, a in enumerate(edges):
        if not speech[b]:
            continue
        Wb = W[:, a:a + nb]
        G = (Wb * X[i][:, :, a:a + nb] * X[j][:, :, a:a + nb].conj()).sum(-1) / (Wb.sum(-1) + 1e-12) - Gn
        vote = Wb.mean(-1)
        G = ((G / (G.abs() + 1e-12)) * vote[None]).reshape(-1).to(torch.complex64)
        maps[b] = ((E @ G).real / (float(vote.sum()) * len(i) + 1e-12)).reshape(n_el, n_az).cpu().numpy()
    return maps, speech.cpu().numpy(), edges, nb


def _ghosts(u):
    """Where a stronger source's weaker images fall on this ring: mirrored through the ring's plane
    (x, y, -z) and turned about its left-right axis (x, -y, -z)."""
    return [np.array([u[0], u[1], -u[2]]), np.array([u[0], -u[1], -u[2]])]


def block_peaks(m):
    """Local maxima of one (n_el, n_az) map, azimuth wrapping, the ghosts of stronger peaks dropped:
    [(strength, az, el), ...], strongest first.  (2026-10-31: the candidate scan is one numpy pass over the grid
    instead of a Python loop per cell - the same candidates, 3 s -> ms per take.)"""
    if m.max() <= 0:
        return []
    pad = np.concatenate([m[:, -1:], m, m[:, :1]], axis=1)              # wrap azimuth
    n_el, n_az = m.shape
    around = np.max([pad[1 + de:n_el - 1 + de, da:da + n_az] for de in (-1, 0, 1) for da in (0, 1, 2)], axis=0)
    core = m[1:-1]
    hit = (core >= PEAK_ABS) & (core >= PEAK_REL * m.max()) & (core >= around)
    cand = [(float(core[e, a]), -180.0 + doa.GRID_DEG * int(a), -90.0 + doa.GRID_DEG * int(e + 1))
            for e, a in zip(*np.nonzero(hit))]
    out = []
    for v, az, el in sorted(cand, reverse=True):
        u = _unit_np(az, el)
        if any(_angle(u, g) < GHOST_DEG for _, paz, pel in out for g in _ghosts(_unit_np(paz, pel))):
            continue
        out.append((v, az, el))
        if len(out) == MAX_PEAKS:
            break
    return out


def track(maps, speech, edges, nb):
    """Peaks of every speech block -> tracks: [{azimuth, elevation, strength, active_s, blocks, segments}]."""
    tracks = []                                                         # each: unit vectors, strengths, blocks
    for b in range(len(edges)):
        if not speech[b]:
            continue
        for v, az, el in block_peaks(maps[b]):
            u = _unit_np(az, el)
            best, best_d = None, TRACK_DEG
            for t in tracks:
                d = _angle(u, t["u"])
                if d < best_d:
                    best, best_d = t, d
            top = v >= maps[b].max() - 1e-6                             # the strongest peak of its block
            if best is None:
                tracks.append({"u": u, "sum": u * v, "w": v, "blocks": {b: v}, "top": {b} if top else set()})
            else:
                if b not in best["blocks"] or v > best["blocks"][b]:
                    best["blocks"][b] = v
                if top:
                    best["top"].add(b)
                best["sum"] = best["sum"] + u * v
                best["w"] += v
                best["u"] = best["sum"] / (np.linalg.norm(best["sum"]) + 1e-12)
    # merge tracks that ended up close, then drop the short ones
    merged = []
    for t in sorted(tracks, key=lambda t: -t["w"]):
        for m in merged:
            (ta, te), (ma, me) = _to_angles(t["u"]), _to_angles(m["u"])
            if _angle(t["u"], m["u"]) < MERGE_DEG or (abs(doa.wrap(ta - ma)) < MERGE_DEG and abs(te - me) < 2 * MERGE_DEG):
                for b, v in t["blocks"].items():            # same azimuth, elevation within reason: one talker
                    m["blocks"][b] = max(v, m["blocks"].get(b, 0.0))
                m["top"] |= t["top"]
                m["sum"] = m["sum"] + t["sum"]
                m["w"] += t["w"]
                m["u"] = m["sum"] / (np.linalg.norm(m["sum"]) + 1e-12)
                break
        else:
            merged.append(t)
    out = []
    block_s = nb * HOP / SR
    for t in merged:
        blocks = sorted(t["blocks"])
        if len(blocks) * block_s < MIN_TRACK_S or len(t["top"]) * block_s < MIN_DOMINANT_S:
            continue
        segs, start, prev = [], blocks[0], blocks[0]
        for b in blocks[1:]:
            if b != prev + 1:
                segs.append((edges[start] * HOP / SR, (edges[prev] + nb) * HOP / SR))
                start = b
            prev = b
        segs.append((edges[start] * HOP / SR, (edges[prev] + nb) * HOP / SR))
        az, el = _to_angles(t["u"])
        out.append({"azimuth": round(az, 1), "elevation": round(el, 1),
                    "strength": round(float(np.mean(list(t["blocks"].values()))), 2),
                    "active_s": round(len(blocks) * block_s, 2), "segments": segs,
                    "dominant_s": round(len(t["top"]) * block_s, 2)})
    return sorted(out, key=lambda t: -t["active_s"])


def track_frames(tracks, T):
    """(T,) bool on the STFT grid: where any of ``tracks`` is active (their segments, s)."""
    on = torch.zeros(T, dtype=torch.bool, device=DEVICE)
    for t in tracks:
        for a, b in t["segments"]:
            on[round(a * SR / HOP):min(round(b * SR / HOP), T)] = True
    return on


def point(az, el, dist=2.0):
    """A target point dist m away in direction (az, el) deg, in the array's frame."""
    u = _unit_np(az, el)
    return (float(u[0] * dist), float(u[1] * dist), float(u[2] * dist))


def talkers(x, ignore=(), flip=False, mirror=False, band_hz=None, block_s=None, array=None):
    """An (8, N) take -> the tracks (see track()) on the dereverberated mics.  array: the mic array's
    geometry (mic_array.ARRAYS; None = mic_array.ARRAY)."""
    mic_array.use_array(array or mic_array.ARRAY)
    mic_array.flip_array(flip)
    mic_array.mirror_array(mirror)
    ignore = set(ignore) | {i for i in range(x.shape[0]) if x[i].abs().max() < 1e-6}
    channels = mic_array.active_channels(ignore)
    Y = dereverb(stft(x[channels]))
    return track(*block_maps(Y, channels, band_hz, block_s)), Y, channels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--ignore", type=int, nargs="*", default=[], help="0-based channels to drop; stuck-at-0 mics are dropped anyway")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--array", default=mic_array.ARRAY, choices=sorted(mic_array.ARRAYS),
                    help="the mic array (ring18 for takes made with the first array, up to 2026-10-23)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--no-diarizer", action="store_true", help="skip the comparison with the pipeline's diarizer")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"), help=f"Hz, default {BAND}")
    ap.add_argument("--block", type=float, default=None, help=f"s per SRP map, default {BLOCK_S}")
    a = ap.parse_args()
    x, sr = audio_io.load(a.wav)
    with torch.no_grad():
        tracks, Y, channels = talkers(x, a.ignore, a.flip, a.mirror, a.band, a.block, a.array)
    print(f"tracks ({len(tracks)} talkers by direction):")
    for k, t in enumerate(tracks):
        segs = " ".join(f"{s:.1f}-{e:.1f}" for s, e in t["segments"][:8]) + (" ..." if len(t["segments"]) > 8 else "")
        where = "behind" if abs(t["azimuth"]) > 90 else "front"
        print(f"  {k}: az {t['azimuth']:+7.1f}  el {t['elevation']:+6.1f}  ({where})  strength {t['strength']:.2f}  "
              f"active {t['active_s']:.1f} s, strongest in {t['dominant_s']:.1f} s   {segs}")
    if a.no_diarizer:
        return
    from diarize import Diarizer
    ref = mic_array.reference_index(channels)
    n = x.shape[1]
    from config import istft
    d = Diarizer()(istft(Y[ref], n))
    with torch.no_grad():
        d["directions"] = doa.speaker_directions(Y, channels, d)
    print(f"diarizer + per-speaker SRP-PHAT ({d['num_speakers']} speakers):")
    for s in d["directions"]:
        print(f"  {s['speaker']}: az {s['azimuth']:+7.1f}  el {s['elevation']:+6.1f}  conf {s['confidence']:.2f}  "
              f"speech {d['speech_s'][s['speaker']]:.1f} s")


if __name__ == "__main__":
    main()
