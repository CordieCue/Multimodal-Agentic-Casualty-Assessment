#!/usr/bin/env python3
"""The final pipeline behind a gate on audio from the target, fully standalone:

    WPE -> diarization -> who speaks from where -> main-speaker gate
        -> GSC -> MVDR -> SepFormer -> MVDR -> other speakers muted
        -> 100 Hz high-pass + de-esser -> Whisper -> LFM triage
                         `-> nobody speaks from the target's azimuth: the audio is
                             still saved, transcript "" and the triage of an empty response

Every module this imports lives in this same folder, and the neural models are
cached in pretrained_models/ next to it, so the folder runs on its own.

The target
----------
Every take is steered at a target: the casualty's face as a point (x, y, z) in
metres in the array's frame -- origin at the centre of the mic ring, x right, y up,
z forward (see mic_array.py).  It is not fixed: the person may be a little left or
right, above or below, and 2-2.5 m away or elsewhere, so it is given per take
(--target, or --locate, which finds the casualty's face with the camera; without
either, straight ahead at 2 m).  The
gate's azimuth window is centred on its azimuth (elevation is not tested), and
GSC and both MVDRs start from the steering vector toward it.

What every step is for
----------------------
WPE        take the late reverberation (echo) out of the eight mic signals.
Diarize    NVIDIA Nemotron 3 Diarization on the dereverberated reference mic
           (diarize.py): how many speakers there are and who speaks when.
Direction  each speaker's direction from the dereverberated mics over the
           frames only they speak in: SRP-PHAT over the whole sphere (the ring's
           front/back stagger tells a talker behind the array from one in front),
           with the speech-free frames' cross-spectrum subtracted first, so a
           steady noise source does not set it, and every bin weighted by its
           speech-to-noise ratio, so the bins that noise and reverberation
           dominate do not vote (doa.py).
Gate       the main speaker is the diarized speaker within +-12 deg of the
           target's azimuth (any elevation: a casualty lying below the array
           or standing over it is still in front) with the most speech.
           Nobody there: stop here, no verbal response.  A speaker on the
           window's edge, or weakly located: "uncertain", transcribed but
           flagged in the triage.
GSC        place a null on the talker.  What the array then hears with the
           talker removed is a clean-ish noise reference, and comparing that
           with the normal beam gives a speech mask.
MVDR       beamform the mics.  The GSC's null branch supplies the noise, so the
           beam is steered away from where the noise is.  The frames where only
           speakers outside the window talk give the interferers' covariance,
           added to the noise, so the beam puts a null on them (mvdr.py); the
           target's statistics come from the in-window speakers' frames only.
SepFormer  a neural enhancer that cleans up the MVDR output and, by looking at
           what it kept, gives a better speech mask.  Runs as a TensorRT engine
           (engines.py, built by convert_torch2trt.py) where one exists, else
           in PyTorch (sepformer.py).
MVDR       beamform one last time with that better mask, the interferers'
           null still in place -- this is the output.
Diarize 2  Nemotron again, on that beamformed audio, where the casualty is
           dominant and the interferers are down.  Its speakers get directions
           too; one located in the window reopens a closed gate as "uncertain",
           so a quiet casualty the first pass missed is not lost.
Mute       the stretches where only speakers located outside the window talk,
           by either pass, are silenced (20 ms fades), except where the second
           pass hears an in-window speaker; so Whisper hears the main speaker
           alone.  --keep-other-speakers leaves them in.
High-pass  remove rumble below 100 Hz.
De-esser   tame hard 's' sounds.
Whisper    transcribe the finished audio (transcript.txt), as TensorRT engines
           (engines.py) where they exist, else in PyTorch (transcribe.py);
           primed with the casualty question.  --whisper NAME picks the
           checkpoint (default small.en-lora-v12, the small.en LoRA fine-tune;
           base.en is the stock model, base.en-lora-v9ep7_merged the older fine-tune).
LFM        triage the transcript (triage.json).

    .venv/bin/python audioPipe.py --audio <take>/recording.wav --ignore 2 --target 0.3 0.1 2.2
    .venv/bin/python audioPipe.py --audio <take>/recording.wav --ignore 2      # no target: straight ahead, 2 m
    .venv/bin/python audioPipe.py --audio <take>/recording.wav --ignore 2 --whisper base.en      # stock Whisper instead of the fine-tune

(the face 0.3 m right, 0.1 m up and 2.2 m ahead; without --target the pipeline
looks straight ahead at DEFAULT_TARGET.)  Without --audio, it records a fresh
take from the 8-mic Pico array first:

    .venv/bin/python audioPipe.py --sec 20 --ignore 2 --target 0.3 0.1 2.2

--locate finds the target itself, right before the take: YOLO11m-pose on a frame from
the FCB camera, the person nearest the frame's centre, their face pixel, and a ray
through the camera's intrinsics (the lens sits at the array's centre, so no range is
needed: the target is 2 m along the ray; face_target.py).  The run saves the frame it
used as frame.jpg and the same frame with the face, box and pose marked as face.jpg;
with no person or camera it says why and falls back to --target, else straight ahead:

    .venv/bin/python audioPipe.py --locate --sec 10 --ignore 2              # the camera
    .venv/bin/python audioPipe.py --locate frame.jpg --audio x.wav --ignore 2   # an upright frame

The rover's array as wired since 2026-10-23 has its left and right swapped against
mic_array.MICS: the camera and the mics put every casualty on opposite sides at the same
elevation (camera / mics azimuth -9.7 / +9.2, +4.7 / -4.2, ...; mirrored they agree within
2 deg), so a casualty 10 deg off the centre fell outside the camera-steered window.  That
day's takes need --mirror.  On 2026-10-24 the user wired the new 20.8 cm array to match the
table, so the mirror is OFF by default (MIRROR).
--mirror says the mic array is mounted left-right mirrored (its x negated; found on
the rover on 2026-10-22 after the array had been handled: azimuths had the right
sign and elevations the wrong one under --flip).  --flip says it is mounted upside
down (turned 180 deg about its forward axis).  Without it the array's left/right and top/bottom are the camera's mirror
image: a casualty the camera saw at -12.8 deg came out at +13.2 deg from the mics and
fell outside the window (2026-10-22).  With it the mics' x and y are negated
(mic_array.flip_array), so directions and steering are in the camera's frame:

    .venv/bin/python audioPipe.py --flip --sec 10 --ignore 2

Every run prints the speakers it found as a table (number, speech time, azimuth,
elevation, confidence, and the role: main speaker, in the window, interferer nulled
or not, outside the window) and saves it as speakers.txt.

From other code, run_pipeline() takes the same options and returns the triage dict:

    from audioPipe import run_pipeline
    triage = run_pipeline(audio="<take>/recording.wav", ignore=[2], target=(0.3, 0.1, 2.2))

Writes into --out (default: a fresh runs/<timestamp>/ folder below this file,
so every run is kept):
    recording.wav       the raw 8-channel take (only when recorded here)
    1_wpe.wav           reference mic after dereverberation
    gate.json           the speakers (speech time, who speaks when, direction), the
                        target, its direction and where it came from, the main
                        speaker, the verdict (main / none / uncertain), the
                        interferers nulled, the second pass on the beamformed
                        audio ("beam": its speakers, directions, main speaker),
                        whether it rescued the gate, and the seconds muted
    speakers.txt        the speaker table the run printed
    frame.jpg           (--locate) the camera frame the target came from, upright, unmarked
    face.jpg            (--locate) the same frame with every person's box and pose, the chosen
                        casualty in green and the face pixel marked
    face.json           (--locate) the face search: pixel, person, keypoints, direction, or the reason
    2_gsc.wav           GSC output (the null is placed)
    3_mvdr.wav          MVDR on the GSC null branch
    4_sepformer.wav     SepFormer's output
    5_mvdr_final.wav    last MVDR, before muting and polishing
    output.wav          the finished audio: other speakers muted, 100 Hz high-pass
                        + de-esser
    transcript.txt      what Whisper heard in output.wav; "" when the gate was closed
    triage.json         LFM's triage of the transcript; ABSENT/NOT TESTABLE with a
                        reason when the gate was closed
Every wav is written whether or not the gate opened; the gate only decides
whether output.wav is transcribed.

Every stage is peak-normalised to 0.9 on the way out; --gain adds extra level
on top of that for output.wav.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as nnf
import torchaudio.transforms as T

import audio_io
import postprocess
from config import HOP, SR, istft, stft
from diarize import Diarizer
import doa_tracks
import face_target
from doa import (EDGE_DEG, FRONT_DEG, MIN_CONFIDENCE, beam_directions, in_window, main_speaker,
                 speaker_directions, speaker_frames, wrap)
from gsc import gsc
from mic_array import (ARRAY, ARRAYS, active_channels, check_target, direction, flip_array, mirror_array,
                       reference_index, steering_vector, use_array, yflip_array)
from mvdr import MIN_INTERFERER_FRAMES, rtf_mvdr
from lfm_infer import ABSENT, NOT_ASSESSED, QUESTION, Triage
from sepformer import speech_mask

# SepFormer and Whisper run as the TensorRT engines in pretrained_models/trt/
# (engines.py; built on the machine that runs them by convert_torch2trt.py).
# Where TensorRT or the engines are missing (this dev machine), the PyTorch
# originals in sepformer.py and transcribe.py take over with the same interface;
# PIPELINE_NO_TRT=1 in the environment forces them, for an A/B comparison.
try:
    if os.environ.get("PIPELINE_NO_TRT"):
        raise ImportError("PIPELINE_NO_TRT is set")
    import engines
    if not engines.SEPFORMER_ENGINE.exists():
        raise ImportError(f"no engines in {engines.ENGINE_DIR}")
    from engines import WHISPER, Sepformer, Whisper
    BACKEND = "tensorrt (engines.py)"
except ImportError as _e:
    from sepformer import Sepformer
    from transcribe import WHISPER, Whisper
    BACKEND = f"pytorch (TensorRT unavailable: {_e})"
from wpe import dereverb

HERE = Path(__file__).resolve().parent

DEAD_PEAK = 1e-6            # a mic that never moves is unplugged
PEAK = 0.9                  # level the de-esser's dBFS thresholds assume
SAVE_PEAK = 0.9             # every saved stage is peak-normalised to this
MUTE_FADE_S = 0.02          # s of ramp at each edge of a muted stretch
DEFAULT_TARGET = (0.0, 0.0, 2.0)    # m, where the pipeline looks without --target: straight ahead
TRACK_MIN_DEG = 30.0        # a tracked source closer than this to the look direction is left alone: at that
                            # angle it is the casualty's own reflection more often than a talker, and a null
                            # there fights the look-direction constraint
MAX_GEO_NULLS = 0           # geometric nulls on tracked sources with no frames of their own (0 = none: on the
                            # recorded takes they landed on reflections and burnt the beam's freedom)
RESCUE_CONFIDENCE = 0.4     # a closed gate reopens only on a beam-pass speaker located at least this confidently
MIRROR = False              # the array's left and right swapped against mic_array.MICS: only on 2026-10-23 (that
                            # day's rewire; --mirror for its takes). Since 2026-10-24 the wiring matches the table
TRACK_CONFIRM_DEG = 0.0     # OFF (2026-10-23: on the 55 labelled takes, at 20 deg, it changed 17 takes' muting, helped
                            # none and cut the casualty's words on 2: 185714 WER 0 -> 0.30, 200239 0 -> 0.05; on rover
                            # take 023319 it muted the -62 deg talker's 1.6 s). 20.0 turns it on: a tracked source this
                            # close to a diarized off-window speaker is that speaker: where it
                            # is heard and nothing in the window is tracked, the stretch is muted even if a
                            # diarized in-window segment blankets it (the diarizer gives one long segment
                            # across both voices).  0 disables: tracks then never mute


def activity(diarization, speakers, n, device):
    """(N,) bool: where any of ``speakers`` talks, on the diarization's timeline of n samples."""
    on = torch.zeros(n, dtype=torch.bool, device=device)
    for s in diarization["segments"]:
        if s["speaker"] in speakers:
            on[int(s["start"] * SR):min(int(s["end"] * SR), n)] = True
    return on


def _samples(frames, n):
    """(T,) bool on the STFT grid -> (n,) bool on the sample grid."""
    return frames.repeat_interleave(HOP)[:n] if frames.numel() * HOP >= n else \
        nnf.pad(frames.repeat_interleave(HOP), (0, n - frames.numel() * HOP))


def confirmed_tracks(tracks, off_window):
    """The tracked sources that are a diarized off-window speaker: outside the window, not
    near the axis, and within TRACK_CONFIRM_DEG of one of ``off_window`` (direction dicts
    with azimuth and elevation) in both azimuth and elevation.  Empty with TRACK_CONFIRM_DEG 0."""
    if not TRACK_CONFIRM_DEG or not off_window:
        return []
    return [t for t in tracks if not t["in_window"] and not t["near_axis"]
            and any(abs(wrap(t["azimuth"] - d["azimuth"])) <= TRACK_CONFIRM_DEG
                    and abs(t["elevation"] - d["elevation"]) <= TRACK_CONFIRM_DEG for d in off_window)]


def mute_others(x, mute):
    """Silence the samples where ``mute`` (N,) bool is set, with MUTE_FADE_S ramps.

    x : (N,) signal.  Returns (the muted signal, seconds muted).
    """
    if not mute.any():
        return x, 0.0
    keep = (~mute).to(torch.float64)
    k = 2 * int(MUTE_FADE_S * SR) + 1                       # a moving average makes the ramps
    keep = nnf.avg_pool1d(nnf.pad(keep[None, None], (k // 2, k // 2), mode="replicate"), k, stride=1)[0, 0]
    return x * keep.to(x.dtype), float(mute.sum()) / SR


@torch.no_grad()
def enhance(x, sr, target, ignore=(), sepformer=None, diarizer=None, keep_others=False):
    """Run the chain on an 8-channel take (8, N) and return every stage it produces.

    target is the casualty's face (x, y, z) in metres in the array's frame.
    Every stage is always there; "gate" says whether anybody spoke from the
    target's azimuth (the caller decides what to transcribe).  "gated" is
    "final" with the other speakers' stretches muted (or "final" itself with
    keep_others).
    """
    if sepformer is None:
        sepformer = Sepformer()
    if diarizer is None:
        diarizer = Diarizer()

    # Settle on which mics to use.
    ignore = set(ignore) | {i for i in range(x.shape[0]) if x[i].abs().max() < DEAD_PEAK}
    channels = active_channels(ignore)
    ref = reference_index(channels)                      # the reference mic
    x = x[channels]
    if sr != SR:
        x = T.Resample(sr, SR)(x)
    n = x.shape[1]

    # Time-frequency view the DSP works in.
    Y = stft(x)                                          # (M, F, T) complex
    steer = steering_vector(channels, target)            # (F, M) free-field, toward the target

    # 1. WPE ----------------------------------------------------------------
    Y = dereverb(Y)
    wpe = istft(Y[ref], n)

    # 1b. Diarization, each speaker's direction, and the main speaker: the
    #     one within FRONT_DEG of the target's azimuth with the most speech.
    diar = diarizer(wpe)
    diar["directions"] = speaker_directions(Y, channels, diar)
    look_az, look_el = direction(target)
    main, verdict = main_speaker(diar, look_az, look_el)
    gate = {"active": verdict != "none", "verdict": verdict, "main_speaker": main,
            "target": [float(v) for v in target],
            "look": {"azimuth": round(look_az, 2), "elevation": round(look_el, 2)},
            "window_deg": FRONT_DEG, "muted_s": 0.0, "rescued": False, **diar}
    # The gate decides what is transcribed, not what is computed: every stage below
    # runs and is saved whether or not anybody spoke from the window.

    # 1b'. Every sound source by direction alone (doa_tracks: block-wise SRP-PHAT
    #      peaks tracked over time, no diarizer).  A source outside the window is an
    #      interferer whether or not the diarizer gave it a stream: one it fused into
    #      another voice, or one behind the array, is caught here.
    T = Y.shape[-1]
    tracks = doa_tracks.track(*doa_tracks.block_maps(Y, channels))
    for t in tracks:
        off = abs(wrap(t["azimuth"] - look_az))
        t["in_window"] = off <= FRONT_DEG + EDGE_DEG
        t["near_axis"] = not t["in_window"] and off < TRACK_MIN_DEG       # neither casualty nor interferer
        t["segments"] = [[round(a, 2), round(b, 2)] for a, b in t["segments"]]
    gate["tracks"] = tracks

    # 1c. The interferers: every speaker outside the window and its edge.  The
    #     frames where only they talk give the covariance both MVDRs put a null
    #     on; the in-window speakers' frames are where the target's statistics
    #     come from, so the interferers cannot pull the target RTF their way.
    frames = speaker_frames(diar, T)                                        # (S, T) bool
    inside = [d["speaker"] for d in diar["directions"] if in_window(d, look_az)]
    outside = [k for k in range(diar["num_speakers"]) if k not in inside]
    tr_in = doa_tracks.track_frames([t for t in tracks if t["in_window"]], T)
    tr_out = doa_tracks.track_frames([t for t in tracks if not t["in_window"] and not t["near_axis"]], T)
    casualty_on = frames[inside].any(0) | tr_in                             # anybody heard in the window
    target_frames = casualty_on if bool(casualty_on.any()) else None
    interferer = (frames[outside].any(0) | tr_out) & ~casualty_on
    # A tracked interferer with no frames of its own (it only talks over the casualty)
    # gets a geometric null on its direction instead.
    null_steer, geo = [], []
    for t in sorted((t for t in tracks if not t["in_window"] and not t["near_axis"]), key=lambda t: -t["strength"]):
        own = doa_tracks.track_frames([t], T) & ~casualty_on
        t["frames_alone_s"] = round(float(own.sum()) * HOP / SR, 2)
        if int(own.sum()) < MIN_INTERFERER_FRAMES and len(geo) < MAX_GEO_NULLS:
            null_steer.append(steering_vector(channels, doa_tracks.point(t["azimuth"], t["elevation"])))
            geo.append([t["azimuth"], t["elevation"]])
    gate["interferers"] = outside
    gate["tracked_interferers"] = [k for k, t in enumerate(tracks) if not t["in_window"] and not t["near_axis"]]
    gate["geometric_nulls"] = geo
    gate["interferer_s"] = round(float(interferer.sum()) * HOP / SR, 2)
    gate["interferer_null"] = bool(int(interferer.sum()) >= MIN_INTERFERER_FRAMES or geo)

    # 2. GSC: put a null on the talker, and get a speech mask from it. -------
    gsc_beam, mask = gsc(Y, steer, adapt=False)
    gsc_wav = istft(gsc_beam, n)

    # 3. MVDR using the null branch's noise (1 - mask) plus the interferers. --
    mvdr_stft = rtf_mvdr(Y, mask, steer, ref, target_frames, interferer, null_steer)
    mvdr_wav = istft(mvdr_stft, n)

    # 4. SepFormer cleans up the MVDR audio; its output tells us which cells
    #    were really speech. -----------------------------------------------
    enhanced = sepformer(mvdr_wav)
    mask = speech_mask(stft(enhanced), mvdr_stft)

    # 5. Final MVDR, now steered by SepFormer's mask, the null kept. --------
    final = istft(rtf_mvdr(Y, mask, steer, ref, target_frames, interferer, null_steer), n)

    # 6. Second diarization, on the beamformed audio: the casualty is dominant
    #    there and the interferers are already down.  It decides the muting
    #    (only its speakers located outside the window are muted, where they
    #    talk alone), and a casualty the first pass missed gets a second chance:
    #    a speaker found here and located in the window reopens the gate as
    #    "uncertain".  Its speakers are located over the frames the BEAM finds
    #    loud, so a suppressed talker cannot set their direction.  The first
    #    pass stays what the null was built from.
    beam = diarizer(final)
    beam["directions"] = beam_directions(Y, channels, beam, stft(final))   # located by what the beam hears
    beam_inside = [d["speaker"] for d in beam["directions"] if in_window(d, look_az)]
    beam["main_speaker"] = max(beam_inside, key=lambda k: beam["speech_s"][k]) if beam_inside else None
    gate["beam"] = beam
    # Reopening a closed gate takes a beam speaker clearly inside the window (not
    # on its edge): on the empty-label takes the edge is where bystanders land.
    clear = [d for d in beam["directions"] if in_window(d, look_az, edge=False) and d["confidence"] >= RESCUE_CONFIDENCE]
    if not gate["active"] and clear:
        gate.update(active=True, verdict="uncertain", rescued=True)

    # 7. Mute the stretches where only speakers outside the window talk: those
    #    of the first pass (an interferer the beam has attenuated may be too
    #    quiet for the second diarization yet loud enough for Whisper) and those
    #    of the second; never where either pass hears an in-window speaker,
    #    since that is the casualty, whatever the other pass called it.
    gated = final
    if not keep_others:
        # The tracks are not muted on: a tracked source that is not speech (a fan, a
        # reflection) can cover casualty speech the diarizer missed, and muting there
        # loses words; the null takes care of it instead.
        p1 = activity(diar, set(outside), n, final.device)
        p2_out = [k for k in range(beam["num_speakers"]) if k not in beam_inside]
        p2 = activity(beam, set(p2_out), n, final.device)
        keep = (activity(beam, set(beam_inside), n, final.device) | activity(diar, set(inside), n, final.device)
                | _samples(tr_in, n))
        mute = (p1 | p2) & ~keep
        # The diarizer can hand the casualty one long segment that blankets an interferer's
        # turn (2026-10-23 rover take: casualty 1.0-8.3 s, the talker at -62 deg 1.8-4.3 s
        # inside it, nothing muted).  The tracker sees the turns: a tracked source within
        # TRACK_CONFIRM_DEG of a diarized off-window speaker is that speaker, and where it is
        # heard while nothing in the window is tracked or beam-diarized, only the interferer
        # is talking, so the stretch is muted.  Unconfirmed tracks (a fan, a reflection)
        # still never mute.
        confirmed = confirmed_tracks(tracks, [d for d in diar["directions"] if d["speaker"] in outside]
                                     + [d for d in beam["directions"] if d["speaker"] in p2_out])
        gate["muting_tracks"] = [k for k, t in enumerate(tracks) if t in confirmed]
        track_mute = torch.zeros(n, dtype=torch.bool, device=final.device)
        if confirmed:
            track_mute = (_samples(doa_tracks.track_frames(confirmed, T), n) & ~_samples(tr_in, n)
                          & ~activity(beam, set(beam_inside), n, final.device) & ~mute)
        gated, muted = mute_others(final, mute | track_mute)
        gate["muted_s"] = round(muted, 2)
        gate["track_muted_s"] = round(float(track_mute.sum()) / SR, 2)

    return {"wpe": wpe, "gate": gate, "gsc": gsc_wav, "mvdr": mvdr_wav,
            "sepformer": enhanced, "final": final, "gated": gated}


def polish(final, sr):
    """Apply the final 100 Hz high-pass and de-esser (see postprocess.py).

    The de-esser is level-dependent, so the signal is scaled to a known peak
    for it and scaled straight back afterwards -- the written output keeps the
    chain's own level.
    """
    x = final.cpu().numpy().astype(np.float64)
    peak = float(np.abs(x).max())
    if peak < 1e-9:
        return final
    y = postprocess.postprocess(x * (PEAK / peak), sr)
    return torch.from_numpy(y * (peak / PEAK))


def save_wav(path, x, gain=1.0):
    """Peak-normalise a stage to SAVE_PEAK, apply an extra gain, and write it.

    Normalising every stage makes the files easy to listen to side by side;
    gain rides on top of that and is 1.0 unless asked for.
    """
    x = x.detach().float().cpu()
    x = x * (SAVE_PEAK / x.abs().max().clamp_min(1e-9)) * gain
    sf.write(str(path), x.numpy(), SR, subtype="FLOAT")


def speaker_table(gate):
    """The speakers the run found, one row each with their role, as printable text."""
    look = gate["look"]
    head = (f"  speakers: {gate['num_speakers']}    window: azimuth {look['azimuth']:+.1f} +-{FRONT_DEG:g} deg "
            f"(+-{EDGE_DEG:g} deg edge), any elevation (target elevation {look['elevation']:+.1f} deg)")
    if not gate["directions"]:
        return head + "\n    (no speech detected)"
    main, closed = gate["main_speaker"], not gate["active"]
    interferers, nulled = gate.get("interferers", []), gate.get("interferer_null", False)
    rows = ["    #   speech   azimuth   elevation   conf   role"]
    for d in gate["directions"]:
        k = d["speaker"]
        if k == main:
            role = "MAIN SPEAKER (transcribed)"
        elif in_window(d, look["azimuth"]):
            role = "in the window" + (", gate closed" if closed else ", kept with the main speaker")
        elif closed:
            role = "outside the window, gate closed"
        elif k in interferers:
            role = ("INTERFERER, nulled" if nulled else
                    f"INTERFERER, not nulled (only {gate.get('interferer_s', 0.0):.2f} s alone, "
                    f"{MIN_INTERFERER_FRAMES * HOP / SR:.1f} s needed)")
        else:
            role = "outside the window"
        if d.get("disputed"):
            role += f"  (disputed: plain PHAT says {d['azimuth_plain']:+.1f} / {d['elevation_plain']:+.1f})"
        rows.append(f"    {k}   {gate['speech_s'][k]:5.1f} s  {d['azimuth']:+7.1f}   {d['elevation']:+7.1f}   "
                    f"{d['confidence']:4.2f}   {role}")
    tracks = gate.get("tracks")
    if tracks is not None:
        rows.append(f"  sound sources by direction alone (tracked, no diarizer): {len(tracks)}")
        for k, t in enumerate(tracks):
            if closed:
                role = "in the window" if t["in_window"] else "outside the window"
            elif t["in_window"]:
                role = "in the window (the casualty)"
            elif t.get("near_axis"):
                role = f"near the axis (< {TRACK_MIN_DEG:g} deg off): left alone, likely a reflection"
            elif [t["azimuth"], t["elevation"]] in gate.get("geometric_nulls", []):
                role = "INTERFERER, geometric null (no stretch of its own)"
            elif (t.get("frames_alone_s") or 0) * SR / HOP >= MIN_INTERFERER_FRAMES:
                role = f"INTERFERER, nulled ({t['frames_alone_s']:.2f} s alone)"
            else:
                role = f"INTERFERER, only over the casualty ({t.get('frames_alone_s', 0):.2f} s alone): no null"
            rows.append(f"    {k}   {t['active_s']:5.1f} s  {t['azimuth']:+7.1f}   {t['elevation']:+7.1f}   "
                        f"{t['strength']:4.2f}   {role}" + ("  (behind)" if abs(t["azimuth"]) > 90 else ""))
    beam = gate.get("beam")
    if beam:
        rows.append(f"  on the beamformed audio (5_mvdr_final): {beam['num_speakers']} speaker(s)")
        for d in beam["directions"]:
            k = d["speaker"]
            if in_window(d, look["azimuth"]):
                role = "KEPT, in the window" + (" (main)" if k == beam["main_speaker"] else "")
            else:
                role = "outside the window: muted where alone"
            if d.get("disputed"):
                role += f"  (disputed: plain PHAT says {d['azimuth_plain']:+.1f} / {d['elevation_plain']:+.1f})"
            rows.append(f"    {k}   {beam['speech_s'][k]:5.1f} s  {d['azimuth']:+7.1f}   {d['elevation']:+7.1f}   "
                        f"{d['confidence']:4.2f}   {role}")
        if not beam["directions"]:
            rows.append("    (no speech found on the beamformed audio)")
    if closed:
        foot = "  -> gate closed: nobody speaks from the window; nothing transcribed, nothing nulled"
    elif gate.get("rescued"):
        foot = ("  -> the raw audio showed nobody in the window, but the beamformed audio does: "
                "transcribed, flagged uncertain")
    elif main is None:
        foot = "  -> uncertain: no clear main speaker; everything transcribed, flagged"
    else:
        foot = (f"  -> main speaker {main}; interferers: streams {interferers}, tracks {gate.get('tracked_interferers', [])} "
                + (f"nulled in both MVDRs ({gate.get('interferer_s', 0.0):.2f} s alone"
                   + (f", {len(gate['geometric_nulls'])} geometric)" if gate.get("geometric_nulls") else ")")
                   if nulled else "(nothing to null)")
                + (f"; {gate['muted_s']:.2f} s of other speakers muted" if gate.get("muted_s") else "")
                + (f" ({gate['track_muted_s']:.2f} s on tracks {gate['muting_tracks']} alone)" if gate.get("track_muted_s") else ""))
    return "\n".join([head] + rows + [foot])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=None,
                   help="8-channel wav to enhance; without it, record from the Pico")
    p.add_argument("--sec", type=int, default=10,
                   help="seconds to record when --audio is not given (default 10)")
    p.add_argument("--ignore", type=int, nargs="*", default=[], metavar="IDX",
                   help="0-based mic indices to leave out (dead mics are skipped anyway)")
    p.add_argument("--target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="the casualty's face in metres in the array's frame: x right, y up, "
                        "z forward from the centre of the mic ring (from the camera and LiDAR); "
                        f"default straight ahead, {DEFAULT_TARGET}")
    p.add_argument("--locate", nargs="?", const="camera", default=None, metavar="SRC",
                   help="find the casualty's face with the camera and steer at it (face_target.py): "
                        "just --locate takes a frame from the FCB camera, --locate FILE an upright "
                        "image; overrides --target, falls back to it, else straight ahead")
    p.add_argument("--flip", action="store_true",
                   help="the mic array is mounted upside down (turned 180 deg about its forward axis): "
                        "its left/right and top/bottom are swapped, so directions and steering are "
                        "corrected into the upright frame of the camera and the target")
    p.add_argument("--yflip", action="store_true",
                   help="the mic array's top and bottom are swapped but left/right are right (y negated): "
                        "the camera puts a face above the lens while the mics put the voice below")
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=MIRROR,
                   help="the mic array is wired left-right mirrored (its left mic on the right, top "
                        f"still up): x is negated.  Default {'ON' if MIRROR else 'off'}: the rover's array since "
                        "2026-10-23; --no-mirror for takes recorded before.  Check by standing at a known angle: "
                        "the right setting gives the right sign of azimuth AND elevation")
    p.add_argument("--array", choices=sorted(ARRAYS), default=ARRAY,
                   help=f"the mic array's geometry (mic_array.ARRAYS; default {ARRAY}: the 20.8 cm ring since "
                        "2026-10-24; ring18 = the first array, for takes recorded with it up to 2026-10-23)")
    p.add_argument("--whisper", default=WHISPER, metavar="NAME",
                   help=f"Whisper checkpoint stem to transcribe with (default {WHISPER}; "
                        "e.g. base.en for the stock model)")
    p.add_argument("--out", default=None,
                   help="output directory (default: runs/<timestamp>/ below this file)")
    p.add_argument("--gain", type=float, default=1.0,
                   help="linear gain applied to output.wav (default 1.0)")
    p.add_argument("--no-stt", action="store_true",
                   help="skip Whisper transcription and LFM triage (audio only)")
    p.add_argument("--keep-other-speakers", action="store_true",
                   help="do not mute the stretches where only speakers outside the window talk")
    return p.parse_args()


def run_pipeline(audio=None, sec=10, ignore=(), out=None, gain=1.0, no_stt=False, target=None,
                 keep_other_speakers=False, whisper=WHISPER, flip=False, mirror=MIRROR, locate=None,
                 yflip=False, array=ARRAY):
    """Run the whole pipeline once and return LFM's triage as a dict.

    The arguments are the command-line options: audio is an 8-channel wav to
    read (None records sec seconds from the Pico), ignore the 0-based mic
    indices to leave out, out the output directory (None makes a fresh
    runs/<timestamp>/), gain the extra linear gain on output.wav, target the
    casualty's face (x, y, z) in metres in the array's frame (None: straight
    ahead at DEFAULT_TARGET), keep_other_speakers leaves the other speakers'
    stretches in the audio, whisper is the Whisper checkpoint stem, flip says
    the array is mounted upside down (mic_array.flip_array), mirror that it
    is mounted left-right mirrored (mic_array.mirror_array), and locate
    ("camera", /dev/videoN or an upright image) finds the target from the
    camera first (face_target.locate), falling back to target.
    Every stage is still written to the output directory.

    Returns {"verbal_alertness": ..., "injury_regions": ..., "injury_types": ...},
    plus "reason" when nobody spoke from the target's azimuth and "uncertain"
    when the main speaker was on the window's edge, or None when no_stt is set
    (no transcription, so no triage).
    """
    # Every run gets its own timestamped folder, whether the take was read from
    # a wav or recorded from the Pico -- the same behaviour as audioPipe.py.
    out_dir = (Path(out).expanduser() if out
               else HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    use_array(array)
    print(f"==> mic array: {array}")
    if flip_array(flip):
        print("==> --flip: the mic array is mounted upside down; its mics' x and y are negated, "
              "directions are in the camera's frame")
    if mirror_array(mirror):
        print("==> --mirror: the mic array is mounted left-right mirrored; its mics' x is negated")
    if yflip_array(yflip):
        print("==> --yflip: the mic array's top and bottom are swapped; its mics' y is negated")

    # The target: the casualty's face found now with the camera (locate), else the
    # one given (target), else straight ahead.
    located = None
    if locate:
        located = face_target.locate(locate, out=out_dir)
        print(f"==> camera: {face_target.describe(located)}")
        if located["ok"]:
            target = located["target"]
    source = ("the camera (the casualty's face)" if located and located["ok"]
              else "--target" if target is not None else "straight ahead (no target given)")
    target = check_target(target if target is not None else DEFAULT_TARGET)
    az, el = direction(target)
    print(f"==> target ({target[0]:+.2f}, {target[1]:+.2f}, {target[2]:+.2f}) m, {source}: "
          f"{az:+.1f} deg azimuth, {el:+.1f} deg elevation, {math.hypot(*target):.2f} m away")

    # Get the take: either read an 8-channel wav, or record one from the Pico.
    if audio:
        wav = Path(audio).expanduser()
        print(f"==> reading {wav}")
        x, sr = audio_io.load(wav)
    else:
        print(f"==> recording {sec} s from the Pico array")
        x, sr = audio_io.record(sec)

    # Keep the raw take when we recorded it here.
    if not audio:
        audio_io.save_recording(out_dir / "recording.wav", x, sr)

    print(f"==> neural models: {BACKEND}")
    stages = enhance(x, sr, target, ignore, keep_others=keep_other_speakers)

    save_wav(out_dir / "1_wpe.wav", stages["wpe"])
    gate = stages["gate"]
    gate["target_from"] = source
    gate["array"] = array
    gate["array_flipped"] = bool(flip)
    gate["array_mirrored"] = bool(mirror)
    gate["array_yflipped"] = bool(yflip)
    if located is not None:                 # the face search, without the 17 keypoints (face.json has them)
        gate["located"] = {k: v for k, v in located.items() if k != "person"}
        if "person" in located:
            gate["located"]["person"] = {k: v for k, v in located["person"].items() if k != "keypoints"}
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    table = speaker_table(gate)
    (out_dir / "speakers.txt").write_text(table + "\n")
    print(table)
    window = f"{gate['look']['azimuth']:+.1f} +-{FRONT_DEG:g} deg azimuth (any elevation)"
    if gate["verdict"] == "main":
        print(f"  main speaker: speaker {gate['main_speaker']}, inside {window}")
    elif gate["verdict"] == "none":
        print(f"  main speaker: none -- nobody speaks from {window}; stop")
    else:
        print(f"  main speaker: uncertain -- the nearest speaker is within {EDGE_DEG:g} deg of the "
              f"edge of {window}, or weakly located; transcribing, flagged")
    save_wav(out_dir / "2_gsc.wav", stages["gsc"])
    save_wav(out_dir / "3_mvdr.wav", stages["mvdr"])
    save_wav(out_dir / "4_sepformer.wav", stages["sepformer"])
    save_wav(out_dir / "5_mvdr_final.wav", stages["final"])
    output = polish(stages["gated"], SR)
    save_wav(out_dir / "output.wav", output, gain=gain)

    print(f"wrote {out_dir}/output.wav  (stages normalised to {SAVE_PEAK:g}, "
          f"output gain {gain:g}x"
          + (f", {gate['muted_s']:.2f} s of other speakers muted" if gate["muted_s"] else "") + ")")

    if no_stt:
        return None

    if not gate["active"]:                    # the audio is saved; nothing of it is transcribed
        (out_dir / "transcript.txt").write_text("\n")
        triage = {"verbal_alertness": ABSENT, "injury_regions": NOT_ASSESSED,
                  "injury_types": NOT_ASSESSED,        # what Triage gives an empty response
                  "reason": ("no speaker within the target's azimuth window" if gate["num_speakers"]
                             else "no speech detected")}
        (out_dir / "triage.json").write_text(json.dumps(triage) + "\n")
        print('  transcript: ""  (gate closed: the audio above is saved but not transcribed)')
        print(f"  triage:     {json.dumps(triage)}")
        return triage

    text = Whisper(whisper, initial_prompt=QUESTION)(output)   # primed with the question the casualty answered
    (out_dir / "transcript.txt").write_text(text + "\n")
    print(f"  transcript: {text}")

    triage = Triage().predict(text)
    if gate["verdict"] == "uncertain":
        triage["uncertain"] = "main speaker is near the edge of the azimuth window or weakly located"
    (out_dir / "triage.json").write_text(json.dumps(triage) + "\n")
    print(f"  triage:     {json.dumps(triage)}")
    return triage


def main():
    run_pipeline(**vars(parse_args()))


if __name__ == "__main__":
    main()