#!/usr/bin/env python3
"""The final pipeline behind a gate on audio from the steering direction, fully standalone:

    WPE -> direction gate -> GSC -> MVDR -> SepFormer -> MVDR -> 100 Hz high-pass
                                       + de-esser -> Whisper -> LFM triage
                         `-> no audio from the steering direction:
                             transcript "" and the triage of an empty response

Every module this imports lives in this same folder, and the neural models are
cached in pretrained_models/ next to it, so the folder runs on its own.

What every step is for
----------------------
WPE        take the late reverberation (echo) out of the eight mic signals.
Gate       MVDR (Capon) power toward the steering direction, block by block
           (srp_gate.py): is there audio from within +-15 deg of it (straight
           ahead) in azimuth and elevation, at least 6 dB above that direction's
           own background, for at least 1 s?  If not, stop here.
GSC        place a null on the talker.  What the array then hears with the
           talker removed is a clean-ish noise reference, and comparing that
           with the normal beam gives a speech mask.
MVDR       beamform the mics.  The GSC's null branch supplies the noise, so the
           beam is steered away from where the noise is.
SepFormer  a neural enhancer that cleans up the MVDR output and, by looking at
           what it kept, gives a better speech mask.
MVDR       beamform one last time with that better mask -- this is the output.
High-pass  remove rumble below 100 Hz.
De-esser   tame hard 's' sounds.
Whisper    transcribe the finished audio (transcript.txt).
LFM        triage the transcript (triage.json).

    .venv/bin/python pipeline.py --audio <take>/recording.wav --ignore 6

Without --audio, it records a fresh take from the 8-mic Pico array first:

    .venv/bin/python pipeline.py --sec 20 --ignore 6

From other code, run_pipeline() takes the same options and returns the triage dict:

    from pipeline import run_pipeline
    triage = run_pipeline(audio="<take>/recording.wav", ignore=[6])

Writes into --out (default: a fresh runs/<timestamp>/ folder below this file,
so every run is kept):
    recording.wav       the raw 8-channel take (only when recorded here)
    1_wpe.wav           reference mic after dereverberation
    gate.json           the gate's decision and each block's direction
    -- when there is no audio from the steering direction, only transcript.txt ("") and
       triage.json follow; otherwise: --
    2_gsc.wav           GSC output (the null is placed)
    3_mvdr.wav          MVDR on the GSC null branch
    4_sepformer.wav     SepFormer's output
    5_mvdr_final.wav    last MVDR, before polishing
    output.wav          the finished audio: 100 Hz high-pass + de-esser
    transcript.txt      what Whisper heard in output.wav
    triage.json         LFM's triage of the transcript

Every stage is peak-normalised to 0.9 on the way out; --gain adds extra level
on top of that for output.wav.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T

import audio_io
import postprocess
from config import SR, istft, stft
from gsc import gsc
from mic_array import active_channels, reference_index, steering_vector
from mvdr import rtf_mvdr
from lfm_infer import ABSENT, NOT_ASSESSED, QUESTION, Triage
from sepformer import Sepformer, speech_mask
from srp_gate import activity, look_of
from transcribe import Whisper
from wpe import dereverb

HERE = Path(__file__).resolve().parent

DEAD_PEAK = 1e-6            # a mic that never moves is unplugged
PEAK = 0.9                  # level the de-esser's dBFS thresholds assume
SAVE_PEAK = 0.9             # every saved stage is peak-normalised to this


@torch.no_grad()
def enhance(x, sr, ignore=(), sepformer=None, target=None, lap=None):
    """Run the chain on an 8-channel take (8, N) and return every stage it produces.

    "gate" is always there; when there is no audio from the steering
    direction the chain stops after WPE and there is no "final".
    teleops 2026-10-21: target = where the array looks ((x, y, z) m in its axes; None =
    straight ahead) - the beams AND the gate's window; lap(stage) is called after every stage (TIMINGS).
    """
    if sepformer is None:
        sepformer = Sepformer()
    lap = lap or (lambda stage: None)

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
    steer = steering_vector(channels, target)            # (F, M) free-field look direction

    # 1. WPE ----------------------------------------------------------------
    Y = dereverb(Y)
    wpe = istft(Y[ref], n)
    lap("WPE (+ STFT)")

    # 1b. Gate: is there audio from the steering direction? ---------------
    gate = activity(Y, channels, look_of(target) if target is not None else None)
    lap("direction gate (MVDR power)")
    if not gate["active"]:
        return {"wpe": wpe, "gate": gate}

    # 2. GSC: put a null on the talker, and get a speech mask from it. -------
    gsc_beam, mask = gsc(Y, steer, adapt=False)
    gsc_wav = istft(gsc_beam, n)
    lap("GSC")

    # 3. MVDR using the null branch's noise (1 - mask). --------------------
    mvdr_stft = rtf_mvdr(Y, mask, steer, ref)
    mvdr_wav = istft(mvdr_stft, n)
    lap("MVDR")

    # 4. SepFormer cleans up the MVDR audio; its output tells us which cells
    #    were really speech. -----------------------------------------------
    enhanced = sepformer(mvdr_wav)
    mask = speech_mask(stft(enhanced), mvdr_stft)
    lap("SepFormer")

    # 5. Final MVDR, now steered by SepFormer's mask. ----------------------
    final = istft(rtf_mvdr(Y, mask, steer, ref), n)
    lap("MVDR (final)")

    return {"wpe": wpe, "gate": gate, "gsc": gsc_wav, "mvdr": mvdr_wav,
            "sepformer": enhanced, "final": final}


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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=None,
                   help="8-channel wav to enhance; without it, record from the Pico")
    p.add_argument("--sec", type=int, default=10,
                   help="seconds to record when --audio is not given (default 10)")
    p.add_argument("--ignore", type=int, nargs="*", default=[], metavar="IDX",
                   help="0-based mic indices to leave out (dead mics are skipped anyway)")
    p.add_argument("--out", default=None,
                   help="output directory (default: runs/<timestamp>/ below this file)")
    p.add_argument("--gain", type=float, default=1.0,
                   help="linear gain applied to output.wav (default 1.0)")
    p.add_argument("--no-stt", action="store_true",
                   help="skip Whisper transcription and LFM triage (audio only)")
    return p.parse_args()


def run_pipeline(audio=None, sec=10, ignore=(), out=None, gain=1.0, no_stt=False):
    """Run the whole pipeline once and return LFM's triage as a dict.

    The arguments are the command-line options: audio is an 8-channel wav to
    read (None records sec seconds from the Pico), ignore the 0-based mic
    indices to leave out, out the output directory (None makes a fresh
    runs/<timestamp>/), gain the extra linear gain on output.wav. Every stage
    is still written to the output directory.

    Returns {"verbal_alertness": ..., "injury_regions": ..., "injury_types": ...},
    or None when no_stt is set (no transcription, so no triage).
    """
    # Get the take: either read an 8-channel wav, or record one from the Pico.
    if audio:
        wav = Path(audio).expanduser()
        print(f"==> reading {wav}")
        x, sr = audio_io.load(wav)
    else:
        print(f"==> recording {sec} s from the Pico array")
        x, sr = audio_io.record(sec)

    # Every run gets its own timestamped folder, whether the take was read from
    # a wav or recorded from the Pico -- the same behaviour as audioPipe.py.
    out_dir = (Path(out).expanduser() if out
               else HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep the raw take when we recorded it here.
    if not audio:
        audio_io.save_recording(out_dir / "recording.wav", x, sr)

    stages = enhance(x, sr, ignore)

    save_wav(out_dir / "1_wpe.wav", stages["wpe"])
    gate = stages["gate"]
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(f"  gate: audio from the steering direction for {gate['window_s']:.2f} s of {gate['active_s']:.2f} s "
          f"-> {'run' if gate['active'] else 'none, stop'}")
    if not gate["active"]:
        if no_stt:
            return None
        (out_dir / "transcript.txt").write_text("\n")
        triage = {"verbal_alertness": ABSENT, "injury_regions": NOT_ASSESSED,
                  "injury_types": NOT_ASSESSED}       # what Triage gives an empty response
        (out_dir / "triage.json").write_text(json.dumps(triage) + "\n")
        print('  transcript: ""')
        print(f"  triage:     {json.dumps(triage)}")
        return triage

    save_wav(out_dir / "2_gsc.wav", stages["gsc"])
    save_wav(out_dir / "3_mvdr.wav", stages["mvdr"])
    save_wav(out_dir / "4_sepformer.wav", stages["sepformer"])
    save_wav(out_dir / "5_mvdr_final.wav", stages["final"])
    output = polish(stages["final"], SR)
    save_wav(out_dir / "output.wav", output, gain=gain)

    print(f"wrote {out_dir}/output.wav  (stages normalised to {SAVE_PEAK:g}, "
          f"output gain {gain:g}x)")

    if no_stt:
        return None

    text = Whisper(initial_prompt=QUESTION)(output)     # primed with the question the casualty answered (~/Audio)
    (out_dir / "transcript.txt").write_text(text + "\n")
    print(f"  transcript: {text}")

    triage = Triage().predict(text)
    (out_dir / "triage.json").write_text(json.dumps(triage) + "\n")
    print(f"  triage:     {json.dumps(triage)}")
    return triage


def main():
    run_pipeline(**vars(parse_args()))


if __name__ == "__main__":
    main()