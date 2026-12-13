#!/usr/bin/env python3
"""Enhance, transcribe and triage a take from the 8-mic array:
WPE -> GSC -> SepFormer -> RTF-MVDR -> Whisper -> Qwen triage.

    python3 audioPipe.py                         # speak prompt, record 10 s, triage
    python3 audioPipe.py --sec 20                # record 20 s
    python3 audioPipe.py --audio rec.wav         # use an existing 8-channel wav
    python3 audioPipe.py --ignore 2              # leave mic index 2 (Mic 3) out

Live run (no ``--audio``):
 1. The ambulatory prompt is synthesized from prompt_ambulatory.txt if its WAV
    is missing or out of date, then spoken through the speakers.
 2. The moment playback stops, the completion flag is written and recording
    starts from the Pico array.
 3. That take goes through the six stages below and is triaged.
 4. If the casualty's verbal alertness is NORMAL the result stands.  Otherwise
    the prompt is spoken and the take recorded and processed one more time, and
    the second result is kept either way.

Stages:
 1. nara_wpe takes the late reverberation out of the mic signals.
 2. A GSC puts a null on boresight; its blocked branch is a noise reference,
    and comparing that with the GSC output gives a first speech mask.
 3. SepFormer (WHAM! 16k enhancement) runs on the speech-masked GSC output,
    and the mask is refined from what it keeps.
 4. That mask weights the covariances an RTF-MVDR is built from, and the
    MVDR output is the result.
 5. Whisper (base, English-only) transcribes that output.
 6. The fine-tuned Qwen3.5-0.8B reads the transcript as a casualty's response
    and gives their verbal alertness and, if that is NORMAL, their injuries.

Runs on the GPU when there is one.  Each run writes to its own directory
(--out, default runs/<timestamp>/ next to this script).  A live run that needs
the repeat writes each attempt to its own attempt_N/ subdirectory:

    recording.wav     the raw 8-channel take (only when recorded here)
    1_wpe.wav         the reference mic after dereverberation
    2_gsc.wav         the GSC output
    3_sepformer.wav   SepFormer on the speech-masked GSC output
    output.wav        the RTF-MVDR output
    transcript.txt    what Whisper heard in output.wav
    triage.json       Qwen's triage of the transcript
    prompt_completed.flag  written the instant the spoken prompt finishes
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torchaudio.transforms as T

import audio_io
from audio_player import play_audio
from config import DEVICE, SR, istft, stft
from flag_manager import clear_flag, set_completion_flag
from gsc import gsc
from mic_array import active_channels, reference_index, steering_vector
from mvdr import rtf_mvdr, target_rtf
from lfm_infer import Triage          # teleops 2026-10-21: the LFM2.5-350M triage (was qwen_infer: Qwen3.5-0.8B)
from sepformer import Sepformer, speech_mask
from transcribe import Whisper
from tts_generator import ensure_prompt_audio
from wpe import dereverb

try:
    import timings as _timings                     # teleops: each stage's time in the run's TIMINGS
except ImportError:                                # the pipeline on its own
    _timings = None


def _lap(t0, stage):
    """teleops: the stage since t0 (the GPU waited for) -> TIMINGS audio / process take / <stage>; -> now."""
    if _timings is None:
        return t0
    _timings.gpu_sync()
    t = time.perf_counter()
    _timings.add("audio", "process take", t - t0, model=stage)
    return t

HERE = Path(__file__).resolve().parent

# The ambulatory prompt (Gate 2) spoken to the casualty before recording.
# Edit `prompt_ambulatory.txt` to change the prompt: the WAV is re-synthesized
# from that text whenever the text changes or the WAV is missing (see
# tts_generator.ensure_prompt_audio), then played.
PROMPT_TXT = HERE / "prompt_ambulatory.txt"
PROMPT_AUDIO = HERE / "prompt_ambulatory.wav"
PROMPT_META = HERE / "prompt_ambulatory.spoken.txt"     # records the cached WAV's text
PROMPT_FLAG = HERE / "prompt_completed.flag"
DEFAULT_PROMPT = (
    "If you can hear me and are able to walk, please stand up and walk towards me."
)
AMBULATORY_PROMPT = DEFAULT_PROMPT
if PROMPT_TXT.exists():
    _text = PROMPT_TXT.read_text(encoding="utf-8").strip()
    if _text:
        AMBULATORY_PROMPT = _text

# One live attempt, plus a single repeat when the casualty is not NORMAL.
MAX_ATTEMPTS = 2
NORMAL = "NORMAL"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=None,
                   help="8-channel wav to enhance; without it, record from the Pico")
    p.add_argument("--sec", type=int, default=10,
                   help="seconds to record when --audio is not given (default 10)")
    p.add_argument("--ignore", type=int, nargs="*", default=[], metavar="IDX",
                   help="0-based mic indices to leave out of the array "
                        "(index N is WAV channel N, i.e. Mic N+1)")
    p.add_argument("--out", default=None,
                   help="output directory (default: runs/<timestamp>/)")
    p.add_argument("--attempts", type=int, default=MAX_ATTEMPTS,
                   help="max live attempts, including the repeat (default 2)")
    p.add_argument("--no-prompt", action="store_true",
                   help="do not speak the prompt before recording (for testing)")
    p.add_argument("--prompt", default=None,
                   help="prompt text to speak (default: the text in prompt_ambulatory.txt)")
    p.add_argument("--regenerate-prompt", action="store_true",
                   help="force re-synthesis of the prompt WAV, even if the cache matches")
    p.add_argument("--prompt-audio", default=str(PROMPT_AUDIO),
                   help="prompt WAV to synthesize into / speak (default: prompt_ambulatory.wav)")
    p.add_argument("--prompt-flag", default=str(PROMPT_FLAG),
                   help="path of the completion flag the prompt raises")
    return p.parse_args()


def speak_prompt(prompt_text: str, audio_path: Path, flag_path: Path,
                 force_regenerate: bool = False) -> None:
    """Synthesize/cache the prompt WAV, speak it, then raise the completion flag.

    The WAV is created first (or overwritten when the prompt text changed or the
    file is missing); ``play_audio`` then blocks until playback finishes, so the
    flag is written the exact moment the prompt stops -- the cue to record.
    """
    clear_flag(flag_path)
    wav = ensure_prompt_audio(prompt_text, audio_path,
                              force_regenerate=force_regenerate, meta_path=PROMPT_META)
    print(f"==> speaking prompt: \"{prompt_text}\"")
    duration = play_audio(wav)
    set_completion_flag(flag_path=flag_path, prompt_text=prompt_text,
                        duration_sec=duration,
                        extra_metadata={"audio_file": str(wav)})
    print("    prompt finished; flag raised, starting recording")


@torch.no_grad()
def process_take(x, sr, channels, ref, out_dir, models, target=None):
    """Run the six stages on an (M, N) take.  Writes artifacts, returns (triage, text).
    target: where the mics look, (x, y, z) m in the array's axes; None = boresight (the default point)."""
    sepformer, whisper, triage = models
    out_dir.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()                             # teleops: the stage times (_lap)

    x = x[channels].to(DEVICE)                          # (M, N)
    if sr != SR:
        x = T.Resample(sr, SR).to(DEVICE)(x)
    n = x.shape[1]
    Y = stft(x)                                         # (M, F, T)
    steer = steering_vector(channels, target)           # (F, M)

    print("==> [1/6] WPE dereverberation")
    Y = dereverb(Y)
    audio_io.save(out_dir / "1_wpe.wav", istft(Y[ref], n))
    t = _lap(t, "WPE (+ STFT)")

    print("==> [2/6] GSC toward " + ("the face" if target is not None else "boresight"))
    _, mask = gsc(Y, steer, adapt=False)
    rtf, _ = target_rtf(Y, mask, steer, ref)
    gsc_out, mask = gsc(Y, rtf)
    gsc_wav = istft(gsc_out, n)
    audio_io.save(out_dir / "2_gsc.wav", gsc_wav)
    t = _lap(t, "GSC")

    print("==> [3/6] SepFormer on the speech-masked GSC output")
    s_hat = sepformer(istft(gsc_out * mask, n))
    mask = speech_mask(stft(s_hat), stft(gsc_wav))
    audio_io.save(out_dir / "3_sepformer.wav", s_hat)
    t = _lap(t, "SepFormer")

    print("==> [4/6] RTF-MVDR from the masked covariances")
    out = istft(rtf_mvdr(Y, mask, steer, ref), n)
    if not torch.isfinite(out).all():
        raise SystemExit("MVDR output is not finite")
    audio_io.save(out_dir / "output.wav", out)
    print(f"==> wrote {out_dir / 'output.wav'}")
    t = _lap(t, "RTF-MVDR")

    print("==> [5/6] Whisper (base.en LoRA) on the MVDR output")
    text = whisper(out)
    (out_dir / "transcript.txt").write_text(text + "\n")
    t = _lap(t, "Whisper base.en LoRA")                 # the LLM's two steps: lfm_infer.Triage.predict
    print(f"    {text}")

    print("==> [6/6] LFM2.5-350M triage of the transcript")
    result = triage.predict(text)
    (out_dir / "triage.json").write_text(json.dumps(result) + "\n")   # (not printed: no JSON on the console,
    return result, text                                                #  teleops 2026-10-22)


def _load_models():
    print("==> loading models (SepFormer, Whisper base.en LoRA, LFM2.5-350M)")
    return Sepformer(), Whisper(), Triage()


@torch.no_grad()
def main():
    args = parse_args()
    channels = active_channels(args.ignore)
    ref = reference_index(channels)
    base_dir = (Path(args.out).expanduser() if args.out
                else HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))

    models = _load_models()

    # An existing wav is processed once: there is nothing to record, so no
    # prompt is spoken and there is no repeat.
    if args.audio:
        print(f"==> reading {args.audio}")
        x, sr = audio_io.load(args.audio)
        print(f"    {x.shape[1] / sr:.2f} s @ {sr} Hz, on {DEVICE}")
        print(f"    using mic index {channels} (reference: {channels[ref]})"
              + (f", ignoring {sorted(set(args.ignore))}" if args.ignore else ""))
        triage, _ = process_take(x, sr, channels, ref, base_dir, models)
        print(f"\n==> final verbal_alertness: {triage['verbal_alertness']}")
        return

    attempts = max(1, args.attempts)
    prompt_text = args.prompt if args.prompt else AMBULATORY_PROMPT
    prompt_audio, prompt_flag = Path(args.prompt_audio), Path(args.prompt_flag)
    triage = None
    for attempt in range(1, attempts + 1):
        out_dir = base_dir / f"attempt_{attempt}" if attempts > 1 else base_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if attempts > 1:
            print(f"\n================= attempt {attempt}/{attempts} =================")

        # 1) synthesize/cache the prompt WAV, speak it; the flag is raised the
        #    instant playback stops
        if args.no_prompt:
            print("==> [prompt] skipped (--no-prompt)")
        else:
            speak_prompt(prompt_text, prompt_audio, prompt_flag, args.regenerate_prompt)

        # 2) record, then run the whole pipeline on that take
        print(f"==> recording {args.sec} s from the Pico array")
        x, sr = audio_io.record(args.sec)
        audio_io.save_recording(out_dir / "recording.wav", x, sr)
        print(f"    {x.shape[1] / sr:.2f} s @ {sr} Hz, on {DEVICE}")
        print(f"    using mic index {channels} (reference: {channels[ref]})"
              + (f", ignoring {sorted(set(args.ignore))}" if args.ignore else ""))
        triage, _ = process_take(x, sr, channels, ref, out_dir, models)

        # 3) NORMAL stands; otherwise repeat once, keeping the second result
        if triage["verbal_alertness"] == NORMAL:
            break
        if attempt < attempts:
            print(f"    verbal alertness is {triage['verbal_alertness']}: "
                  "speaking the prompt and recording again")

    (base_dir / "triage.json").write_text(json.dumps(triage) + "\n")
    print(f"\n==> final verbal_alertness: {triage['verbal_alertness']}")
    print(f"    {json.dumps(triage)}")


if __name__ == "__main__":
    main()
