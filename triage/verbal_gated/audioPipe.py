#!/usr/bin/env python3
"""teleops adapter (2026-10-21): the NEW audio chain (~/Audio, the audio team's "srp_gated_pipeline": pipeline.py)
behind the interface teleops' verbal_runner.Verbal has always used (triage/config.yaml verbal.dir = this folder):

    AMBULATORY_PROMPT, PROMPT_AUDIO, PROMPT_FLAG, speak_prompt()   the spoken verbal prompt (as before)
    _load_models() -> (SepFormer, Whisper, Triage)                 SepFormer, Whisper base.en LoRA, LFM2.5-350M
    process_take(x, sr, channels, ref, out_dir, models, target)   one 8-channel take -> (triage dict, transcript)
    DEVICE

The chain (pipeline.enhance, unchanged but for the teleops hooks): WPE -> direction gate (MVDR power toward the
steering direction, +-15 deg) -> GSC -> MVDR -> SepFormer -> MVDR -> 100 Hz high-pass + de-esser -> Whisper
base.en (LoRA fine-tuned on the array) -> LFM2.5-350M triage (step 1 verbal, step 2 injuries). Nothing from the
steering direction (the gate closed) -> transcript "" and ABSENT/NOT TESTABLE, as pipeline.run_pipeline does.
Per take, in out_dir: 1_wpe.wav, gate.json, 2_gsc.wav, 3_mvdr.wav, 4_sepformer.wav, 5_mvdr_final.wav, output.wav,
transcript.txt, triage.json. What teleops changed in the audio team's files: TELEOPS_CHANGES.md."""
import json
import time
from pathlib import Path

import torch

import pipeline
from audio_player import play_audio
from config import DEVICE
from flag_manager import clear_flag, set_completion_flag
from lfm_infer import ABSENT, NOT_ASSESSED, QUESTION, Triage
from sepformer import Sepformer
from transcribe import Whisper
from tts_generator import ensure_prompt_audio

try:
    import timings as _timings                     # teleops: each stage's time in the run's TIMINGS
except ImportError:                                # the folder on its own
    _timings = None

HERE = Path(__file__).resolve().parent

# The ambulatory prompt spoken to the casualty before recording (as triage/verbal/audioPipe.py): edit
# prompt_ambulatory.txt to change it; the WAV is re-synthesized when the text changes (tts_generator).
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


def _load_models():
    print("==> loading models (SepFormer, Whisper base.en LoRA, LFM2.5-350M triage)")
    return Sepformer(), Whisper(initial_prompt=QUESTION), Triage()   # primed with the question (~/Audio, 2026-10-22)


@torch.no_grad()
def process_take(x, sr, channels, ref, out_dir, models, target=None):
    """One (8, N) take -> (triage dict, transcript). channels: the mics to use (teleops' ignore list and silent
    mics already left out; pipeline.enhance picks the same reference mic itself, so `ref` is not needed);
    target: where the array looks, (x, y, z) m in its axes; None = straight ahead (the default point)."""
    sepformer, whisper, triage = models
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = [time.perf_counter()]

    def lap(stage):                                    # TIMINGS: audio / process take / <stage>
        if _timings is not None:
            _timings.gpu_sync()
            now = time.perf_counter()
            _timings.add("audio", "process take", now - t[0], model=stage)
            t[0] = now

    ignore = [c for c in range(x.shape[0]) if c not in channels]
    print("==> [1/4] WPE -> direction gate -> GSC -> MVDR -> SepFormer -> MVDR"
          + ("  (looking at the face)" if target is not None else "  (looking straight ahead)"))
    stages = pipeline.enhance(x, sr, ignore, sepformer, target=target, lap=lap)
    pipeline.save_wav(out_dir / "1_wpe.wav", stages["wpe"])
    gate = stages["gate"]
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(f"[audio] Direction gate: {'open' if gate['active'] else 'CLOSED'} - audio from the steering direction "
          f"for {gate['window_s']:.1f} s of {gate['active_s']:.1f} s"
          + ("" if gate["active"] else " -> nothing to transcribe (ABSENT/NOT TESTABLE)"))
    if not gate["active"]:
        text = ""
        result = {"verbal_alertness": ABSENT, "injury_regions": NOT_ASSESSED,
                  "injury_types": NOT_ASSESSED}       # what Triage gives an empty response (as run_pipeline)
        (out_dir / "transcript.txt").write_text("\n")
        (out_dir / "triage.json").write_text(json.dumps(result) + "\n")
        return result, text

    pipeline.save_wav(out_dir / "2_gsc.wav", stages["gsc"])
    pipeline.save_wav(out_dir / "3_mvdr.wav", stages["mvdr"])
    pipeline.save_wav(out_dir / "4_sepformer.wav", stages["sepformer"])
    pipeline.save_wav(out_dir / "5_mvdr_final.wav", stages["final"])
    output = pipeline.polish(stages["final"], pipeline.SR)
    pipeline.save_wav(out_dir / "output.wav", output)
    lap("high-pass + de-esser")
    print(f"==> wrote {out_dir / 'output.wav'}")

    print("==> [2/4] Whisper base.en (LoRA) on the output")
    text = whisper(output)
    (out_dir / "transcript.txt").write_text(text + "\n")
    lap("Whisper base.en LoRA")
    print(f"    {text}")

    print("==> [3/4] LFM2.5-350M triage of the transcript")   # its two steps time themselves (lfm_infer)
    result = triage.predict(text)
    (out_dir / "triage.json").write_text(json.dumps(result) + "\n")
    print("==> [4/4] triage done")   # (its JSON is in triage.json - not on the console, 2026-10-22)
    return result, text
