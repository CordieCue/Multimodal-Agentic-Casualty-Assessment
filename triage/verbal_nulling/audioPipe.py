#!/usr/bin/env python3
"""teleops adapter (2026-10-23): the audioNulling chain (the audio team's Gate 3 pipeline, rover1 ~/audioNulling,
here as pipeline.py) behind the interface teleops' verbal_runner.Verbal has always used
(triage/config.yaml verbal.dir = verbal_nulling):

    AMBULATORY_PROMPT, PROMPT_AUDIO, PROMPT_FLAG, PROMPT_META, speak_prompt()   the spoken verbal prompt (as before)
    clear_flag, set_completion_flag, ensure_prompt_audio                         (verbal_runner's stoppable prompt)
    _load_models() -> (SepFormer, Whisper, Triage, Diarizer, FaceFinder)          loaded ONCE, kept (warm process too)
    process_take(x, sr, channels, ref, out_dir, models, target=None, face_xy=None, frame=None)
                                                                     -> (triage dict, transcript)
    process_rode_take(x, out_dir, models)    the RØDE fallback mic's take (no Pico array on USB; rode.py, 2026-10-24)
    DEVICE, TAKES_FACE, TAKES_FRAME

The chain (pipeline.enhance, unchanged): WPE -> Nemotron diarization -> each speaker's direction (SRP-PHAT, whole
sphere) + the direction-only source tracker -> main-speaker gate (+-12 deg of the target's azimuth) -> GSC mask ->
MVDR with a null on the off-window talkers -> SepFormer -> MVDR -> diarization again on the beam (rescue, muting)
-> the other speakers' solo stretches muted -> 100 Hz high-pass + de-esser -> Whisper small.en LoRA v12 (primed with
the triage question) -> LFM2.5-350M triage. Nobody in the window -> transcript "" and ABSENT/NOT TESTABLE with a
reason; every stage wav is written either way.

The target (triage/config.yaml verbal.steer "face", the default), first that applies:
  1. frame: the chain's OWN camera frame of the take (verbal_runner grabs the newest frame of teleops' shared camera
     as the recording starts) -> YOLO11m-pose here (face_target.FaceFinder) -> the casualty by face_target's score
     (feet lowest in the picture, widest box, nearest the centre) -> the face pixel -> face_target.ray with the
     frame's own size (the FCB's intrinsics; the lens sits at the array's centre) -> 2 m along it. Saved with the
     take: frame.jpg, face.jpg (every person, the casualty in green, the face marked), face.json.
  2. face_xy: teleops' face check pixel (its YOLO before the take), when the own frame shows nobody or is missing;
     mapped with the own frame's size, else FACE_FRAME_WH.
  3. straight ahead at 2 m (pipeline.DEFAULT_TARGET); also always with verbal.steer "ahead".

Per take, in out_dir: 1_wpe.wav, 2_gsc.wav, 3_mvdr.wav, 4_sepformer.wav, 5_mvdr_final.wav, output.wav, gate.json,
speakers.txt, transcript.txt, triage.json, and with a frame: frame.jpg, face.jpg, face.json.
What teleops changed / added: TELEOPS_CHANGES.md."""
import json
import math
import sys
import time
from pathlib import Path

# librosa (the diarizer's feature extractor needs librosa.filters.mel) and its small dependencies are not in the
# teleops:humble image: they are unpacked in pylibs/ (from wheels/, see TELEOPS_CHANGES.md) and put LAST on the path,
# so they never shadow the image's own packages (as ocular/pylibs). transformers caches "is librosa there?" the
# first time it asks; anything that asked before this folder was on the path gets the question again.
_PYLIBS = Path(__file__).resolve().parent / "pylibs"
if _PYLIBS.is_dir() and str(_PYLIBS) not in sys.path:
    sys.path.append(str(_PYLIBS))
    if "transformers" in sys.modules:
        try:
            from transformers.utils import import_utils as _iu
            getattr(_iu.is_librosa_available, "cache_clear", lambda: None)()
        except Exception:
            pass

import torch

import face_target
import pipeline
from audio_player import play_audio
from config import DEVICE, SR
from diarize import Diarizer
from flag_manager import clear_flag, set_completion_flag
from lfm_infer import ABSENT, NOT_ASSESSED, QUESTION, Triage
import mic_array
from mic_array import check_target
from sepformer import Sepformer
from transcribe import WHISPER, Whisper
import rode                        # the RØDE fallback mic (no Pico array on USB): verbal_runner._mic, process_rode_take
from tts_generator import ensure_prompt_audio

try:
    import timings as _timings                     # teleops: each stage's time in the run's TIMINGS
except ImportError:                                # the folder on its own
    _timings = None

HERE = Path(__file__).resolve().parent
TAKES_FACE = True                  # process_take steers at face_xy (verbal_runner passes it with verbal.steer: face)
TAKES_FRAME = True                 # ... and, first, at the face it finds itself in frame (the take's own camera frame)
FACE_FRAME_WH = (1080, 1920)       # teleops' upright camera frame size, for face_xy when no frame came with the take
                                   # (portrait again since the 2026-10-31 remount; landscape (1920, 1080) 10-24..10-31)
CONFIG = HERE.parent / "config.yaml"   # triage/config.yaml: verbal.mics = how the array is wired (read every take)

# The ambulatory prompt spoken to the casualty before recording (as the other chains): edit prompt_ambulatory.txt
# to change it; the WAV is re-synthesized when the text changes (tts_generator).
PROMPT_TXT = HERE / "prompt_ambulatory.txt"
PROMPT_AUDIO = HERE / "prompt_ambulatory.wav"
PROMPT_META = HERE / "prompt_ambulatory.spoken.txt"     # records the cached WAV's text
PROMPT_FLAG = HERE / "prompt_completed.flag"
DEFAULT_PROMPT = "If you can hear me and are able to walk, please stand up and walk towards me."
AMBULATORY_PROMPT = DEFAULT_PROMPT
if PROMPT_TXT.exists():
    _text = PROMPT_TXT.read_text(encoding="utf-8").strip()
    if _text:
        AMBULATORY_PROMPT = _text


def speak_prompt(prompt_text: str, audio_path: Path, flag_path: Path, force_regenerate: bool = False) -> None:
    """Synthesize/cache the prompt WAV, speak it, then raise the completion flag (the cue to record)."""
    clear_flag(flag_path)
    wav = ensure_prompt_audio(prompt_text, audio_path, force_regenerate=force_regenerate, meta_path=PROMPT_META)
    print(f"==> speaking prompt: \"{prompt_text}\"")
    duration = play_audio(wav)
    set_completion_flag(flag_path=flag_path, prompt_text=prompt_text, duration_sec=duration,
                        extra_metadata={"audio_file": str(wav)})
    print("    prompt finished; flag raised, starting recording")


def _load_models():
    """Every model of the chain, once: (SepFormer, Whisper, LFM triage, Nemotron diarizer, YOLO11m-pose face finder
    or None). verbal_runner keeps the tuple for the whole run (and the warm process across runs); index 2 stays the
    triage (verbal_runner reads its .trace)."""
    print(f"==> loading models (SepFormer, Whisper {WHISPER}, LFM2.5-350M triage, Nemotron 3 diarization, "
          "YOLO11m-pose for the face)")
    try:
        finder = face_target.FaceFinder()
    except Exception as e:                             # no ultralytics / weights: steer by teleops' face check
        print(f"[audio] !! no face finder ({e!r}): the steering uses teleops' face check, else straight ahead")
        finder = None
    return Sepformer(), Whisper(WHISPER, initial_prompt=QUESTION), Triage(), Diarizer(), finder


def _own_face(frame, finder, out_dir):
    """The casualty's face in the take's own frame (as face_target.locate, on a frame already in hand) -> the face
    search dict (face_target's format); frame.jpg, face.jpg (marked) and face.json are written to out_dir."""
    t0 = time.time()
    res = dict(ok=False, source="the take's own camera frame (teleops' shared camera, at the recording start)",
               target=None)
    h, w = frame.shape[:2]
    res["frame"] = [w, h]
    people = finder(frame)
    res["people"] = len(people)
    person = next((p for p in people if p["face_px"]), None)          # the best casualty score with a face
    res["others"] = [{"box": p["box"], "centre_dist": p["centre_dist"], "bottom": p["bottom"], "width": p["width"],
                      "score": p["score"], "conf": p["conf"]} for p in people if p is not person]
    if person is None:
        res["reason"] = "no person in the frame" if not people else f"{len(people)} box(es), no face or shoulders seen"
        return face_target._finish(res, out_dir, frame, people, t0)
    res["person"] = {k: person[k] for k in ("box", "conf", "n_keypoints", "centre_dist", "bottom", "width", "score",
                                            "keypoints")}
    res.update(pixel=person["face_px"], face_from=person["face_from"], face_keypoints=person["face_keypoints"])
    unit = face_target.ray(*person["face_px"], (w, h))
    az, el = face_target.direction_of(unit)
    res.update(ok=True, target=[round(float(c * face_target.TARGET_DIST), 3) for c in unit],
               azimuth_deg=round(az, 1), elevation_deg=round(el, 1))
    return face_target._finish(res, out_dir, frame, people, t0)


def _upright(w, h):
    """Is a w x h camera frame the way face_target expects it (UPRIGHT: landscape for "none", portrait for cw90 / ccw90)?
    A frame turned the other way (teleops' frame_sources.CAMERA_ROTATE not matching the camera's mount) would put the face
    in a wrong direction, so the steering does not use it."""
    return (h > w) == (face_target.upright() in ("cw90", "ccw90"))


def _target(target, face_xy, frame=None, finder=None, out_dir=None):
    """-> ((x, y, z) m in the array's axes, where it came from, the own frame's face search dict or None)."""
    if target is not None:
        return check_target(target), "at the given target", None
    located = None
    if frame is not None and not _upright(frame.shape[1], frame.shape[0]):
        h, w = frame.shape[:2]
        reason = (f"the camera frame is {w}x{h}, sideways for this camera mount (teleops' frame_sources.CAMERA_ROTATE "
                  f"vs face_target.UPRIGHT {face_target.upright()!r})")
        print(f"[audio] !! {reason} - no face steering", flush=True)
        return tuple(pipeline.DEFAULT_TARGET), "straight ahead (camera frame sideways)", dict(ok=False, reason=reason)
    if frame is not None and finder is not None:
        try:
            located = _own_face(frame, finder, out_dir)
        except Exception as e:
            located = dict(ok=False, reason=f"face search failed: {e!r}")
        if located.get("ok"):
            u, v = located["pixel"]
            w, h = located["frame"]
            return (tuple(float(c) for c in located["target"]),
                    f"at the face in its own frame, pixel ({u:.0f}, {v:.0f}) of {w}x{h}", located)
    if face_xy is not None:
        u, v = (float(c) for c in face_xy)
        w, h = (frame.shape[1], frame.shape[0]) if frame is not None else FACE_FRAME_WH
        if 0 <= u < w and 0 <= v < h:
            unit = face_target.ray(u, v, (w, h))
            why = f" ({located.get('reason')})" if located else ""
            return (tuple(float(c) * face_target.TARGET_DIST for c in unit),
                    f"at teleops' face check, pixel ({u:.0f}, {v:.0f}) of {w}x{h}{why}", located)
    return tuple(pipeline.DEFAULT_TARGET), "straight ahead (no face)", located


def _mics_orientation():
    """triage/config.yaml verbal.mics {array, mirror, flip, yflip} -> applied to mic_array.MICS (doa shares it): array =
    the geometry (mic_array.ARRAYS: ring21 = the 20.8 cm ring since 2026-10-24, the default; ring18 = the first array,
    for replaying takes made with it), mirror negates the mics' x (left and right swapped), yflip their y, flip both.
    Read every take, so an edit counts at the next take even in the warm process. -> the active settings."""
    m = {}
    try:
        import yaml
        m = ((yaml.safe_load(CONFIG.read_text()) or {}).get("verbal") or {}).get("mics") or {}
    except Exception as e:
        print(f"[audio] !! {CONFIG}: {e!r} - mics as wired in mic_array.py")
    array = m.get("array") or mic_array.DEFAULT_ARRAY
    if array != mic_array.ARRAY:
        mic_array.use_array(array)     # the plain geometry (no flags), the grid cache cleared; the flags follow
    before = (mic_array.FLIPPED, mic_array.MIRRORED, mic_array.YFLIPPED)
    mic_array.flip_array(bool(m.get("flip")))
    mic_array.mirror_array(bool(m.get("mirror")))
    mic_array.yflip_array(bool(m.get("yflip")))
    if (mic_array.FLIPPED, mic_array.MIRRORED, mic_array.YFLIPPED) != before:
        import doa
        doa._grid.clear()              # SRP-PHAT's cached direction grid (doa, doa_tracks) was built on the old geometry
    return [mic_array.ARRAY] + [k for k in ("mirror", "flip", "yflip") if m.get(k)]


def _gate_line(gate, source):
    """The console's one line about the gate (the full table is in speakers.txt)."""
    look = gate["look"]
    window = f"window {look['azimuth']:+.1f} ±{pipeline.FRONT_DEG:g}°, looking {source}"
    if not gate["active"]:
        who = (f"{gate['num_speakers']} speaker(s), none in the window" if gate["num_speakers"]
               else "no speech detected")
        return f"[audio] Direction gate: CLOSED ({window}) - {who} -> nothing to transcribe (ABSENT/NOT TESTABLE)"
    main = next((d for d in gate["directions"] if d["speaker"] == gate["main_speaker"]), None)
    head = (f"OPEN, main speaker at {main['azimuth']:+.1f}°" if main is not None and gate["verdict"] == "main" else
            "UNCERTAIN (rescued by the beamformed audio)" if gate.get("rescued") else
            "UNCERTAIN (speaker near the window's edge)")
    extra = []
    if gate.get("interferer_null"):
        extra.append(f"interferers nulled ({gate.get('interferer_s', 0):.1f} s alone)")
    if (gate.get("muted_s") or 0) >= 0.05:
        extra.append(f"{gate['muted_s']:.1f} s of other voices muted")
    if gate.get("mics_orientation"):
        extra.append("mics " + " ".join(gate["mics_orientation"]))
    return f"[audio] Direction gate: {head} ({window})" + "".join(f"  ·  {e}" for e in extra)


@torch.no_grad()
def process_take(x, sr, channels, ref, out_dir, models, target=None, face_xy=None, frame=None):
    """One (8, N) take -> (triage dict, transcript). channels: the mics to use (teleops' ignore list and silent
    mics already left out; pipeline.enhance picks the same reference mic itself, so `ref` is not needed).
    target: (x, y, z) m in the array's axes; else the face found in frame (the take's own upright BGR camera frame,
    H x W x 3); else face_xy (teleops' face check pixel); else straight ahead at 2 m."""
    sepformer, whisper, triage, diarizer = models[:4]
    finder = models[4] if len(models) > 4 else None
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
    mics = _mics_orientation()
    point, source, located = _target(target, face_xy, frame, finder, out_dir)
    if located is not None:
        print(f"[audio] Own frame: {face_target.describe(located)}", flush=True)
        lap("own frame: YOLO11m-pose, the face, saved")
    print("==> [1/4] WPE -> diarization -> directions -> gate -> GSC -> MVDR (null) -> SepFormer -> MVDR -> mute")
    stages = pipeline.enhance(x, sr, point, ignore, sepformer, diarizer)
    lap("WPE, diarization x2, directions, GSC, MVDR x2, SepFormer, muting")
    gate = stages["gate"]
    gate.update(target_from=source, face_xy=list(face_xy) if face_xy is not None else None, mics_orientation=mics)
    if located is not None:                    # the face search without the 17 keypoints (face.json has them)
        gate["located"] = {k: v for k, v in located.items() if k != "person"}
        if "person" in located:
            gate["located"]["person"] = {k: v for k, v in located["person"].items() if k != "keypoints"}
    for name, key in (("1_wpe", "wpe"), ("2_gsc", "gsc"), ("3_mvdr", "mvdr"), ("4_sepformer", "sepformer"),
                      ("5_mvdr_final", "final")):
        pipeline.save_wav(out_dir / f"{name}.wav", stages[key])
    output = pipeline.polish(stages["gated"], SR)
    pipeline.save_wav(out_dir / "output.wav", output)
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    (out_dir / "speakers.txt").write_text(pipeline.speaker_table(gate) + "\n")
    lap("high-pass + de-esser, saving")
    print(_gate_line(gate, source), flush=True)

    if not gate["active"]:
        text = ""
        result = {"verbal_alertness": ABSENT, "injury_regions": NOT_ASSESSED, "injury_types": NOT_ASSESSED,
                  "reason": ("no speaker within the target's azimuth window" if gate["num_speakers"]
                             else "no speech detected")}
        (out_dir / "transcript.txt").write_text("\n")
        (out_dir / "triage.json").write_text(json.dumps(result) + "\n")
        return result, text

    print(f"==> [2/4] Whisper {WHISPER} on the output")
    text = whisper(output)
    (out_dir / "transcript.txt").write_text(text + "\n")
    lap(f"Whisper {WHISPER}")
    print(f"    {text}")

    print("==> [3/4] LFM2.5-350M triage of the transcript")   # its two steps time themselves (lfm_infer)
    result = triage.predict(text)
    if gate["verdict"] == "uncertain":
        result["uncertain"] = "main speaker is near the edge of the azimuth window or weakly located"
    (out_dir / "triage.json").write_text(json.dumps(result) + "\n")
    print("==> [4/4] triage done")
    return result, text


@torch.no_grad()
def process_rode_take(x, out_dir, models, mic_sr=None):
    """teleops 2026-10-24: one take from the RØDE fallback mic (rode.py: no Pico 8-mic array on USB) -> (triage dict,
    transcript), as process_take returns it. x: mono (N,) at 16 kHz. One raw mic: no WPE, beams, SepFormer or
    direction gate - Silero VAD (too little speech: ABSENT/NOT TESTABLE with a reason, Whisper skipped) -> this
    chain's Whisper (rode.transcribe: + one retry without the prompt) -> the same LFM triage. Writes transcript.txt,
    triage.json, take.json in out_dir (recording.wav is the take as the mic gave it, verbal_runner)."""
    whisper, triage = models[1], models[2]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = [time.perf_counter()]

    def lap(stage):                                    # TIMINGS: audio / process take / <stage>
        if _timings is not None:
            _timings.gpu_sync()
            now = time.perf_counter()
            _timings.add("audio", "process take", now - t[0], model=stage)
            t[0] = now

    peak = float(x.abs().max())
    detector = rode.vad()
    speech = detector.speech_seconds(x) if detector is not None else None
    lap("RØDE: Silero VAD")
    if speech is not None and speech < rode.MIN_SPEECH_S:
        text = ""
        result = {"verbal_alertness": ABSENT, "injury_regions": NOT_ASSESSED, "injury_types": NOT_ASSESSED,
                  "reason": f"no speech detected ({speech:.2f} s, under {rode.MIN_SPEECH_S:g} s)"}
        print(f"[audio] RØDE mic: no speech ({speech:.1f} s) -> nothing to transcribe (ABSENT/NOT TESTABLE)", flush=True)
    else:
        print(f"[audio] RØDE mic: " + (f"{speech:.1f} s of speech" if speech is not None else "no speech detector")
              + "  ·  one mic: no beamforming, no direction gate", flush=True)
        text = rode.transcribe(whisper, x)
        lap(f"RØDE: Whisper {WHISPER}")
        print(f"    {text}")
        result = triage.predict(text)
        if not text:
            result["reason"] = "speech detected but Whisper kept no words"
    (out_dir / "transcript.txt").write_text(text + "\n")
    (out_dir / "triage.json").write_text(json.dumps(result) + "\n")
    (out_dir / "take.json").write_text(json.dumps({
        "mic": rode.NAME, "sample_rate": mic_sr, "seconds": round(len(x) / SR, 2),
        "peak_dbfs": round(20 * math.log10(peak + 1e-12), 1), "speech_s": speech,
        "whisper": WHISPER}, indent=1) + "\n")
    return result, text
