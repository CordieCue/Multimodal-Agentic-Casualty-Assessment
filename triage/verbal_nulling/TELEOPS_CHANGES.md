# triage/verbal_nulling: the audioNulling chain in teleops (2026-10-23)

The audio team's Gate 3 pipeline as it runs on this rover in `~/audioNulling` (development copy:
`~/S2T2T/FINAL_PIPE_G3_NULLING` on the DGX), behind the interface `triage/verbal_runner.py` uses.
`triage/config.yaml` `verbal.dir: verbal_nulling` selects it; `verbal` / `verbal_gated` are untouched and one line
away. The whole chain stage by stage: `PIPELINE.md`; the audio team's own notes: `README_audioNulling.md`.

```
take (Pico, 8 ch) -> WPE -> Nemotron diarization -> each speaker's direction (SRP-PHAT, whole sphere) + the
direction-only source tracker -> main-speaker gate (+-12 deg of the target's azimuth) -> GSC mask -> MVDR with a null
on the off-window talkers -> SepFormer -> MVDR -> diarization again on the beam (rescue, muting) -> the other
speakers' solo stretches muted -> 100 Hz high-pass + de-esser -> Whisper small.en LoRA v12 (primed with the triage
question) -> LFM2.5-350M triage
```

## Files
| File | From | What |
|---|---|---|
| `pipeline.py` | `~/audioNulling/audioPipe.py`, unchanged (renamed: teleops' adapter is `audioPipe.py`) | the chain: `enhance`, `polish`, `save_wav`, `speaker_table` |
| `audio_io.py`, `config.py`, `diarize.py`, `doa.py`, `doa_tracks.py`, `face_target.py`, `gsc.py`, `mic_array.py`, `mvdr.py`, `postprocess.py`, `sepformer.py`, `wpe.py` | `~/audioNulling`, unchanged | the chain's modules (`face_target` only for `ray()`: the camera is never opened from here) |
| `pico_driver.py`, `lfm_infer.py`, `audio_player.py`, `flag_manager.py`, `tts_generator.py`, `mic8.py`, `prompt_ambulatory.*` | `triage/verbal_gated`, unchanged | teleops' Pico driver (CANCEL), teleops' LFM triage (step 2 always, `.trace`, TIMINGS), the spoken prompt |
| `audioPipe.py` | new (teleops) | the adapter: `_load_models`, `process_take`, `speak_prompt`, `PROMPT_*`, `TAKES_FACE` |
| `transcribe.py` | new (teleops) | Whisper in PyTorch with the audioNulling interface (`Whisper(name, initial_prompt)`) and teleops' decoding (temperature 0, beam 5, compression-ratio filter) |
| `pylibs/`, `wheels/` | new | librosa 0.11.0 + audioread, soxr, lazy_loader, decorator, msgpack, pooch, platformdirs (cp310 aarch64 wheels): the diarizer's feature extractor needs `librosa.filters.mel` and the image has no librosa. Put LAST on `sys.path` by `audioPipe.py` (as `ocular/pylibs`); the image is unchanged. Reinstall: `./humble.sh run -m pip install --no-index --no-deps --target triage/verbal_nulling/pylibs triage/verbal_nulling/wheels/*.whl` |
| `pretrained_models/` | HARD LINKS to `~/audioFinal/pretrained_models` (no extra disk) | `sepformer-wham16k-enhancement/`, `nemotron-3-diarization/`, `lfm2.5-350m-triage/` (same md5 as verbal_gated's), `whisper/small.en-lora-v12.pt`, `whisper/base.en.pt` |
| `smoke_test.py`, `teleops_check.py`, `test_take/` | new | checks inside the container (below); `test_take/recording.wav` = rover take 20261023-023319 (hard link) |

Not taken: TensorRT (`engines.py`): the container has no TensorRT (Python 3.10, see verbal_gated's notes), so
SepFormer and Whisper run in PyTorch here. `--locate`: teleops owns the camera; the face comes from its own face check.

## How teleops calls it
- `verbal_runner.Verbal` builds it once (`_load_models()` -> SepFormer, Whisper, LFM triage, Nemotron diarizer) and
  keeps it for the whole run; the warm process (`./rover.sh load`) keeps it across runs: its cache key is the
  folder name, so after switching `verbal.dir` in a warm process that already loaded another chain, unload first.
- Per take `process_take(x, sr, channels, ref, out_dir, models, face_xy=...)`: every stage wav, `gate.json`,
  `speakers.txt` (the full speaker table), `transcript.txt`, `triage.json` in `attempt_<n>/`; one console line
  `[audio] Direction gate: OPEN / UNCERTAIN / CLOSED ...`. Closed: transcript "", ABSENT/NOT TESTABLE + `reason`.
- **Steering** (`verbal.steer: face`, the default): the face check's pixel (YOLO11m-pose, before the take, in the
  upright 1080x1920 camera frame) -> `face_target.ray` (the FCB's 1x-zoom intrinsics, the lens at the array's centre)
  -> 2 m along it: the beams AND the gate's window look there. No face: straight ahead at 2 m. `steer: ahead`:
  always straight ahead.

## Changed in teleops (backup: `~/teleops_backup_20261023_verbal_nulling.tgz`)
1. `triage/config.yaml`: `verbal.dir: verbal_nulling`; new `verbal.steer: face`; `verbal.ignore: [2]` (the array was
   rewired 2026-10-23: the dead capsule is Mic 3, index 2; it was `[6]`, which now would drop a live mic).
2. `triage/verbal_runner.py`: `_process(..., face=)` passes the take's face pixel as `face_xy` when the chain has
   `TAKES_FACE` and `steer` is `face` (other chains: called exactly as before).
3. `loader.py`: `AUDIO_NULLING` (the four models) for `verbal_dir() == "verbal_nulling"`.
4. `utils-audio_thread.py`: `check_weights` for verbal_nulling (+ the diarizer, small.en, `pylibs/librosa`).

## Checked on the rover (2026-10-23, in teleops_humble, the GPU)
- `./humble.sh run triage/verbal_nulling/smoke_test.py triage/verbal_nulling/test_take/recording.wav`: models 6.5 s;
  a 10 s take 23 s (first) / 18 s; GPU memory 2.5 GB held, 3.8 GB peak; the transcript the same as the TensorRT run
  in `~/audioNulling` ("My leg is hurt it's bleeding my back is hurt it's bleeding my hand is cut off it's gone"), the
  talker at -62 deg nulled.
- `./humble.sh run triage/verbal_nulling/teleops_check.py --face 540 700`: the weight check, the preload, and a take
  through `Verbal.open/take/close` (test mode: no speaker, no Pico), without a face (window +0.0) and with one
  (window -1.1, elevation +7.5): both NORMAL, the same transcript.
- Not checked yet: a live casualty through `./Teleops.sh` (speaker, Pico, camera, motor and trauma together).

## Later on 2026-10-23: the take's own frame, the marked frames, the mics' mirror
- **Own frame.** `verbal_runner` grabs the newest frame of teleops' shared camera as each take's recording starts
  (`utils-audio_thread.TriageRunner.frame_now`, passed as `frame_fn`; in a thread, so the Pico is never delayed) and
  hands it to `process_take(frame=...)`. The chain runs its own YOLO11m-pose on it (`face_target.FaceFinder`, loaded
  once in `_load_models`; weights `pretrained_models/yolo11m-pose.pt`, a hard link), picks the casualty by
  face_target's score and steers at the face with the frame's real size. Saved per take: `frame.jpg`, `face.jpg`
  (every person, the casualty green, the face marked), `face.json`; `gate.json` -> `located`. No person in it:
  teleops' face check pixel (mapped with the frame's real size), else straight ahead. Console:
  `[audio] Own frame: casualty face at pixel ... -> azimuth ..., elevation ...`.
- **The mics' mirror** (`triage/config.yaml` `verbal.mics: {mirror: true}`; read every take; `flip` / `yflip` too).
  Since the rewire of 2026-10-23 the array's left and right are swapped against `mic_array.py`: on every take since
  then the camera and the mics put the casualty on opposite sides at the same elevation (camera / mics azimuth:
  -8.8 / +9.0, -9.1 / +8.2, +4.7 / -4.2, -9.7 / +9.2, -9.8 / +9.2, and ~/audioNulling 003851 -2.5 / +4.2), so a
  casualty 10 deg off the centre landed ~19 deg from the face-steered window: gate closed, their speech muted;
  at 5 deg the gap was ~9 deg and they stayed in. With x negated the two agree within 2 deg on all six. The
  camera is the reference: its pixel -> direction mapping matched the LiDAR's calibrated answers, and the mics'
  left/right were checked correct with a talker at a known side on 2026-10-22, before the rewire. Wired back as in
  the table: `mics: {}`. On an orientation change the SRP-PHAT grid cache (`doa._grid`) is rebuilt.
- Changed again in teleops (backup `~/teleops_backup_20261023b_verbal_nulling.tgz`): `verbal_runner.py`
  (`frame_fn`, `_grab_frame`, `_frame_of`, `frame=` to the chain), `utils-audio_thread.py` (`frame_now`, `frame_fn=`
  in `audio_start` / `verbal_open`, `yolo11m-pose.pt` in `check_weights`), `loader.py` (YOLO11m-pose (audio)),
  `triage/config.yaml` (`verbal.mics`).
- Checked on the DGX (the same adapter and chain, PyTorch, a stored rover take): as wired +3.2 deg, with the mirror
  -3.2 deg (the interferer -61.8 -> +61.8); with a frame, frame.jpg / face.jpg / face.json written and the window
  at the face. Not run on the rover itself (the warm process holds the memory); the warm process reloads the models
  at the next run because the code changed.

## 2026-10-23 noon: Whisper large-v3-turbo fine-tune
- `transcribe.WHISPER` = `large-v3-turbo-ft-v15` (`pretrained_models/whisper/large-v3-turbo-ft-v15.pt`, 1.6 GB, md5
  0c911e3f...): Whisper large-v3-turbo, LoRA fine-tuned on the array's takes + LibriSpeech in war noise
  (Pipeline/whisper_ft run v15, best on the 10 held-out takes). Multilingual: `language="en"` is set; fp16 weights
  on CUDA (`HALF`, LayerNorms fp32): 1.6 GB held instead of 3.3 GB, same transcripts. Back: `WHISPER = "small.en-lora-v12"`.
- `loader.py` / `utils-audio_thread.py check_weights`: the Whisper file name (backup `~/teleops_backup_20261023d_whisper_turbo.tgz`).
- On the DGX, the 10 held-out takes with the triage question as prompt, beam 5 (teleops' decoding): small.en v12 8.3 %,
  turbo FT 6.2 % WER; LibriSpeech in war noise (50 held-out clips): 7.1 % -> 4.3 %.
- On the rover (teleops container, recorded takes): models 14 s to load (6.5 s before), 18 s per 10 s take (same),
  3.2 GB GPU held / 5.0 GB peak (2.5 / 3.8 before); the five 2026-10-23 teleops takes give the same words as small.en.

## 2026-10-24: the RØDE fallback microphone (no Pico 8-mic array on USB)
The audio team's `~/S2T2T/fallback_pipeline` (DGX; one RØDE VideoMic GO II on USB-C, no array) folded into this
chain, behind the same interface. **Before every take** (`verbal_runner.Verbal._mic`, `rode.choose()`):

| on USB | the take |
|---|---|
| the Pico 8-mic array (vendor 2e8a), with or without the RØDE | the array and the whole nulling chain, as before |
| only the RØDE (found by name in `arecord -l`: "videomic" / "rode") | the RØDE: `arecord` 10 s, 48 kHz 24-bit mono (stoppable like the Pico's take 2) -> 16 kHz -> Silero VAD (under 0.2 s of speech: ABSENT/NOT TESTABLE, Whisper skipped) -> this chain's Whisper (the same large-v3-turbo-ft-v15 primed with the question, + one retry without the prompt when the compression filter drops a segment) -> the same LFM triage (`audioPipe.process_rode_take`) |
| neither | **SERIOUS ERROR: no microphone** - the take is not recorded (red line); at the run's start `checks.check_audio` STOPs the run |

Console: `[audio] Microphone: the Pico 8-mic array` / `!! Microphone: RØDE VideoMic GO II - the FALLBACK ...` (yellow)
when it is new or changes; per RØDE take `[audio] RØDE mic: 7.4 s of speech · one mic: no beamforming, no direction
gate` (or `no speech ... ABSENT`). Per take in `attempt_<n>/`: `recording.wav` (as the mic gave it), `transcript.txt`,
`triage.json`, `take.json` (mic, level, speech seconds); the run folder's `NN_<casualty>_audio_take<n>.wav` is the
same recording. No extra model memory: Whisper and the LFM are the chain's own; only `pretrained_models/silero_vad.jit`
(2.2 MB, md5 cbd961c3..., from the fallback folder) is new (missing: every RØDE take goes to Whisper, said once).
Test mode: a MONO wav given as a take (`--verbal-wav`) is a RØDE take. `python3 rode.py`: the cards and what the next
take would use. `humble.sh` never picks a RØDE (USB vendor 19f7) as the speaker card.

Changed (backup `~/teleops_backup_20261024b_rode.tgz`): `rode.py` (new), `audioPipe.py` (`import rode`,
`process_rode_take`), `triage/verbal_runner.py` (`_mic`, the RØDE recording, mono takes -> `process_rode_take`,
SERIOUS ERROR shown as itself), `checks.py` (`rode_present`, `check_audio`), `humble.sh` (`speaker_env`).
Checked on the rover in teleops_humble (2026-10-24, `data/rode_test/test_rode.py`, the live models, no mic plugged
in): no mic -> SERIOUS ERROR (per take and at the start); a RØDE-like take (mic 0 of `test_take`, 48 kHz, -31 dBFS)
-> the RØDE path, 7.4 s of speech, NORMAL with the injuries, 12 s; a silent one -> ABSENT (no speech), Whisper
skipped; the array's 8-ch take -> the whole chain as before. Not checked: a real GO II through `arecord`.

## 2026-10-24: the 20.8 cm mic array
- `mic_array.py` has two geometries (`ARRAYS`): `ring21`, the new 20.8 cm ring (radius 10.4 cm; Mics 1, 3, 5, 7 and 8 4 cm
  forward, Mics 2, 4, 6 at 0 - the user's coordinates, Mic 8 as given), the default (`DEFAULT_ARRAY`); `ring18`, the
  first array, for replaying its takes. `use_array()` switches in place and clears SRP-PHAT's grid cache.
- `triage/config.yaml`: `verbal.mics: {array: ring21, mirror: true}` (the wiring is yesterday's, the user) and
  `verbal.ignore: [6]` (Mic 7 dead / missing on the new array). The adapter reads `verbal.mics.array` every take.
- `pipeline.py` (= ~/audioNulling/audioPipe.py): `--array ring21|ring18`, recorded in gate.json; `doa_tracks.py --array`.
- The RØDE fallback code another session added on 2026-10-24 (`rode.py`, `process_rode_take`) is untouched.
- Checked on the DGX: simulated plane waves on the new geometry come back exactly (az/el within 0.1 deg); with the old
  18 cm table they come back up to 17 deg off in azimuth and 8 deg in elevation; the first array's takes reproduce the
  previous evaluation (10 of 10 same verdicts and transcripts). On the rover: Python 3.10 parses everything.
  Not yet run live (no Pico / camera connected at the time). Backup: `~/ring21_backup_20261024.tgz`.

## 2026-10-24 (later): mirror off
- The user rewired the 20.8 cm array to match the table (Pico GP2..GP9 = Mics 1..8; from the front, clockwise from 3 o'clock).
  `triage/config.yaml` `verbal.mics: {array: ring21}` (no mirror); `pipeline.py` `MIRROR = False` (`--mirror` only for takes of
  2026-10-23). Backup `~/nomirror_backup_20261024.tgz`. To confirm on the first live take: the camera's and the mics'
  azimuth and elevation of the casualty agree in sign.

## 2026-10-24 (later): Whisper's retry when the compression filter empties a take
`transcribe.Whisper.__call__`: when a segment is dropped (compression ratio > 2.4: the decoder looped), the take is
decoded again - greedy with the same prompt, then without the prompt - and the pass that kept the most text wins (it
stops at the first pass that drops nothing; temperature 0 throughout, so still deterministic). Found: `test_take` on
the 20.8 cm array came out "" -> ABSENT while the casualty talks - beam 5 + the prompt looped "My leg is hurt" x n
(ratio 5.15); greedy + the prompt kept "My leg is hurt, my leg is hurt, my leg is hurt, my hand is cut off, it's gone"
(1.51); no prompt looped too (26.9). The Pipeline session measured the greedy retry on the 55 beamformed takes (empty
while talking 1 -> 0, WER 9.9 -> 9.6 %), the fallback session the no-prompt one on raw single-mic takes (3 -> 1).
`rode.transcribe` now just calls it (the RØDE and the array share the retries). Backup
`~/teleops_backup_20261024i_whisper_retry.tgz`.

## 2026-10-24 (smoke runs): dead mic 2, the camera's new mount
- Mic check after the user's rewiring: channel 2 (Mic 3) stuck at 0, the other seven live -> `verbal.ignore: [2]`
  (the user confirmed); `~/audioNulling` commands `--ignore 2`.
- The camera is mounted upright now: its raw 1920 x 1080 frame is the upright picture. `face_target.py`
  `CAMERA_ROTATE` and `UPRIGHT` "cw90" -> "none" (its `--selftest` keeps "cw90": the LiDAR calibration frames were the
  old mount's). Smoke take 040724: with the old rotation the camera put the face at +2.3/+5.7 deg, the mics the voice at
  -8.2/-1.5 deg; with "none" the face is at -5.7/+2.3 (-6.8/+2.5 found by YOLO on the upright frame) - the new geometry
  and no mirror agree with the camera.
- TELEOPS' OWN FRAMES ARE SIDEWAYS: `frame_sources.CAMERA_ROTATE = "ccw90"` (old mount) turns the now-upright raw frame
  90 deg (camfeed 04:08 that day: 1080 x 1920, floor on the right). Not changed (teleops' file; it feeds motor, trauma,
  ocular); the fix is `CAMERA_ROTATE = "none"`. Until then the adapter's new guard (`_upright`) refuses a sideways
  frame and steers straight ahead ("camera frame sideways"); `FACE_FRAME_WH` is landscape (1920, 1080).
- Teleops container replay of take 040724 (`replay_check.py`): upright frame -> own-frame face -6.8/+2.5, voice -8.2,
  gate OPEN (main); sideways teleops frame -> guard, straight ahead, gate OPEN. Backup `~/mount_backup_20261024.tgz`.
