# FINAL_PIPE_G3_NULLING

A copy of `FINAL_PIPE_G3_VISIONARY` (the Gate 3 pipeline deployed on rover1 as `~/audioFinal`)
with two changes to the audio and the camera/LiDAR fusion taken out:

1. **A null on the speakers outside the window.** Both RTF-MVDRs add the interferers'
   covariance to their noise covariance (`mvdr.py`, `INTERFERER_WEIGHT`), taken over the
   frames where only speakers outside the ±12° window (plus its 3° edge) talk, so the
   beam spends one of its free degrees of freedom on a null toward them instead of
   leaving them to whatever `1 - mask` happens to hold. The target's own covariance is
   taken over the in-window speakers' frames only, so an interferer's frames cannot pull
   the target RTF their way. Fewer than `MIN_INTERFERER_FRAMES` (0.2 s) of such frames:
   no null. `gate.json` records `interferers`, `interferer_s` and `interferer_null`; the
   speaker table marks the nulled speakers.
2. **SNR-weighted SRP-PHAT.** Each cell of a speaker's frames is weighted by a Wiener
   gain, `1 - noise floor / power`, with the floor per bin from the speech-free frames
   (`doa.speech_weights`), and each bin votes in proportion to the speech it carried.
   Bins that noise or reverberation dominate stop setting the direction. `SNR_WEIGHT`
   in `doa.py` switches it off (plain PHAT, as before); `speaker_directions(..., weights=)`
   takes another (F, T) mask, e.g. SepFormer's. The plain estimate is still computed
   (`azimuth_plain`, `elevation_plain`, `confidence_plain` in `gate.json`): when the two
   disagree by more than `DISPUTE_DEG` (10°) the direction is `disputed`, and a disputed
   speaker counts as in the window when either estimate is, so the gate never closes on
   the weighted estimate alone (it says `uncertain` and transcribes, flagged).

No LiDAR. The target is straight ahead at 2 m (`DEFAULT_TARGET`) unless `--target X Y Z`
says otherwise, or `--locate` finds the casualty's face with the camera alone (below).
`--flip` / `--mirror` (the array mounted upside down / mirrored) are kept.
`.venv` and `pretrained_models` are symlinks into `FINAL_PIPE_G3_VISIONARY`, which is
untouched. `evaluate.py` runs either folder's pipeline over the recorded takes
(gate verdicts and WER); see its docstring.

# The pipeline

The final pipeline (WPE → GSC → MVDR → SepFormer → RTF-MVDR → polish → Whisper →
LFM), behind a main-speaker gate built on diarization and direction of arrival.
If no diarized speaker is within ±12° of the target's azimuth, the take's
transcript is `""`, and the triage is what an empty response gets:
ABSENT/NOT TESTABLE. When there is one, the stretches where only other speakers
talk are muted before Whisper.

```
recording.wav ─► WPE ─► diarization ─► direction per speaker ─► main speaker? ─┬─ yes ─► GSC ─► MVDR ─► SepFormer ─► MVDR
                                                                                │         ─► mute other speakers ─► high-pass + de-esser ─► Whisper ─► LFM
                                                                                └─ no ──► transcript "" , triage ABSENT/NOT TESTABLE
```

Everything it imports is in this folder, and the weights are in `pretrained_models/`
(SepFormer, the LoRA fine-tuned Whisper small.en, and the LFM2.5-350M triage model). It
downloads nothing.

## Run

```bash
cd /home/uas/S2T2T/FINAL_PIPE_G3_VISIONARY
.venv/bin/python audioPipe.py --audio ../Pipeline/runs/<take>/recording.wav --ignore 2 --target 0.3 0.1 2.2
.venv/bin/python audioPipe.py --audio ../Pipeline/runs/<take>/recording.wav --ignore 2     # no target: straight ahead, 2 m
.venv/bin/python audioPipe.py --sec 10 --ignore 2 --target 0.3 0.1 2.2   # record from the Pico (needs pyserial)
.venv/bin/python audioPipe.py --audio x.wav --ignore 2 --whisper base.en     # another Whisper checkpoint (here the stock model)
.venv/bin/python audioPipe.py --flip --sec 10 --ignore 2   # the mic array mounted upside down
.venv/bin/python audioPipe.py --locate --sec 10 --ignore 2 # the target from the camera: the casualty's face
```

Every run prints the speakers it found as a table (speech time, azimuth, elevation,
confidence, and each one's role: main speaker, in the window, interferer nulled or not,
outside the window, plus a closing line with what was nulled and muted) and saves it as
`speakers.txt`.

`--target X Y Z` is the casualty's face in metres, in the array's frame, with the
origin at the centre of the mic ring, x to the right, y up and z forward. Without it
the pipeline looks straight ahead at 2 m (`DEFAULT_TARGET`), which is this copy's
default: nothing here asks the camera or the LiDAR.
The example is a face 0.3 m right, 0.1 m up and 2.2 m ahead. Nothing is fixed to
straight ahead: the gate's ±12° azimuth window is centred on the target's azimuth
(elevation is not tested), and GSC and both MVDRs start from the steering vector
toward the target. `gate.json` records the target used and its azimuth and elevation.
`--keep-other-speakers` leaves the other speakers' stretches in the audio.
`--mirror` says the mic array is mounted left-right mirrored (x negated), `--yflip` that its
top and bottom are swapped while left/right are right (y negated). Which applies is told by a
talker at a known angle, and the camera settles the elevation sign: with `--locate` the
camera's elevation of the face and the mics' elevation of the voice must agree in sign.
On 2026-10-22 night they did not (camera +18.9°, mics −19.2° on take 193217) and the beam was
steered 38° wrong in elevation, which turned one transcript into a single word; `--yflip`
fixed it (mics +19.2°, transcript complete). `--flip` says the mic array is mounted upside
down (turned 180 deg about its forward axis):
`mic_array.flip_array` negates the mics' x and y, so the speakers' directions and the steering
are in the upright frame of the camera and the target. Without it the audio side is the camera's
mirror image: on 2026-10-22 a casualty the camera placed at -12.8 deg came out at +13.2 deg from
the mics and fell outside the window. `gate.json` records `array_flipped`.

`.venv` is an overlay on miniconda base, with `openai-whisper` and `nara-wpe` added.
Options are as in the final pipeline: `--out`, `--gain` and `--no-stt`. Pass
`--ignore 2`: on the 20.8 cm array (since 2026-10-24) the dead capsule is channel 2 (Mic 3, bottom; the mic check
after the user's rewiring that day: channel 2 stuck at 0, the other seven live). History: on the first array it was
channel 6 up to 2026-10-23, then channel 2 after that day's rewire; the takes under `../Pipeline/runs/` (first array)
keep `--ignore 6`. `--ignore` is the 0-based WAV channel, Mic N is channel N-1. A mic stuck at exactly 0 is dropped automatically either way; only pass the flag
when it is noisy or clipping, or to be explicit.

## The 20.8 cm array (2026-10-24)

The rover got a new, bigger ring: radius 10.4 cm (20.8 cm across, the first was 18 cm), the axis mics (Mics 1, 3,
5, 7) 4 cm in front of the diagonals (Mics 2, 4, 6), Mic 8 also 4 cm forward as the user gave it. It is
`mic_array.ARRAYS["ring21"]` and the default (`mic_array.ARRAY`); the first array is `ring18`. Takes recorded with
the first array must be replayed with `--array ring18` (and `--mirror` for the takes of 2026-10-23); `evaluate.py`
defaults to `ring18` because every take under `../Pipeline/runs/` is one. The user then wired the new array to match
the table (Pico GP2..GP9 = Mics 1..8, see PIPELINE.md), so the mirror is OFF (`MIRROR = False`; teleops
`verbal.mics: {array: ring21}`); Mic 3 (channel 2) is the dead one: `--ignore 2`. Check on the first
live `--locate` take that the camera's and the mics' azimuth and elevation of the casualty agree in sign.

## 2026-10-23 only: the array mirrored (`--mirror` for that day's takes)

After the rewire of 2026-10-23 the array's left and right are swapped against `mic_array.MICS`. On every take
since, the camera and the mics put the casualty on opposite sides at the same elevation (camera / mics azimuth:
−8.8 / +9.0, −9.1 / +8.2, +4.7 / −4.2, −9.7 / +9.2, −9.8 / +9.2, −2.5 / +4.2); with the mics' x negated they agree
within 2° on all six. With the window steered at the camera's face, a casualty about 10° off the centre landed about
19° away from it: the gate closed and their speech was muted; at about 5° the gap was 9° and they passed. So
`--mirror` is now ON by default (`MIRROR` in `audioPipe.py`); pass `--no-mirror` for takes recorded before
2026-10-23 (everything under `../Pipeline/runs/` and the 2026-10-22 rover takes). `evaluate.py` calls `enhance()`
directly and is not affected. In teleops the same correction is `triage/config.yaml` `verbal.mics: {mirror: true}`.

## ONNX versions of SepFormer and Whisper

`export_onnx.py` writes both neural models to `pretrained_models/onnx/` as float32
ONNX graphs with dynamic batch and length, and checks them against the PyTorch models:

```bash
.venv/bin/python export_onnx.py                                    # export both, check on a synthetic signal
.venv/bin/python export_onnx.py --take runs/<take>                 # also compare on a real take
.venv/bin/python export_onnx.py --only whisper --no-export --take runs/<take>   # compare only
```

```
sepformer-wham16k-enhancement.onnx      mix (B, L) peak-normalised -> enhanced (B, L); encoder, mask net and decoder
whisper-base.en-lora-ft-encoder.onnx    mel (B, 80, 3000) -> audio_features (B, 1500, 512), cross_k, cross_v (6, B, 1500, 512)
whisper-base.en-lora-ft-decoder.onnx    tokens (B, T), cross_k, cross_v, self_k, self_v (6, B, P, 512)
                                        -> logits (B, T, 51864), self_k_out, self_v_out (6, B, P+T, 512)
```

The Whisper decoder keeps a growing self-attention KV cache (`P` tokens so far, 0 on
the first step) and takes the cross-attention keys/values from the encoder graph, so
they are computed once per 30 s window.  Whisper's own decoding loop (greedy with
temperature fallback, timestamp rules, token suppression) runs on top of the graphs.

`sepformer_onnx.Sepformer` and `whisper_onnx.Whisper` have the same interface as
`sepformer.Sepformer` and `transcribe.Whisper`; swap the imports in `audioPipe.py`
to run the pipeline on onnxruntime.  Checked on a 10 s take: the SepFormer graph
matches PyTorch (fp32, CPU) to 103 dB SNR and the Whisper encoder/decoder to
109/115 dB, with the same transcript as the pipeline.  SepFormer's global GroupNorm
layers are exported as staged reductions because onnxruntime's InstanceNormalization
kernel loses precision over a whole take (35 dB at 10 s without it).

The `onnxruntime` in `.venv` is the CPU build; install `onnxruntime-gpu` for the
CUDA provider, which the wrappers pick up automatically when present.

## TensorRT on the Jetson Orin NX

`audioPipe.py` loads SepFormer and Whisper as the TensorRT engines that
`convert_torch2trt.py` builds into `pretrained_models/trt/` (`engines.py`), and falls
back to the PyTorch models (`sepformer.py`, `transcribe.py`) when TensorRT or the
engines are missing, as on this machine. Whisper is primed with the casualty
question; `--whisper NAME` picks the checkpoint (default `small.en-lora-v12` since 2026-10-23: the LoRA
fine-tune of small.en, eval WER 7.3 % vs 15 % for stock base.en on 10 held-out takes; `base.en` is
the stock model, `base.en-lora-v9ep7_merged` the older base.en fine-tune; on the rover each name is a
TensorRT engine pair built by `convert_torch2trt.py`, elsewhere a `.pt` in `pretrained_models/whisper/`).
Evaluation numbers in `eval/` from before 2026-10-23 were made with stock `base.en`. The deployed
copy with the diarization gate is `rover1@192.168.1.133:~/audioFinal` (JetPack 7.2,
TensorRT 10.16, Python 3.12); the older `~/Audio` there still runs the Capon gate.

The notes below are from the earlier ONNX-graph route (`trt_runtime.py`,
`sepformer_trt.py`, `whisper_trt.py`), which the pipeline no longer imports:

```
trt_runtime.py     builds engines from pretrained_models/onnx/ into pretrained_models/trt/ (python trt_runtime.py)
                   and runs them (TrtSession, an onnxruntime-style run(None, feeds))
sepformer_trt.py   Sepformer with sepformer.Sepformer's interface; fp16 with fp32 statistics, takes of 1-20 s
whisper_trt.py     Whisper with transcribe.Whisper's interface; fp16 encoder and decoder, whisper's own decoding loop
check_trt.py       acceptance test on a take: PyTorch vs onnxruntime vs TensorRT, accuracy and timing
```

`audioPipe.py` (here) and `pipeline.py` (Jetson) import the TensorRT wrappers and fall
back to the PyTorch models when TensorRT is not installed or `PIPELINE_NO_TRT=1` is set.
This machine's Python 3.14 has no TensorRT bindings, so here the fallback runs; engines
are built on the device that runs them (`python trt_runtime.py`, in a process of its
own so the build has the GPU memory). Install on the Jetson: a venv with
`--system-site-packages` (for JetPack's `tensorrt`), the pins in its `requirements.txt`,
and `coverage>=7.6` (numba, pulled in by whisper, breaks on the system's old one).

Measured on the Orin NX with `check_trt.py test_take` (a 10 s take; PyTorch is the
pipeline's previous backend, fp32 SepFormer and fp16 Whisper on CUDA):

| model | PyTorch (CUDA) | TensorRT | accuracy vs fp32 ONNX graph |
|---|---|---|---|
| SepFormer, 10 s take | 4153 ms | 582 ms (fp16, fp32 statistics) | 47 dB SNR; 53-55 dB at 1, 4 and 20 s |
| Whisper, 10 s take | 527 ms | 321 ms (fp16) | encoder 49 dB, logits 45 dB, same transcript |

Engine builds on the Orin took 443 s (SepFormer) and 99 + 67 s (Whisper). TensorRT
would not build an fp32 SepFormer engine there: it fuses the whole transformer into
one block that asks for 6.5 GB of scratch at the 20 s maximum; pinning the
normalisation statistics to fp32 (`stats_fp32`) splits that block, and the result is
7x faster than PyTorch with ordinary fp16 noise (47 dB) rather than the systematic
drift the plain InstanceNormalization export had.

End to end on the same take (`pipeline.py`, TensorRT against `PIPELINE_NO_TRT=1`): the
same transcript and triage; `4_sepformer.wav` agrees to 47 dB and `output.wav` to 33 dB
(the mask-steered final MVDR amplifies the fp16 difference). `run_pipeline` takes
13.4 s instead of 18.0 s, with the model stages going from 7.6 s (SepFormer 4.5 s +
0.7 s load, Whisper 1.3 s + 1.1 s load) to 2.8 s (0.8 + 0.7, 1.05 + 0.25). What is
left is outside the two models: 10.7 s of imports before the run, 5.2 s of WPE on the
CPU and 3.9 s of LFM load and triage.

## The gate (`diarize.py`, `doa.py`)

The same main-speaker logic as `Pipeline/tests/final` (the Gate 2 R&D pipeline),
with the window centred on the target instead of straight ahead.

1. **Diarization.** NVIDIA Nemotron 3 Diarization runs on the dereverberated
   reference mic: how many speakers there are (those with at least 1 s of speech)
   and who speaks when.
2. **Direction per speaker.** SRP-PHAT on the dereverberated mics over the frames
   only that speaker talks in. The pair cross-spectra are averaged first, each
   cell weighted by its speech-to-noise ratio, the average of the speech-free
   frames is subtracted (a steady noise source then cannot set the direction),
   and the result is whitened and steered over the whole sphere every 2°,
   refined to 0.25°, each bin voting with the speech it carried. The ring's 2 cm
   front/back stagger is what tells a talker behind the array from one in front
   (a talker behind-left came out at +130° with 0.48 against 0.26 for the best front
   direction; a front talker 0.76 against 0.34), so somebody behind the array lands
   outside every front window instead of being folded onto it. Azimuth is degrees right of
   straight ahead, elevation degrees above it.
3. **The window.** The main speaker is the diarized speaker within **±12° of the
   target's azimuth** (`mic_array.direction`) with the most speech. **Elevation is
   not tested**: a casualty lying below the array or standing over it is still in
   front. The verdict is `main`, `none` (nobody within the window), or `uncertain`
   (the best candidate is within 3° of the window's edge, or weakly located).
4. **Decision.** `none` means nothing is transcribed: empty transcript,
   `ABSENT/NOT TESTABLE` with a `reason`; the audio stages are still computed and
   saved. `uncertain` is transcribed, and the triage carries an `uncertain` note.
5. **Nulling.** Every speaker outside the window and its edge is an interferer, and so
   is every tracked source (`doa_tracks.py`, next section) outside the window and at
   least 30° off the look direction: the frames where only they are heard give a
   covariance that both MVDRs add to their noise, so the beam nulls them (`mvdr.py`),
   and the target's statistics come from the in-window frames only. Overlapped
   stretches are where this matters; the muting below cannot help there.
6. **Second diarization**, on the final MVDR output, where the casualty is dominant
   and the interferers are already down (`gate.json` → `beam`). Its speakers get
   directions from the WPE channels like the first pass, but over the frames the
   beam finds loud and with the beam's speech-to-noise weights (`doa.beam_directions`),
   so a talker the beam has suppressed cannot set them. A speaker found here and
   located clearly in the window (within `FRONT_DEG`, not on the edge band) reopens
   a gate the first pass closed, as `uncertain`
   (`rescued: true`), so a quiet casualty is not lost; and it is this pass, not the
   first, that decides the muting, so a split or phantom speaker of the first pass
   (the kind that lands at ±90°) no longer removes the casualty's own words.
7. **Muting.** The stretches where only speakers located outside the window talk,
   by the first pass or the second, are silenced in the final audio (20 ms fades)
   before Whisper, except wherever either pass hears an in-window speaker: that is
   the casualty, whatever the other pass called it. (An interferer the null has
   attenuated can be too quiet for the second diarization yet loud enough for
   Whisper, which is why the first pass's stretches still count.) `gate.json`
   records the seconds muted.

The tunables are at the top of `doa.py`: `FRONT_DEG`, `EDGE_DEG`, `MIN_CONFIDENCE`,
`BAND`, `SNR_WEIGHT`; `INTERFERER_WEIGHT` and `MIN_INTERFERER_FRAMES` in `mvdr.py`;
and `MIN_SPEAKER_S` in `diarize.py`. The old Capon loudness gate is still in
`srp_gate.py` (and `check_noise.py` tests it) but the pipeline no longer calls it.
The diarizer needs `transformers >= 5.18` and `librosa`; its weights are in
`pretrained_models/nemotron-3-diarization/`.

## The target from the camera alone (`face_target.py`)

`--locate` (or `face_target.py` on its own) finds the casualty's face right before the take
and steers at it. No LiDAR: the lens sits at the array's centre, so a pixel's ray from the
camera is the array's ray, and the pipeline only needs a direction (the window is azimuth
only and the steering hardly changes beyond 1 m), so the target is put 2 m along it.

```
FCB frame (upright 1080x1920) -> YOLO11m-pose -> every person in view
  -> the casualty: the person nearest the camera and near the picture's centre, by
     score = 2 x box bottom (share of the frame height) + box width (share of the frame width)
     - distance of the face (else the box centre) from the picture's centre (share of the
     half-diagonal). Where the feet are says how near a person is whatever their posture
     (lower in the picture = nearer); box height does not, and is not used: a casualty
     sitting or lying near the camera has a short box while a bystander standing further
     back has a tall one (rover frames 193523 and 194055 broke the height rule). Keypoint
     count and confidence do not rank. The others are listed in face.json ("others", with
     bottom, width, centre distance and score) and drawn in orange
  -> the face pixel: mean of the nose, eyes and ears seen at conf >= 0.5
     (none seen: the middle of the shoulders, flagged "no face seen")
  -> undistorted through the camera's intrinsics (the 1x-zoom calibration of 2026-10-21)
  -> a unit vector in the array's axes -> target 2 m along it; azimuth, elevation
```

```bash
.venv/bin/python face_target.py                               # one frame from the camera
.venv/bin/python face_target.py --image frame.jpg --out DIR   # an upright frame; + frame.jpg, face.jpg, face.json
.venv/bin/python face_target.py --selftest                    # ray() against the LiDAR service's calibrated answers
.venv/bin/python audioPipe.py --locate --sec 10 --ignore 2    # the pipeline: locate, record, steer
```

Every `--locate` run saves `frame.jpg` (the frame the target came from, unmarked) and
`face.jpg` (every person's box and pose, the chosen casualty in green and the others in
orange with their distance from the centre, the picture's centre marked, the face pixel
marked with a red cross and circle and its azimuth/elevation), plus `face.json`; `gate.json`
has the result under `located`. The self-test reproduces the LiDAR service's own answers
to 0.2° (its answers were calibrated against the cloud). Needs: 1x zoom (the intrinsics change with zoom
and the frame does not say), and the camera and the array agreeing on left and right (a
one-talker take at a known side tells; `--flip` / `--mirror` correct the array). The camera
must be free (one program on `/dev/video0`): on rover1 the ROS camera driver container
`fcb_jazzy` is started at every boot by the crontab line `@reboot ~/podman_rover/rover.sh boot`
(its `start_fcb`), and it holds the camera, so `--locate` **stops that container itself**
before opening the camera (`face_target.STOP_ROS_DRIVER`, `sudo -n podman stop fcb_jazzy`,
passwordless for rover1); with `STOP_ROS_DRIVER = False` it takes the frame from the driver's
topic instead (`ros_grab.py` through `podman exec`). Anything else holding the camera (a
stale pipeline run, teleops' direct capture) is reported with `fuser -v /dev/video0`. Without a person or camera the
run says why and falls back to `--target`, else straight ahead.

## A VAD on the steered output adds nothing (checked 2026-10-22)

Silero VAD on `final.wav` (the beam toward the target, before muting) over the 71 evaluated
takes: the casualty-present takes carry 5.7 s of speech on average and the casualty-absent
ones 2.0 s, but the overlap is wide (five absent takes carry 4.3 to 6.7 s of a bystander's
voice leaking through the beam, one present take only 1.4 s). The best single threshold
decides 90 % of takes correctly; the gate decides 99 %. On `output.wav` (after muting) the
VAD only restates the gate's own decision. The second diarization on the beamformed audio
already is a speech detector on the output, and a direction-aware one, so no VAD was added.

## Every sound source and its direction without the diarizer (`doa_tracks.py`)

No model, no speaker count: SRP-PHAT maps over the whole sphere every 0.16 s, every local
peak of a block kept (ghost images of a stronger peak dropped), peaks tracked across blocks
into sources within 15°, sources that were never the strongest peak for 0.3 s dropped. Each
source has an azimuth, elevation, strength, active time and segments. On its own:

```bash
.venv/bin/python doa_tracks.py recording.wav [--ignore 2] [--flip | --mirror] [--band LO HI] [--block S]
```

**In the pipeline** it runs beside the diarizer on the same WPE channels (about 0.1 s on the
GB10). Its sources are listed in the speaker table and in `gate.json` (`tracks`), and a
source outside the window and at least `TRACK_MIN_DEG` (30°) off the look direction is an
interferer whether or not the diarizer gave it a stream: its frames of its own (where
nothing in the window is heard) join the interferer covariance both MVDRs null. That is how
a talker the diarizer fused into another voice, or one behind the array, gets nulled
(rover take 20261022-105005, three voices: +29°, −59°, −131°). What it deliberately does
**not** do, each learnt on the recorded takes:

- no geometric nulls on sources with no frames of their own (`MAX_GEO_NULLS` = 0): they
  landed on reflections of the casualty's own voice, six on one take, and burnt the beam's
  freedom;
- sources within 30° of the look direction are left alone (`near the axis` in the table):
  at that angle they are the casualty's reflections more often than talkers, and a null
  there fights the look-direction constraint;
- tracks never drive the muting: a tracked source need not be speech (a fan, a reflection),
  and muting on it lost words the diarizer had not segmented ("Help!" at the start of
  20261010-155649).

Standalone it also showed its limits: it tracks any coherent sound, strong early
reflections become extra tracks indoors, and once a wall reflection at +41° out-voted the
casualty at +2° (20261010-192923), where the per-stream estimate over the whole take, which
the pipeline keeps for the casualty, got +2°.

## Outputs

```
recording.wav      the raw 8-channel take (only when recorded here)
1_wpe.wav          reference mic after dereverberation
gate.json          the speakers (speech time, who speaks when, direction, confidence), the target,
                   its direction and where it came from, the main speaker, the verdict and the seconds muted
2_gsc.wav, 3_mvdr.wav, 4_sepformer.wav, 5_mvdr_final.wav, output.wav   every stage, gate open or closed
frame.jpg, face.jpg, face.json   (--locate) the camera frame, the same with the face marked, the face search
-- gate closed --
transcript.txt     empty (output.wav is saved but not transcribed)
triage.json        {"verbal_alertness": "ABSENT/NOT TESTABLE", "injury_regions": "N/A", "injury_types": "N/A", "reason": ...}
-- gate open --
transcript.txt, triage.json
```

## Known limits

- **A casualty outside the window is dropped.** If they aren't within ±12° of
  the target's azimuth (a wrong or stale `--target`), the take is treated as no
  response.
- **A voice in the window opens the gate,** whether it is the casualty, another
  person standing in line with them, or a radio there; direction cannot separate
  two people less than about 15° apart.
- **The diarizer's speaker count is approximate.** On single-talker takes it
  sometimes splits one voice in two or counts a steady noise source; the gate only
  needs one of them to land in the window, and the muting only removes stretches
  where no in-window speaker talks.
