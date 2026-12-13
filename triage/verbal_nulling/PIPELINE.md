# The audioNulling pipeline, stage by stage

The casualty-triage audio pipeline as it runs on rover1 (`~/audioNulling`) and in this
folder (`~/S2T2T/FINAL_PIPE_G3_NULLING`, the development copy). Written from the code on
2026-10-23. When this file and the code disagree, the code is right; every tunable named
here is an UPPER_CASE constant at the top of the module it belongs to.

```
                      ┌──────────────────────── camera (optional, --locate) ───────────────────────┐
                      │ FCB frame -> YOLO11m-pose -> casualty's face pixel -> ray -> target (x,y,z) │
                      └──────────────────────────────────────┬────────────────────────────────────┘
                                                             ▼ steering vector + look azimuth
 8-mic take ─► 0 channels ─► 1 WPE ─► 2 diarize ─► 3 direction per speaker ─► 4 GATE (±12° window)
                                 │                 5 source tracker (no diarizer)        │
                                 │                 6 interferer / target frames          │
                                 ▼                                                        │
                        7 GSC fixed beam + mask ─► 8 MVDR #1 (null on interferers) ─► 9 SepFormer + mask
                                                                                          │
                        12 mute other speakers ◄── 11 diarize #2 on the beam (rescue) ◄── 10 MVDR #2
                                 │
                                 ▼
                        13 100 Hz high-pass + de-esser ─► output.wav
                                 │
                        gate open:  14 Whisper (TensorRT, primed) ─► transcript.txt ─► 15 LFM2.5 triage ─► triage.json
                        gate closed: transcript "" , triage ABSENT/NOT TESTABLE + reason   (every wav still saved)
```

---

## 1. Hardware and coordinate frame

### The microphone array
- 8 MEMS I2S mics on a Raspberry Pi Pico (`pico_driver.py`), 16 kHz, 24-bit, read over USB
  serial. The first 0.5 s after the clock starts is the mics' start-up burst and is dropped,
  so a take holds exactly `--sec` seconds (default 10).
- WAV channel N is mic index N, which is **Mic N+1** on the board. Channel 0 is the
  reference mic. `--ignore` takes 0-based channel indices.
- Geometry (`mic_array.MICS`), metres, origin at the ring centre, **x right, y up, z forward**
  (toward the casualty), as seen standing behind the array looking the way it faces. The
  mics alternate 2 cm forward and back; that stagger is what tells front from back.

| channel | mic | position | x | y | z |
|---|---|---|---|---|---|
| 0 | Mic 1 | left | −0.104 | 0 | +0.040 |
| 1 | Mic 2 | bottom-left | −0.0735 | −0.0735 | 0 |
| 2 | Mic 3 | bottom | 0 | −0.104 | +0.040 |
| 3 | Mic 4 | bottom-right | +0.0735 | −0.0735 | 0 |
| 4 | Mic 5 | right | +0.104 | 0 | +0.040 |
| 5 | Mic 6 | top-right | +0.0735 | +0.0735 | 0 |
| 6 | Mic 7 | top | 0 | +0.104 | +0.040 |
| 7 | Mic 8 | top-left | −0.0735 | +0.0735 | +0.040 |

This is the 20.8 cm ring in use since 2026-10-24 (`mic_array.ARRAYS["ring21"]`, the default). The first array,
used for every take up to 2026-10-23, was an 18 cm ring with the axis mics 2 cm forward and the diagonals 2 cm
back (`ring18`; replay those takes with `--array ring18`). Mic 8 is 4 cm forward as given, unlike the other
diagonals.

- **Dead mic.** On the 20.8 cm array channel 2 (Mic 3, bottom) is dead (stuck at 0 in the 2026-10-24 mic check),
  so rover runs pass `--ignore 2`. A mic stuck at exactly 0 is dropped automatically anyway (`DEAD_PEAK` = 1e-6); the
  flag matters when a mic is noisy or clipping rather than silent.
- **Mounting flags** (`mic_array.py`, applied in place to `MICS` before anything else):
  `--flip` negates x and y (array turned 180° about its axis), `--mirror` negates x,
  `--yflip` negates y. **On 2026-10-23 only** (that day's rewire) the array's left and right were
  swapped against the table; its takes need `--mirror`. Since 2026-10-24 the wiring matches the
  table, so the mirror is OFF (`MIRROR = False` in `audioPipe.py`; teleops `verbal.mics: {array: ring21}`).
  How the mirror was found: on every take of 2026-10-23 the camera and the mics put the casualty on
  opposite sides at the same elevation (camera / mics azimuth −8.8 / +9.0, +4.7 / −4.2,
  −9.7 / +9.2, ...), so a casualty 10° off the centre landed 19° from the camera-steered window
  and was shut out; mirrored, the two agree within 2°. After any handling of the array, check
  with `--locate`: the camera's and the mics' azimuth AND elevation of the casualty must agree
  in sign.
- **Wiring, seen from the front (the casualty's view, facing the rover):** clockwise from 3 o'clock,
  Pico DOUT GP2 = Mic 1 (3 o'clock, right), GP3 = Mic 2 (half past 4), GP4 = Mic 3 (6, bottom), GP5 = Mic 4
  (half past 7), GP6 = Mic 5 (9, left), GP7 = Mic 6 (half past 10), GP8 = Mic 7 (12, top), GP9 = Mic 8
  (half past 1). From behind (the code's view) the same order runs anticlockwise from the left. Shared:
  SCK GP10, WS GP11, L/R to GND, VDD 3V3(OUT), GND.
- Seven live mics give the beamformer 6 degrees of freedom: one look-direction constraint
  and up to 5 independent nulls.

### The camera
- Sony FCB block camera on an Oppila LVDS-USB3 board (Cypress FX3, USB id `04b4:0040`, name
  "FX3 CAMERA"), on the Jetson's USB 3 hub as `/dev/video0` (UVC) plus two CDC-ACM serial
  ports. The board has its own 12 V supply: a Jetson reboot does not revive it, a power
  cycle does.
- Mounted sideways and, per the user, with the lens at the array's centre. The raw V4L2
  frame is 1920x1080 and turned clockwise 90° is the upright 1080x1920 picture.
- Intrinsics at 1x zoom (`face_target.py`, from `~/teleops/lidar_xyz/EXTRINSICS.yaml`):
  fx 1790.81, fy 1788.08, cx 936.35, cy 503.50, distortion k1 0.01505, k2 −0.02339,
  p1 −0.00157, p2 −0.00164. A zoomed camera gives wrong angles without saying so.

### The computer
- rover1: Jetson Orin NX, JetPack 7.2, TensorRT 10.16, Python 3.12, `~/audioNulling/.venv`
  (an overlay with system site-packages; `.venv` and `pretrained_models` are symlinks into
  `~/audioFinal`). SepFormer and Whisper run as TensorRT engines there.
- This DGX (GB10): the same code with the PyTorch models, since there are no engines here.

---

## 2. Running it

```bash
cd ~/audioNulling
.venv/bin/python audioPipe.py --locate --sec 10 --ignore 2                     # the live command on the rover
.venv/bin/python audioPipe.py --audio x.wav --ignore 2 --target 0.3 0.1 2.2    # a stored take, face 0.3 m right, 0.1 m up, 2.2 m ahead
.venv/bin/python audioPipe.py --audio x.wav --ignore 2                         # no target: straight ahead at 2 m
.venv/bin/python audioPipe.py --locate frame.jpg --audio x.wav --ignore 2      # a stored take with a stored upright frame
.venv/bin/python audioPipe.py --audio x.wav --ignore 2 --whisper base.en       # stock Whisper instead of the fine-tune
```

| flag | meaning |
|---|---|
| `--audio WAV` | an 8-channel wav to process; without it the Pico is recorded for `--sec` seconds (default 10) and saved as `recording.wav` |
| `--ignore IDX ...` | 0-based channels to leave out (2 on the rover now; 6 for the old takes) |
| `--target X Y Z` | the casualty's face in metres in the array's frame; default `DEFAULT_TARGET` = (0, 0, 2) |
| `--locate [SRC]` | find the target with the camera first (`face_target.py`); `SRC` may be an upright image, `/dev/videoN`, `ros`, or an http JPEG. Overrides `--target`, falls back to it |
| `--flip`, `--mirror` / `--no-mirror`, `--yflip` | array mounting corrections, see above (mirror ON by default) |
| `--whisper NAME` | Whisper checkpoint stem; default `small.en-lora-v12`, also `base.en`, `small.en`, `base.en-lora-v9ep7_merged` |
| `--out DIR` | output folder; default `runs/<YYYYMMDD-HHMMSS>/` next to the script |
| `--gain G` | extra linear gain on `output.wav` only |
| `--no-stt` | audio stages only, no Whisper, no triage |
| `--keep-other-speakers` | do not mute the other speakers' stretches |

From Python: `from audioPipe import run_pipeline; run_pipeline(audio=..., ignore=[2], target=(...), locate="camera")`
returns the triage dict. On the rover `pipeline.py` is a shim that keeps the older
`from pipeline import run_pipeline` working.

### What a run writes

| file | contents |
|---|---|
| `recording.wav` | the raw 8-channel take, 24-bit, only when recorded here |
| `frame.jpg`, `face.jpg`, `face.json` | (`--locate`) the upright frame, the same with every person's box and pose (casualty green, others orange, face marked), and the face search as JSON |
| `1_wpe.wav` | the reference mic after dereverberation |
| `gate.json` | everything the gate knew: speakers, segments, directions, target, look direction, verdict, tracks, interferers, the second pass (`beam`), muting, mounting flags, `located` |
| `speakers.txt` | the speaker table the run printed |
| `2_gsc.wav` | the fixed beam |
| `3_mvdr.wav` | MVDR #1 |
| `4_sepformer.wav` | SepFormer's output |
| `5_mvdr_final.wav` | MVDR #2, before muting and polishing |
| `output.wav` | the finished audio: other speakers muted, high-passed, de-essed. This is what Whisper hears |
| `transcript.txt` | Whisper's text, or empty when the gate was closed |
| `triage.json` | the LFM triage, or `ABSENT/NOT TESTABLE` with a `reason` when the gate was closed; an `uncertain` note when the verdict was uncertain |

Every stage wav is peak-normalised to 0.9 (`SAVE_PEAK`) and written as float32, gate open
or closed. The gate only decides whether `output.wav` is transcribed.

---

## 3. The stages

All DSP runs in float64 / complex128 on the GPU through one STFT grid: 16 kHz, 512-point
FFT, hop 128 (8 ms frames, 257 bins), `config.py`. The array's levels are tiny (peaks of a
few hundredths of full scale) and the covariance solves need the precision.

### Stage 0. Channels, resampling, STFT
- Drop the `--ignore` channels and any channel whose peak is below `DEAD_PEAK` (1e-6).
  At least two mics must remain. The reference mic is channel 0 when it is live, else the
  first live one.
- Resample to 16 kHz if the wav is at another rate. STFT every live channel: `Y` is
  `(M, F, T)` complex.
- The free-field steering vector toward the target, `(F, M)`: per mic the distance to the
  target, the delay relative to the reference mic, and a 1/r amplitude. The target's
  azimuth is `atan2(x, z)`, its elevation `atan2(y, hypot(x, z))`.

### Stage 1. WPE dereverberation (`wpe.py`)
nara_wpe's torch implementation on all channels together: 10 taps (80 ms of prediction
filter), delay 3 frames (direct sound and early reflections untouched), 3 iterations, full
statistics. Everything downstream, including the diarizer and the DOA, works on the
dereverberated STFT. `1_wpe.wav` is the reference channel of it.

### Stage 2. Diarization, pass 1 (`diarize.py`)
NVIDIA Nemotron 3 Diarization (transformers, up to 8 speakers, 10 ms frames) on the
dereverberated reference mic, peak-normalised to 0.9. Speaker activity above
`THRESHOLD` 0.5 counts as speaking; speakers with less than `MIN_SPEAKER_S` = 1.0 s in
total are dropped as flicker. Output: `num_speakers`, `speech_s` per speaker, and
`segments` (start, end, speaker), speakers numbered by first appearance. The count is
approximate: one voice is sometimes split in two, two voices sometimes fused into one.

### Stage 3. Direction per speaker (`doa.py`)
SRP-PHAT over the whole sphere for each diarized speaker, from the dereverberated mics.

1. **Which frames.** The speaker's solo frames (where no one else is active). If there are
   fewer than `MIN_FRAMES` = 20 of them, the overlapped frames are used too (`overlapped`
   is flagged). Of those, only the loudest `LOUD_FRAC` = 50 % (by the mics' power) vote, which
   drops the pauses inside segments.
2. **Speech weights.** A Wiener gain per cell, `1 − floor / power`, with the floor per bin the
   mean power of the speech-free frames (frames where no diarized speaker is active; with
   none, the `NOISE_QUANTILE` = 0.1 quantile of the bin). Cells that noise or reverberation
   dominate get weight near 0 (`SNR_WEIGHT` = True; False gives plain PHAT).
3. **Cross-spectra.** For every mic pair, in the band `BAND` = 300–4000 Hz, the weighted
   average of `X_i X_j*` over the chosen frames, minus the average over the speech-free
   frames (so a steady noise source's signature is removed), then whitened to phase only,
   then each bin scaled by the mean weight it had (its "vote").
4. **Search.** Every candidate direction on a 2° grid over azimuth −180..180 and elevation
   −90..90 (`GRID_DEG`) shifts the pairs by the delays it implies and sums; the best cell is
   refined on a 0.25° grid within ±3° (`FINE_DEG`, `FINE_SPAN`). The peak value, normalised
   so that one clean plane wave gives 1, is the **confidence**.
5. **Plain estimate alongside.** The same search without the weights. If the two azimuths
   differ by more than `DISPUTE_DEG` = 10° the direction is `disputed`, and a disputed speaker
   counts as in the window when either estimate is.

Azimuth is degrees right of straight ahead (negative left, beyond ±90 behind), elevation
degrees above. The ±2 cm stagger is what makes the rear hemisphere distinct: on rover
takes a talker behind-left peaked at +130° with 0.48 against 0.26 for the best front
direction.

### Stage 4. The gate (`doa.main_speaker`, `doa.in_window`)
- The window is ±`FRONT_DEG` = **12°** of azimuth around the target's azimuth, with an
  `EDGE_DEG` = 3° band beyond it. **Elevation is not tested**: a casualty lying below the
  array or standing over it is still in front.
- The main speaker is the diarized speaker inside the window plus its edge with the most
  speech. The verdict is
  - `main`: that speaker is more than 3° inside the 12° limit, with confidence ≥ `MIN_CONFIDENCE` = 0.3 when within 6° of the edge;
  - `uncertain`: the best candidate sits within 3° of the edge, or is weakly located near it, or only a disputed direction's plain estimate is in the window; it is still transcribed and the triage carries an `uncertain` note;
  - `none`: nobody within 15° of the look azimuth. Nothing is transcribed (unless stage 11 rescues it).
- Angle differences are wrapped into (−180, 180] (`doa.wrap`), so a talker behind the
  array is never folded onto the front.

### Stage 5. Every sound source by direction alone (`doa_tracks.py`)
Runs beside the diarizer on the same dereverberated STFT, with no model and no speaker
count, to catch what the diarizer fuses or misses:
- An SRP-PHAT map (same band, same 2° grid, same noise subtraction and speech weights) per
  block of `BLOCK_S` = 0.16 s (20 frames). The noise floor is the quietest `NOISE_FRAC` = 20 %
  of blocks; a block is searched only if `SPEECH_W` = 25 % of its cells rise above it.
- Every local maximum of a block that reaches `PEAK_ABS` = 0.12 and `PEAK_REL` = 50 % of the
  block's strongest peak, at most `MAX_PEAKS` = 4 per block, with the mirror images of a
  stronger peak through the ring's plane dropped as ghosts (`GHOST_DEG` = 20°).
- Peaks join the nearest track within `TRACK_DEG` = 15°, else start one. Tracks closer than
  `MERGE_DEG` = 12° are merged; tracks active for less than `MIN_TRACK_S` = 0.4 s, or that
  were never a block's strongest peak for `MIN_DOMINANT_S` = 0.3 s, are dropped.
- Each track has azimuth, elevation (strength-weighted mean), strength, active seconds and
  segments. It is classified against the look direction: `in_window` (within 15°),
  `near_axis` (15–30° off, `TRACK_MIN_DEG`: left alone, at that angle it is the casualty's
  own reflection more often than a talker), else an interferer.
- Tracks feed the null (next stage) and the "casualty heard" frames; they never drive the
  muting, because a track need not be speech (a fan, a reflection), and muting on one lost
  words.

### Stage 6. Interferer frames and target frames
From the first pass and the tracks, on the frame grid:
- `inside` = diarized speakers in the window (edge included); `outside` = the rest.
- `casualty_on` = frames where any inside speaker or any in-window track is active. These
  are the **target frames**: both MVDRs estimate the target's covariance over them only,
  so an interferer's frames cannot pull the target RTF their way. With no such frame the
  mask alone is used.
- `interferer` = frames where an outside speaker or an off-window, off-axis track is active
  **and** nothing in the window is: the frames where only interferers talk. Fewer than
  `MIN_INTERFERER_FRAMES` = 25 (0.2 s): no null.
- Geometric nulls on tracked sources that never talk alone are implemented but switched
  off (`MAX_GEO_NULLS` = 0): on the recorded takes they landed on reflections and burnt the
  beam's freedom.

### Stage 7. GSC fixed beam and the first speech mask (`gsc.py`)
- The fixed beam `w_q = h / ||h||²` steered by the target vector (`w_q^H h = 1`), and the
  blocking output `u = Y − h·beam`, which is what the array hears with the target nulled
  out. The adaptive canceller exists but is off here (`adapt=False`): the GSC's job in this
  chain is the mask, not the audio.
- **Null-ratio mask.** Beam power and null power (per bin, averaged over the M−1 null
  channels), both smoothed over `SMOOTH_T` = 5 frames. The null branch holds noise but not
  at the beam's level, and the gap depends on frequency, so it is calibrated per bin from
  the data: the `QUANTILE` = 0.3 quantile over time of beam/null is the noise-only ratio
  `g(f)`, median-smoothed over `SMOOTH_F` = 5 bins. The mask is the Wiener gain
  `1 − OVERSUB·g·p_null/p_beam` clamped to [0, 1], `OVERSUB` = 1.5. These were tuned on a
  ground-truth simulation of this array.
- `2_gsc.wav` is the fixed beam.

### Stage 8. MVDR #1 with the interferer null (`mvdr.py`)
Everything through torchaudio (`T.PSD`, `F.rtf_power`, `T.RTFMVDR`):
- Target PSD `(F, M, M)`: the mask times the target frames. Noise PSD: `1 − mask`, plus
  `INTERFERER_WEIGHT` = 1.0 times the PSD over the interferer frames when there are enough,
  so the beam spends degrees of freedom on a null toward them.
- The target RTF by the power method, `RTF_ITERATIONS` = 8, diagonal loading `DELTA` = 1e-4
  relative to the mean diagonal, normalised to the reference mic. Bins with less than
  `MIN_TARGET_FRAMES` = 3 frames of mask mass, or a non-finite result, keep the geometric
  steering vector.
- RTF-MVDR with the same loading. `3_mvdr.wav` is its output.

### Stage 9. SepFormer and the second mask (`sepformer.py`, `engines.py`)
- SpeechBrain's SepFormer, WHAM! 16 kHz enhancement model, on the MVDR output. The input is
  peak-normalised to 0.9 (the model was trained near full scale with an SI-SNR loss), and
  the output, whose gain and sign are arbitrary, is least-squares fitted back onto the
  input so it sits at the input's level.
- On the rover it is a TensorRT engine with a fixed length (10 s unless built otherwise):
  shorter signals are zero-padded, longer ones enhanced in pieces. fp16 with the
  normalisation statistics in fp32; 582 ms per 10 s take against 4153 ms in PyTorch on the
  Orin, 47 dB SNR against the fp32 graph.
- **Mask.** SepFormer's output is aligned to its input per bin with a complex least-squares
  gain, and the mask is the ideal ratio mask of the aligned estimate against the residual,
  `|Sa|² / (|Sa|² + |D − Sa|²)`. `4_sepformer.wav` is the enhanced audio.

### Stage 10. MVDR #2
The same MVDR as stage 8, now steered by SepFormer's mask, the target frames and the
interferer null unchanged. `5_mvdr_final.wav`. This is the pipeline's audio before muting
and polishing.

### Stage 11. Diarization, pass 2, on the beam (`doa.beam_directions`)
- Nemotron again, on `5_mvdr_final`. The casualty is dominant there and the interferers are
  down, so a quiet casualty the first pass missed can appear.
- Its speakers are located from the mics' STFT like pass 1 (the delays live there), but the
  loud frames are picked by the **beam's** power and the cells weighted by the beam's
  speech-to-noise ratio, so a talker the beam has suppressed cannot set the direction of a
  speaker the beam hears.
- **Rescue.** If the gate is closed and a beam speaker is located clearly inside the window
  (within 12°, not on the edge band) with confidence ≥ `RESCUE_CONFIDENCE` = 0.4, the gate
  reopens as `uncertain` with `rescued: true`. On the empty-label takes the edge band is
  where bystanders land, which is why the edge does not count here.
- `gate.json["beam"]` holds this pass; the beam's main speaker is its in-window speaker
  with the most speech.

### Stage 12. Muting the other speakers
Unless `--keep-other-speakers`:
- `p1` = samples where a pass-1 speaker located outside the window is active; `p2` = the
  same for pass 2. An interferer the null has attenuated can be too quiet for the second
  diarization yet loud enough for Whisper, which is why the first pass still counts.
- `keep` = samples where either pass hears an in-window speaker, or an in-window track is
  active. That is the casualty, whatever the other pass called it.
- Muted = `(p1 | p2) & ~keep`, with `MUTE_FADE_S` = 20 ms ramps at each edge (a moving
  average over the keep mask). Tracks never mute. `gate.json["muted_s"]` is the total.

### Stage 13. Polish (`postprocess.py`)
On the muted signal, scaled to a 0.9 peak for the level-dependent de-esser and scaled
straight back afterwards:
- 100 Hz second-order Butterworth high-pass, zero-phase (forwards and backwards).
- De-esser: split at 5 kHz, follow the high band's envelope with a 20 ms one-pole follower,
  and above −35 dBFS pull it down 4:1. The low band is untouched.
`output.wav` is the result, with `--gain` on top.

### Stage 14. Whisper (`engines.py` on the rover, `transcribe.py` elsewhere)
- Input peak-normalised to 0.9, padded or cut to Whisper's 30 s window, log-mel.
- **Primed with the casualty question** as `initial_prompt`: the triage question's tokens go
  after `<|startofprev|>`, ahead of the start-of-transcript sequence, steering vocabulary and
  style without being part of the output.
- On the rover: two TensorRT engines (encoder, decoder; fp16; batch 1; 128 decoder tokens;
  no KV cache, so every step feeds the whole padded sequence and reads the logits at the
  last real token). Greedy decoding, no timestamps, no temperature fallback; the same
  tokens Whisper suppresses (non-speech, special, timestamps, a leading blank) are
  suppressed. The transcript can be at most 128 tokens minus the prompt.
- Elsewhere: openai-whisper's `transcribe()` on `pretrained_models/whisper/<name>.pt`, fp16
  on CUDA, which samples on hard audio, so transcripts from the two backends can differ.
- Default checkpoint `small.en-lora-v12`: a LoRA fine-tune (rank 16 on q/v, top 2 encoder
  blocks and all decoder blocks) of small.en on the array's own takes, eval WER 7.3 % on 10
  held-out takes against 13.0 % for stock small.en, 15.0 % for stock base.en and 8.8 % for
  the older base.en fine-tune `base.en-lora-v9ep7_merged`. Its transcripts carry no
  punctuation, like the labels it was trained on. `--whisper base.en` is the stock model.
- Engines are built on the machine that runs them: `convert_torch2trt.py` (torch2trt, no
  ONNX in between; on the rover run it from `~` with `PYTHONPATH=~/torch2trt`), one
  Whisper pair per checkpoint, named `whisper-<stem>-{encoder,decoder}.engine` in
  `pretrained_models/trt/`.

### Stage 15. Triage (`lfm_infer.py`)
A fine-tuned **LFM2.5-350M** (`pretrained_models/lfm2.5-350m-triage`, bf16 on CUDA), two
tasks in one model selected by the system prompt, greedy decoding, JSON answers:
1. **Verbal alertness** from the question and the transcript: `NORMAL` (coherent speech
   about their condition, even short or cried out), `ABNORMAL` (confused or irrelevant
   speech, pleas that say nothing about an injury, filler), `ABSENT/NOT TESTABLE` (no
   response). An empty transcript is ABSENT by definition; an answer outside the three
   falls back to ABNORMAL.
2. **Injuries**, only when step 1 says NORMAL: aligned lists of regions (Head, TorsoFront,
   TorsoBack, ArmRight, ArmLeft, LegRight, LegLeft) and types (Amputation, Open, Closed,
   Burn), in order of first mention, right before left. Pairs outside the vocabulary are
   dropped; nothing left gives `["No Region"]` / `["No Injury"]`. When step 1 is not NORMAL
   both fields are `"N/A"`.

NOT TESTABLE (a face injury) cannot be told from ABSENT by audio; that is for vision.

### The closed-gate path
When the verdict is `none` and nothing rescues it: every wav is still written,
`transcript.txt` is empty, and `triage.json` is
`{"verbal_alertness": "ABSENT/NOT TESTABLE", "injury_regions": "N/A", "injury_types": "N/A", "reason": ...}`
with the reason `no speaker within the target's azimuth window` or `no speech detected`.

---

## 4. The target from the camera (`face_target.py`, `--locate`)

Runs before the recording, so the frame is taken right as the take starts (allow a few
seconds, up to about 45 s on a cold start after a reboot, before "recording 10 s" prints).

1. **Free the camera.** The ROS camera driver container `fcb_jazzy`, started at every boot
   by rover1's crontab (`@reboot ~/podman_rover/rover.sh boot`), holds `/dev/video0`.
   `--locate` stops it (`sudo -n podman stop -t 5 fcb_jazzy`, passwordless for rover1,
   `STOP_ROS_DRIVER` = True). If the device still cannot be opened and the driver is up, the
   frame is taken from its topic through `podman exec` (`ros_grab.py`). Anything else
   holding the camera shows in `fuser -v /dev/video0`.
2. **Grab a frame.** V4L2 at 1920x1080, `CAMERA_WARMUP` = 6 frames dropped for the exposure
   to settle, the 7th kept, turned cw90 to upright. A stored upright image is used as is.
3. **People.** YOLO11m-pose (`pretrained_models/yolo11m-pose.pt`, teleops' model), class
   person, `DET_CONF` 0.25, inference at 640 on the frame scaled to at most 1280 on its long
   side. A keypoint counts from `KP_CONF` = 0.5.
4. **The casualty.** Every person gets `score = 2 × box bottom + box width − centre distance`
   (`BOTTOM_WEIGHT`, `WIDTH_WEIGHT`): box bottom as a share of the frame height (where the
   feet are says how near someone is whatever their posture), box width as a share of the
   frame width, and the face's distance from the picture's centre as a share of the
   half-diagonal. Highest score wins. Box height is deliberately not used: a casualty
   sitting or lying near the camera has a short box, a standing bystander behind a tall one.
   The rest go to `face.json["others"]` with their scores.
5. **The face pixel.** The mean of the nose, eyes and ears seen at ≥ 0.5; none seen, the
   middle of the shoulders, flagged `no face seen`.
6. **The ray.** The pixel is mapped back to the raw sensor frame, undistorted through the
   intrinsics, and turned into the array's axes (x right, y up, z forward). The lens is at
   the array's centre, so no range is needed: the target is `TARGET_DIST` = 2 m along the
   ray. `--selftest` reproduces the LiDAR service's calibrated answers to 0.2°.
7. No person or no camera: the run says why and falls back to `--target`, else straight
   ahead.

Each run saves `frame.jpg` (bare), `face.jpg` (half size, marked) and `face.json`, and
`gate.json["located"]` has the result without the keypoints.

**Camera versus mics.** The gaps first read as a yaw offset (−6.7° on 2026-10-23 003851) were
the array's left-right mirror after the rewire: with the mirror on, the camera's face and the
mics' voice agree within 2° on all six takes checked (section 1). The 2026-10-22 park runs were
recorded with another wiring and are not comparable.

---

## 4b. Inside teleops (rover1 `~/teleops`, since 2026-10-23)

The same chain runs as teleops' verbal task from `~/teleops/triage/verbal_nulling/`
(`triage/config.yaml` `verbal.dir: verbal_nulling`); `pipeline.py` there is this `audioPipe.py`, byte
for byte. Differences from the standalone run:

- **The camera is teleops'.** As each take's recording starts, the verbal task grabs the newest frame
  of teleops' shared camera (in a thread, so the Pico is never delayed), runs its own YOLO11m-pose on
  it, picks the casualty by the same score, and steers at the face with the frame's real size. Saved
  per take in `attempt_<n>/`: `frame.jpg`, `face.jpg` (marked), `face.json`. No person in it: teleops'
  own face check pixel, else straight ahead. `verbal.steer: ahead` always looks straight ahead.
- **The mics' orientation** comes from `verbal.mics` in `triage/config.yaml` (`{mirror: true}` now),
  read every take.
- **No TensorRT** in the teleops container (Python 3.10): SepFormer and Whisper run in PyTorch, about
  18 s per 10 s take; Whisper decodes with teleops' settings (temperature 0, beam 5, the
  compression-ratio filter). librosa, which the diarizer needs, sits in the folder's own `pylibs/`.
- **Models load once** (SepFormer, Whisper small.en LoRA, the triage model, the diarizer, YOLO) and
  stay loaded; with `--load` the warm process keeps them between runs and reloads them by itself
  when the code changes.
- **Console:** one line per take, `[audio] Own frame: ...` and `[audio] Direction gate: OPEN / UNCERTAIN /
  CLOSED (window ..., looking at ...) · interferers nulled · ... muted · mics mirror`; the full speaker
  table is in `speakers.txt`.
- What teleops changed and how to go back: `triage/verbal_nulling/TELEOPS_CHANGES.md`.

---

## 5. Reading the speaker table

```
  speakers: 3    window: azimuth +7.5 +-12 deg (+-3 deg edge), any elevation (target elevation +18.9 deg)
    #   speech   azimuth   elevation   conf   role
    0     7.0 s     -1.2     +19.2   0.76   MAIN SPEAKER (transcribed)
    1     5.3 s   +141.0     +12.8   0.88   INTERFERER, nulled
    2     2.8 s     -2.5     +18.2   0.62   in the window, kept with the main speaker
  sound sources by direction alone (tracked, no diarizer): 2
    0     5.3 s     +0.5     +17.3   0.60   in the window (the casualty)
    1     2.4 s   +140.9     +13.4   0.58   INTERFERER, nulled (0.32 s alone)  (behind)
  on the beamformed audio (5_mvdr_final): 2 speaker(s)
    0     6.9 s     -0.8     +18.8   0.71   KEPT, in the window (main)
    1     3.3 s     +8.2     +13.5   0.23   KEPT, in the window
  -> main speaker 0; interferers: streams [1], tracks [1] nulled in both MVDRs (1.92 s alone); 1.90 s of other speakers muted
```

- The head: how many pass-1 speakers, the window centre (the target's azimuth) and the
  target's elevation (not tested).
- Pass-1 rows, one per diarized stream: speech seconds, azimuth, elevation, SRP confidence,
  and the role. `MAIN SPEAKER` is transcribed; `in the window, kept` shares the window and
  is not touched; `INTERFERER, nulled` had enough frames alone to build the null;
  `INTERFERER, not nulled (only x s alone)` did not; `outside the window, gate closed`
  when nobody was inside. `disputed` rows show the plain PHAT estimate too.
- Tracked rows: the diarizer-free sources, with `(behind)` when |azimuth| > 90°, `near the
  axis` when 15–30° off (left alone), and whether they were nulled and for how many
  seconds they were alone.
- Beam rows: the second pass, `KEPT` when in the window, `muted where alone` otherwise.
- The footer: the decision, which streams and tracks were nulled, the seconds of interferer
  frames the null was built from, and the seconds muted.

`gate.json` carries the same with every segment, the `verdict` (`main` / `none` /
`uncertain`), `rescued`, `interferer_null`, `interferer_s`, `muted_s`, the target and its
source (`target_from`), the mounting flags, `tracks`, `beam`, and `located`.

---

## 6. What it has been measured to do

Local evaluation (`evaluate.py`, `compare_eval.py`): 55 takes with a casualty speaking in
front plus 16 takes where only a bystander speaks 26–45° off-axis, target straight ahead,
`--ignore 6`, stock base.en at the time, no triage. The original Gate 3 pipeline against
this one (`eval/original`, `eval/nulling9`, and `eval/nulling10_w12` with the 12° window):

| | original | this pipeline |
|---|---|---|
| casualty takes with the gate open | 51 / 55 | 55 / 55 (4 rescued by pass 2) |
| bystander takes with the gate closed | 15 / 16 | 15 / 16 |
| WER on the transcribed takes, mean / median | 0.282 / 0.167 | 0.167 / 0.100 |
| takes better / worse / same | | 23 / 3 / 29 |
| off-window talker residual in the output | | 3.7 dB lower on average, up to 12 dB |

The 12° window changed none of those numbers against 15°; five takes moved from `main` to
`uncertain`. Re-transcribing the changed takes three times confirmed the gains come from the
audio, not Whisper's sampling. A Silero VAD on the output was tried and adds nothing: its
best threshold decides 90 % of takes correctly, the gate 99 %.

Timing on the rover: about 31 s per take including model loads (WPE on the CPU, SepFormer
0.8 s and Whisper 1 s as engines, LFM load and triage about 4 s), plus the camera step.

---

## 7. Known limits

- **Same bearing, no separation.** A bystander standing behind the casualty in the picture
  is within a few degrees of the casualty's azimuth; with an 18 cm ring nothing in the
  pipeline can separate two talkers less than about 15° apart in azimuth, and the gate
  ignores elevation (the one cue that does differ, by 20° or so for standing vs sitting).
  Such a voice is kept as "in the window". Using elevation when the camera gives the target,
  or the second face's direction from the frame, are the two ways to fix this.
- **Fused voices stay fused.** When the diarizer merges two voices into one stream nothing
  downstream splits it; the tracker only helps when the voices come from different directions.
- **A wrong target drops the casualty.** The window follows the target; a stale `--target`
  or a camera/array azimuth offset beyond 12° closes the gate on a real casualty (take
  20261022-192720 would close under the 12° window for that reason).
- **Anything speaking from the window opens the gate**, person or radio.
- **Reflections.** Indoors, strong early reflections become tracks; those near the axis are
  left alone on purpose, and a 45° talker reads about 35°.
- **The camera** needs 1x zoom, a free `/dev/video0`, and its own 12 V; the board wedges after
  repeated open/close and only a power cycle brings it back.
- **The diarizer's speaker count is approximate**; the gate needs only one stream in the
  window and the muting only removes stretches where nothing in the window is heard.

The user plans a 25 cm 3-D ring; until then every number above is for the 18 cm one.

---

## 8. Files

| file | role |
|---|---|
| `audioPipe.py` | the entry point: `enhance()` (stages 0–12), `polish()`, `speaker_table()`, `run_pipeline()` |
| `config.py` | device, 16 kHz, STFT grid, float64 `stft` / `istft` |
| `audio_io.py` | load an 8-channel wav, record from the Pico, save takes |
| `pico_driver.py` | the Pico USB-serial recorder (`record_array`), also a CLI (`--identify` rubs mics in turn) |
| `mic_array.py` | geometry, mounting flags, channel selection, steering vector, target direction |
| `wpe.py` | WPE dereverberation |
| `diarize.py` | Nemotron 3 diarizer |
| `doa.py` | SRP-PHAT per speaker, speech weights, the window and the verdict |
| `doa_tracks.py` | the diarizer-free source tracker, also a CLI |
| `gsc.py` | fixed beam, blocking branch, null-ratio mask |
| `mvdr.py` | masked PSDs, RTF, RTF-MVDR with the interferer null |
| `sepformer.py`, `engines.py` | SepFormer in PyTorch / as a TensorRT engine; `engines.py` also holds the Whisper engine wrapper |
| `transcribe.py` | Whisper in PyTorch (the fallback) |
| `postprocess.py` | high-pass and de-esser |
| `lfm_infer.py` | the LFM2.5 triage |
| `face_target.py`, `ros_grab.py` | the camera target; the one-frame grabber run inside the ROS container |
| `convert_torch2trt.py` | builds the engines; `export_onnx.py`, `trt_runtime.py`, `*_trt.py`, `whisper_onnx.py`, `check_trt.py` are the earlier ONNX route, not imported |
| `evaluate.py`, `compare_eval.py`, `mic_check.py` | the local evaluation, its take-by-take comparison, and the per-channel level check |
| `pretrained_models/` | `sepformer-wham16k-enhancement/`, `whisper/<name>.pt`, `trt/*.engine`, `nemotron-3-diarization/`, `lfm2.5-350m-triage/`, `yolo11m-pose.pt` |
| `README.md` | the shorter overview, the history of each change and the measurements behind it |
