<div align="center">

# Tele-Ops Casualty Pipeline

**Autonomous casualty assessment on a rover · simulated triage challenge, Gate 3**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)
![Jetson](https://img.shields.io/badge/Jetson-Orin%20NX%2016%20GB-76B900?logo=nvidia&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14%20cu130-EE4C2C?logo=pytorch&logoColor=white)

[How it works](#how-it-works) ·
[Quick start](#quick-start) ·
[What's new](#whats-new) ·
[Technical reference](#technical-reference) ·
[Environment](ENVIRONMENT.md)

</div>

---

The rover drives up to a casualty. This pipeline **talks to them, watches them, and decides how alert they are,
what injuries they have and how urgently they need evacuation**: all in about a minute, with no one touching a
keyboard. It runs on the rover's Jetson Orin NX; a ground computer (the DGX) adds the injury model.

> [!NOTE]
> This repo holds the code the pipeline uses on the rover (`rover1`, 2026-10-22). Model weights, recordings and
> the container setup are not in it. [`ENVIRONMENT.md`](ENVIRONMENT.md) explains everything around the code:
> the container, the hardware, the weights and the networks.

## At a glance

| | Assessment | How | Result |
|:-:|---|---|---|
| 🗣️ | **Verbal alertness** | Asks *"Describe your injuries"*, records 8 microphones, cleans the audio, transcribes and classifies the answer | NORMAL · ABNORMAL · ABSENT · NOT TESTABLE, + the injuries named |
| 💪 | **Motor alertness** | Reads the posture, asks *"Raise one arm"*, watches for the arm, then for any movement | NORMAL · ABNORMAL · ABSENT · NOT TESTABLE |
| 👁️ | **Ocular alertness** | Reads the eyes while the casualty is being prompted | OPEN · CLOSED · NOT TESTABLE |
| 🩹 | **Trauma** | Sends the best pictures of the body to the DGX's injury model | Per body region: amputation · open · closed · burn |
| 🚑 | **Evacuation priority** | The challenge's rules, applied to the results above | 1 URGENT · 2 URGENT · 3 PRIORITY · 4 ROUTINE |

---

## How it works

### A mission

A pilot drives the rover by remote control. The flight mode switch is the only thing that starts and ends an
assessment:

```mermaid
stateDiagram-v2
    direction LR
    Travel --> StandBy: pilot stops and switches to GUIDED
    StandBy --> Travel: verdict, the pipeline switches to MANUAL
    Travel: Travel · the pilot drives
    StandBy: Stand-By · one casualty is assessed
```

In the terminal, `G` = GUIDED, `M` = MANUAL and `Q` = quit, with or without a real RC.

### One casualty

The motor and verbal tasks take turns on the speaker, **two seconds apart**, while the camera work runs in the
background. A casualty takes **30 s** (standing, answers normally) to **about 70 s** (lying, doesn't move or answer).

```mermaid
flowchart TD
    G(["Pilot switches to GUIDED"]) --> P["<b>Posture</b> · 2 s<br/>2 body pictures go to the DGX"]
    D(["<b>Verdict</b><br/>report · evacuation priority<br/>MANUAL: the pilot drives on"])
    P --> Q{"Who is there?"}
    Q -->|"nobody"| MX["Motor: NOT TESTABLE"]
    Q -->|"standing, or sitting<br/>without support"| MN["Motor: NORMAL"]
    Q -->|"lying, or sitting<br/>with support"| A1["<b>Motor prompt 1</b><br/>'Raise one arm' · eyes are read"]
    A1 --> O1{"Arm up and<br/>held for 1 s?"}
    O1 -->|"yes"| MO["Motor: NORMAL<br/>2 arm pictures go to the DGX"]
    O1 -->|"no"| A2["<b>Motor prompt 2</b>"]
    A2 --> O2{"Obeyed?"}
    O2 -->|"yes"| MO
    O2 -->|"no"| MM["<b>Movement check</b><br/>ABNORMAL or ABSENT"]
    P -.->|"in turn with the motor prompts, 2 s apart"| V1["<b>Verbal prompt 1</b><br/>'Describe your injuries' · 8 s take"]
    V1 --> T1{"Take 1<br/>NORMAL?"}
    T1 -->|"yes"| VR["Verbal result"]
    T1 -->|"no, or not known yet"| V2["<b>Verbal prompt 2</b> · 8 s take<br/>cancelled if take 1 turns NORMAL"]
    V2 --> VR
    MX & MN & MO & MM --> D
    VR --> D
```

When the DGX's injury verdict comes back, **both machines print the FINAL REPORT**:

```text
Report    FINAL REPORT  ·  casualty 1  ·  casualty_131412  ·  run-20261021-131414
Report    Ocular: OPEN  ·  Verbal: NORMAL  ·  Motor: ABNORMAL  ·  ocular from motor prompt 1
Report    Trauma (DGX): Torso-Front BURN, Leg-Left OPEN  ·  2 frame(s) from 1 segment(s)
Report    Regions: Head NONE  ·  Torso-Front BURN  ·  Torso-Back NOT SEEN  ·  ...  ·  Leg-Left OPEN
Priority  Evacuation priority: 3 PRIORITY  ·  delayed treatment  ·  rule 3
```

### What it leaves behind

Every casualty gets a folder **a person can read**, step by step:

```text
casualty_131412__20261021_131412/
├── README.txt                       ← start here: results, second-by-second timeline, every file explained
├── gate3_submission.md              the Command Post requests, in the order to send them
├── final_report.json                the rover's results + the DGX's injury verdict
├── icd_assessment.json              the request bodies (ICD 6.4), not sent
├── decision.json                    the whole verdict record
├── 1_posture/                       posture video, result, the 2 pictures sent to the DGX
├── 2_motor_prompt_1/                what was said, the response video, obeyed or not
├── 3_eyes_during_motor_prompt_1/    the eye video, eye crops, OPEN / CLOSED
├── 4_verbal_prompt_1/               the audio at every cleaning stage → exactly what Whisper heard
│                                    → the transcript → the language model's answer
├── 5_motor_prompt_2/ 6_verbal_prompt_2/ 7_movement_check/      when they ran
└── raw/                             the programs' own records
```

And **every prediction as its own ICD report**, exactly the JSON body the Command Post takes, in
`~/teleops/reports/` (casualties numbered 1, 2, 3 … in the order they are assessed):

```text
reports/casualty_01/
├── 01_alertness_motor.json           {"casualty_id": 1, "team": …, "system": …, "type": "alertness_motor",
├── 02_alertness_ocular.json            "value": 1, "time_ago": 10}
├── 03_alertness_verbal.json
├── 05_trauma_torso_front.json        the DGX's injuries, when its verdict comes
└── 11_evacuation_priority.json
```

`./rover.sh server`, in a second terminal, shows each report the moment it is written, exactly as stored, its JSON
coloured like an IDE.

> [!IMPORTANT]
> Nothing is sent to the challenge server by this code. The reports, `gate3_submission.md` and `icd_assessment.json` are written
> for the team to send.

### The system

```mermaid
flowchart LR
    subgraph NX["Jetson Orin NX · container teleops_humble"]
        CAM["Camera source<br/>one feed, many users"] --> AT["<b>Audio_Thread.py</b><br/>controller · verbal · motor<br/>report · priority"]
        CAM --> TT["<b>Trauma_Thread.py</b><br/>body pictures · eyes<br/>HTTP :9843"]
        AT <--> PW["Pose worker<br/>YOLO11m-pose"]
        TT <--> OW["Ocular worker<br/>face + eye models"]
        AT --- TT
    end
    FCB["FCB camera"] --> CAM
    PICO["Pico<br/>8-mic array"] --> AT
    AT --> SPK["Speaker"]
    MAV["MAVROS<br/>RC mode switch"] <-->|"mavros_bridge.py"| AT
    LX["lidar_xyz<br/>face pixel → x y z"] <-->|"steering"| AT
    TT <-->|"pictures out<br/>verdict back"| DGX["<b>DGX</b><br/>injury model"]
```

| Equipment | Used for |
|---|---|
| Jetson Orin NX, 16 GB | Everything on the rover; the models run on its GPU |
| Sony FCB camera on an Oppila LVDS-USB3 board | Posture, arm raise, eyes, the pictures for the injury model |
| Pico (RP2040) 8-microphone array | The casualty's answer: 8 channels, 16 kHz, 24 bit |
| USB speaker | The spoken prompts |
| Pixhawk CubeOrange+ with MAVROS | The flight mode: the pilot's RC switch |
| Blickfeld 3D LiDAR *(optional)* | Sitting support; the face's 3D position for `--steer` |
| DGX | The injury model, over Wi-Fi |

---

## Quick start

On the rover, everything starts from `~/podman_rover` (the launchers check the camera, Pico, GPU and ports
first; see [`ENVIRONMENT.md`](ENVIRONMENT.md#4-launchers-not-in-this-repo)):

```bash
./rover.sh --flip --fcbros            # the mission: waits for GUIDED, camera from fcb_jazzy
./rover.sh                            # the same, opening the camera directly (fcb_jazzy stopped);
                                      # --flip here: read the note in Known limits first
./rover.sh --audio-bypass             # one casualty right now, no RC needed
./rover.sh load  /  unload            # keep the models loaded between runs / free them
./rover.sh server                     # a 2nd terminal: the ICD reports, live, exactly as stored
./rover.sh ... --dry-run              # only the checks and the exact command
```

No hardware at all? A recorded clip and a recorded 8-channel take stand in for the camera and the microphones:

```bash
python3 Audio_Thread.py --bypass --trauma --source file --device data/test_clip.mp4 \
        --verbal-wav data/test_take.wav --no-speaker --port 8095
```

On the DGX, the receiver pulls the pictures and sends its verdict back:

```bash
python dgx_trauma_live.py --ip <NX-IP>       # the NX's trauma server, port 9843
```

> [!WARNING]
> **The camera board needs a power cycle after its stream closes.** On the Oppila board, once the video stream
> is closed, the next open gets no frames until the camera's 12 V is switched off and on. With `--fcbros`,
> `fcb_jazzy` keeps the stream open, so the pipeline can start and stop freely. With the direct camera, every
> new start needs a power cycle first.

---

## What's new

<details open>
<summary><b>2026-10-22</b></summary>

- **ICD reports.** Every prediction is its own file, exactly the ICD 6.4 `POST /api/assessment` body and nothing
  else, in `~/teleops/reports/casualty_NN/`, named in sending order. `casualty_id` counts 1, 2, 3 … in the order
  casualties are assessed (a restarted pipeline goes on counting). `time_ago` runs from the moment each thing was
  observed (the arm held, the end of the kept take, the last eye frame with a face, the last picture sent).
- **`./rover.sh server`** (`server.py`): the reports, live, in another terminal or from another machine. The
  pipeline hosts them read-only on port **9865**.
- **No JSON on the console.** Only status and predictions; one line names the reports written.
- **Ports:** the trauma server the DGX pulls from is now **9843** (was 8090); the reports **9865**.
- **`lidar_xyz/`, the `--steer` service.** Turns the casualty's face pixel into a 3D position from the Blickfeld
  LiDAR, on `/teleops/face_pixel` → `/teleops/face_xyz` and over HTTP on port 8099. Tested on recorded bags.
- **Steering falls back to the body.** No face but a person: the microphones aim at the middle of the shoulders
  instead of straight ahead. One clear console line per take: `RECEIVED ... STEERING` or
  `DEFAULT, NOT STEERING - <why>`.
- **Newer verbal chain:** Whisper LoRA **v9ep7**, primed with the question (`verbal.dir: verbal_gated` only).
- **Verbal files in the run folder:** each take's processed stages also appear in
  `recordings/<run>/verbal/<casualty>/` (hard links, no extra space).

</details>

<details>
<summary><b>2026-10-21</b></summary>

- **The casualty flow** (now the default): posture first, then motor and verbal take turns 2 s apart; a second
  verbal round that is cancelled the moment take 1 comes back NORMAL; the movement check judged 2 s after the
  last response. The trauma pictures come from the motor task (the frames where the pose model sees the most of
  the body, cropped to the person), so there is no second camera angle. `--verbal-first` keeps the old order.
- **Ocular alertness:** SCRFD face detector + ResNet-18 / DeiT-Tiny eye ensemble in its own process; searching
  around the last face made it 3.5× faster.
- **Evacuation priority** by the challenge rules, printed rule by rule with YES / NO.
- **REPORT and FINAL REPORT** on both consoles; the DGX posts its verdict back (`POST /verdict`).
- **Command Post files:** the ICD 6.4 request bodies and `gate3_submission.md`, in the order to send them.
- **Readable casualty folders** with a `README.txt`, numbered step folders and every audio stage; older folders
  converted.
- **Verbal:** the fine-tuned Whisper base.en LoRA and LFM2.5-350M triage model replace stock Whisper and Qwen.
- **No more recording the whole time:** only each step records, while it runs (a run left idle had recorded
  42 minutes of video).
- **Person check:** at least 10 confident keypoints in 2 frames (an empty office chair was taken for a person).
- **Timing log** for every run (`timings.py`).

</details>

<details>
<summary><b>2026-10-20</b></summary>

- **Terminal RC:** `G` / `M` / `Q` drive the modes, with MAVROS or without it ("DUMMY flags").
- **Pico driver hardening:** write timeouts, a stream deadline, a soft reset between takes, overflow warnings;
  a hung Pico can no longer freeze a run.
- **Microphone 7 is left out** (not fitted on purpose).
- **The model server reloads** when the code changes; Ctrl-C no longer looks like a dead server.
- **The language model always lists the injuries**, for every take with words in it.

</details>

---

## Repository map

```text
├── Audio_Thread.py          the main program: modes, the casualty flow, the verdict, the reports
├── utils-audio_thread.py    the verbal + motor runners, the camera adapter for the motor code (loaded by path)
├── casualty_flow.py         the casualty flow's schedule
├── audio_tests.py           the bench and smoke test modes
├── Trauma_Thread.py         body pictures for the DGX, eye windows, the HTTP server, its own modes
├── checks.py                start-up checks, opening the camera, watchdogs, the mode subscription
├── frame_sources.py         camera sources: FCB direct, ROS topic, V4L2, video file
├── rc.py  steer.py          the modes (RC + terminal keys) · aiming the microphones at the face
├── report.py  priority.py   the REPORT, the FINAL REPORT, the evacuation priority rules
├── icd.py  gate3_submission.py   the ICD reports (~/teleops/reports), their host (:9865), gate3_submission.md
├── server.py                the reports, live and coloured (./rover.sh server; standard library only)
├── casualty_folder.py       the readable casualty folder
├── loader.py  warm*.py      the model list and memory check, the model server
├── run_store.py  timings.py the run folder, the timing log
├── colorize.py  countdown.py  suggest.py   console colours, countdowns, "did you mean" for flags
├── mavros_bridge.py         MAVROS topics between the rover's DDS network and the pipeline's
├── gallery.py  person_detector.py  segmenter.py  region_view.py  vocab.py  trauma_config.py  sapiens_fp4.py
│                            the trauma gallery (old order and trauma-only modes)
├── docker/cyclonedds_net.xml   DDS profile for mavros_bridge.py's rover side (read at this path)
├── fcb_manipulator/fcb_base_driver/   the second FCB camera driver (--fcb-driver manipulator)
├── ocular/                  the eye check
├── triage/
│   ├── config.yaml          every verbal + motor setting (which verbal chain, timings, thresholds)
│   ├── verbal_runner.py     the verbal takes: prompt, record, process, round 2, cancel
│   ├── verbal/              the verbal chain in use · mic8.py runs ON the Pico
│   ├── verbal_gated/        the audio team's newer chain (direction gate), selectable
│   ├── motor/ma/            pose, posture, arm raise, cross arms, motion, sitting support, LiDAR
│   └── pose_eval/           the tuned posture / motion / cross-arms rules
├── lidar_xyz/               the --steer service, its client, check and calibration
├── tests/                   checks that need no hardware
├── rover_tools/             costmap_view.py (Nav2 costmap viewer) · fcb_zoom.py (FCB zoom over VISCA)
├── requirements.txt
└── ENVIRONMENT.md           container, hardware, weights, networks, launchers
```

The code finds its parts by relative path: keep this layout, and put the weights where
[`ENVIRONMENT.md`](ENVIRONMENT.md#5-model-weights-not-in-this-repo) says.

---

# Technical reference

## 1. Architecture

### Processes and threads

| Unit | Runs as | Role |
|---|---|---|
| `Audio_Thread.py` | Main process | `AudioController`: follows the mode, assesses one casualty at a time (`_assess_flow`, or `_assess_verbal_first`), writes the decision, report and priority |
| `Trauma_Thread.py` | Same process | `TraumaThread`: the casualty's trauma run (`add_frames`), the ocular windows, `ThreadingHTTPServer` on 9843, the `/verdict` listener. Also runs alone with its own modes |
| Camera source (`frame_sources.py`) | Thread | Reads the camera, turns every frame upright (`ccw90`, or `cw90` with `--flip`) and fans it out; a slow user skips frames, never blocks the others |
| `FeedSource` (`utils-audio_thread.py`) | Thread | Buffers the motor task's frames on its 1/fps cadence, resized to a 1280 long side (max 300), so inference can lag without losing frames |
| Pose worker (`triage/motor/ma/pose_worker.py`) | Process, GPU | YOLO11m-pose over shared memory; its own process keeps the speech models from slowing it (7–8 → 13 frames/s) |
| Ocular worker (`ocular/worker.py`) | Process, GPU + CPU | SCRFD on the CPU, the eye ensemble on the GPU; newest frame only, max 15 frames/s |
| Verbal processing | Threads, GPU | Each take is processed while the next step runs |
| Motor verdict | Thread | `_motor_final`, started right after motor round 1 starts |
| `lidar_xyz/box_xyz.py` | Own container *(optional)* | Answers `/teleops/face_pixel` with `/teleops/face_xyz`; HTTP on 8099 |
| Reports host (`icd.serve_reports`) | Thread | The ICD reports, read-only, on port 9865 (`server.py` reads them) |
| `warm.py` | Process *(optional)* | The model server: keeps models loaded between runs; restarts once when the code is newer |
| `mavros_bridge.py` | Process *(optional)* | Bridges MAVROS between the rover's DDS network and the pipeline's loopback one |

<details>
<summary><b>Import graph</b></summary>

```text
Audio_Thread ── checks ── frame_sources ── fcb_base_driver (~/fcbbbb or fcb_manipulator/)
   │             └─ rc, steer, countdown, colorize, run_store, timings, loader
   ├─ utils-audio_thread (by path) ── triage/triage.py, triage/verbal_runner.py ── triage/<verbal.dir>/audioPipe ...
   │                                  └─ triage/motor/ma (pipeline, pose → pose_worker, raisearm, crossarms, motion,
   │                                                     support, lidar_support → lidar3d, store) ── triage/pose_eval
   ├─ casualty_flow, report, priority, icd, gate3_submission, casualty_folder
   ├─ audio_tests (test flags only)
   └─ Trauma_Thread ── ocular/watch → ocular/worker → ocular/eyes, scrfd
                    └─ gallery, person_detector, segmenter, region_view, vocab, trauma_config, sapiens_fp4
```

</details>

## 2. The casualty flow

`casualty_flow.py` (`CasualtyFlow.run`) schedules the steps; `utils-audio_thread.MotorFlow` drives the motor task
and `triage/verbal_runner.Verbal` the verbal one (`open`, `take(n, cancel)`, `close`). Times are the worst case
(lying, not obeyed, verbal not NORMAL); the prompts are 5.59 s (motor) and 6.43 s (verbal).

| Time | Speaker / microphones | Camera / GPU |
|---|---|---|
| 0–2 s | **Posture**: vote over 2 s | 2 posture pictures → the DGX |
| 2.0–7.6 s | **Motor prompt 1** | Ocular window opens |
| 7.6–12.6 s | | **Response 1** (5 s). Obeyed → NORMAL, 2 arm pictures → the DGX, the trauma run closes |
| 9.6–16.0 s | **Verbal prompt 1** | |
| 16.0–25.4 s | **Take 1** (8 s) | Take 1 processing |
| 27.4–33.0 s | **Motor prompt 2** (not obeyed only) | Response 2 → movement check judged 2 s later |
| 35.0–41.4 s | **Verbal prompt 2** (take 1 not NORMAL, or not known yet) | Take 1 NORMAL meanwhile → round 2 cancelled |
| 41.4–50.8 s | **Take 2** | |
| ~67 s | **Verdict** → `decision.json`, REPORT, PRIORITY, "Recording completed", MANUAL | |

| Rule | Detail |
|---|---|
| A person | A pose box with ≥ 10 of 17 keypoints at confidence ≥ 0.5, in at least 2 of 8 frames 0.2 s apart (`PRESENCE_*`) |
| Motor NORMAL without a prompt | Standing, or sitting without support |
| Obeyed | A hand clearly above the head, the arm fairly straight, held 1.0 s (gaps ≤ 0.2 s), within 5 s after the prompt ends |
| Movement check | Optical-flow slight-motion detector on the response windows; `Motion.settle` judges at a deadline on the frames checked by then |
| Kept verbal result | The first NORMAL take, else the last |
| Trauma pictures | 2 posture frames + 2 of the held arm when obeyed: most visible keypoints, cropped to the pose box (`select_boxed`), sent as soon as known |
| Ocular window | Motor prompt 1 + its response; with no motor prompt, verbal prompt 1 |

Measured on the NX with the real models and recorded material: standing + silent ~30 s, sitting + obeyed 31 s,
sitting + not obeyed 38–51 s. `tests/casualty_flow_check.py` reproduces the plan's six cases within 0.2 s.

**The old order** (`--verbal-first`): 2 verbal takes, then the motor task, with trauma angle 1's 10 s clip beside
them through the gallery; a verbal result that is not NORMAL (or `--trauma`) → MANUAL → **Change**: the pilot
drives to angle 2, GUIDED → angle 2's clip → the run closes → Travel.

## 3. The tasks

### 🗣️ Verbal: `triage/verbal_runner.py`, `triage/verbal/`

```mermaid
flowchart LR
    R["8-mic take<br/>16 kHz · 24 bit"] --> W["WPE<br/>dereverb"] --> G["GSC<br/>beamformer"] --> S["SepFormer<br/>speech"] --> M["RTF-MVDR"] --> WH["Whisper base.en<br/>LoRA"] --> L["LFM2.5-350M<br/>triage"] --> J["alertness<br/>+ injuries"]
```

- **Prompt:** `prompt_ambulatory.wav`, *"Describe your injuries, be specific about locations and tell us as much as
  you can."* Editing `prompt_ambulatory.txt` regenerates the WAV with gTTS, which needs the internet.
- **Recording:** the Pico over USB serial (VID `0x2E8A`, MicroPython raw REPL, `mic8.stream()`), 8 s per take. A
  silent channel is dropped automatically (it would make WPE singular); microphone 7 is ignored (`verbal.ignore`).
- **Chain in use** (`verbal.dir: verbal`): WPE (taps 10, delay 3, 3 iterations) → GSC toward straight ahead or the
  face → SepFormer → RTF-MVDR → Whisper base.en LoRA (temperature 0, beam 5; segments with a compression ratio
  above 2.4 are dropped, so silence gives an empty transcript) → LFM2.5-350M (bf16; step 1 the alertness, step 2
  the injury regions and types) → `{verbal_alertness, injury_regions, injury_types}`.
- **The newer chain** (`verbal.dir: verbal_gated`): adds a **direction gate** (`srp_gate.py`: sound from the steering
  direction ±15° for ≥ 1 s, else ABSENT with no Whisper or LFM), a second MVDR, a 100 Hz high-pass + de-esser, and
  Whisper LoRA v9ep7 primed with the question. Installed, not in use.
- **Every stage is saved**: the 8-channel recording, after WPE, after GSC, after SepFormer, the exact Whisper input,
  the transcript, and each LLM step's input and raw reply (`llm_answer.json`).

### 🎯 Steering the microphones: `steer.py`, `lidar_xyz/`

With `--steer`, before every take the face pixel (the mean of the nose, eye and ear keypoints) goes out on
`/teleops/face_pixel`. `lidar_xyz/box_xyz.py` projects the LiDAR points into the camera (`EXTRINSICS.yaml`), finds the
depth of the points near that pixel and answers on `/teleops/face_xyz` with the point on the pixel's own ray at that
depth. The beamformer (and the newer chain's gate) then looks there. No face but a person: the middle of the
shoulders. Anything missing: straight ahead, said in one yellow line.

### 💪 Motor: `triage/motor/ma/`

- YOLO11m-pose (imgsz 640, conf 0.25, keypoint conf 0.3), ByteTrack, a nearest-person lock (a switch needs 1.5×
  nearer for 2 s; lost after 1 s). Frames at a 1280 long side, processed at 15 fps (minimum 10).
- Posture vote over 2 s in 0.5 s windows → standing: NORMAL → sitting: support check (`support.py`, or the 3D LiDAR
  with `--lidar`) → otherwise the prompt.
- Arm raise (`raisearm.py`), or cross arms (`crossarms.py`, `prompt.test: cross_arms`, needs RTMW hands).
- `store.py` writes each step's `frames.avi` in a thread; `replay.py` re-runs a saved casualty with other settings,
  `render.py` draws the annotated videos.

### 👁️ Ocular: `ocular/`

SCRFD `det_10g` finds the largest face (after the first, only around it: ~95 ms instead of ~330 ms) → face area
gate 4,000–30,000 px² → an eye strip aligned to the head's roll → 224×224 → ResNet-18 + DeiT-Tiny, temperature
calibrated → open / closed / unsure. Vote: ≥ 40 % closed → CLOSED, ≥ 40 % open → OPEN, mixed → OPEN (blinking);
fewer than 10 face frames → NOT TESTABLE. It never changes the other results (`OCCULAR_MUST = False`).

### 🩹 Trauma: `Trauma_Thread.py`

- **Casualty flow:** the motor task's pictures, as segments of the casualty's run; no gallery models.
- **Old order and trauma-only modes:** 10 s angle clips (one frame every 2.5 s) → person finder (Sapiens2 0.8B FP4,
  or YOLOE-11L with `--yoloe`) → crop → Sapiens2 7-region segmenter → blur / off-body / shadow gates → 2 crops per
  segment (max 1 per side).
- **The DGX** pulls everything over HTTP and posts its verdict back.

## 4. Report, priority and the Command Post

### Evacuation priority: `priority.py`

DTC Finals rules, Appendix 10.1, Tables 9b and 10, applied literally:

| Priority | When |
|:-:|---|
| **1 URGENT** | Unresponsive: motor ABSENT **and** verbal ABSENT, not deceased |
| **2 URGENT** | Abnormal alertness: motor ABNORMAL **and** verbal ABNORMAL |
| **3 PRIORITY** | Normal alertness (neither of the above) and not ambulatory |
| **4 ROUTINE** | Ambulatory (posture standing) or deceased |

"Deceased" is never set: it needs respiration, which isn't measured. A mixed casualty (e.g. motor ABSENT, verbal
ABNORMAL) counts as normal alertness, as the definitions say; a NOT TESTABLE input is marked `incomplete`.

### Request values: `icd.py` (ICD Rev 4, §6.4)

Each result becomes one `POST /api/assessment` body: `{casualty_id, team, system, type, value, time_ago}`.

| `type` | Values |
|---|---|
| `alertness_ocular` | 0 open · 1 closed · 2 not testable |
| `alertness_verbal`, `alertness_motor` | 0 normal · 1 abnormal · 2 absent · 3 not testable |
| `trauma_<region>` (head, torso front / back, each arm, each leg) | 0 amputation · 1 open · 2 closed · 3 burn |
| `evacuation_priority` | 1 · 2 · 3 · 4 |

Verbal "ABSENT/NOT TESTABLE" is sent as ABSENT (2): NOT TESTABLE is only for an injured mouth, jaw or throat.

**The reports** (`icd.write_reports`): one file per prediction, exactly that body, in
`~/teleops/reports/casualty_NN/<order>_<type>.json`, `<order>` = the sending order (`01` motor, `02` ocular,
`03` verbal, `04`–`10` the regions head to left leg, `11` priority; a 2nd injury type on one region: `…_2.json`).
Each field once per casualty, an injury once per region + type.

| Field | How |
|---|---|
| `casualty_id` | The casualties numbered 1, 2, 3 … in the order assessed: the folder `casualty_NN` is reserved at the start, so a restarted pipeline goes on counting. Empty `~/teleops/reports` before a real run (the ICD allows 0–99) |
| `time_ago` | Whole seconds from the observation to when the file is written (its mtime): motor = the arm held, the last response window's end, or the posture; verbal = the end of the kept take; ocular = the last eye frame with a face; trauma = the last picture sent; priority = the later of motor and verbal. Sent later: add the seconds since |
| `team`, `system` | From the environment `DTC_TEAM` / `DTC_SYSTEM` (placeholders `TEAM` / `UGV_1`) |

**When:** motor, verbal, priority and the injuries the casualty named at the verdict; the DGX's injuries when its
verdict comes; ocular at the verdict, or at the last angle when more pictures follow. The casualty folder keeps
`icd_assessment.json` (with `assessed_at`) and `gate3_submission.md`, which lists them in sending order.

### The FINAL REPORT: `report.py`

```mermaid
sequenceDiagram
    participant NX as NX (rover)
    participant DGX as DGX
    DGX->>NX: GET /runs and the crops, as they appear
    Note over NX: verdict: REPORT + priority
    NX-->>DGX: its half, as nx_report on /runs
    Note over DGX: injury model, region by region
    DGX->>NX: POST /verdict, its half
    Note over NX,DGX: whichever half arrives second prints the FINAL REPORT on both consoles
```

The DGX waits up to 240 s for the rover's half. A casualty with no pictures sent has no FINAL REPORT.

## 5. Configuration

| Where | What |
|---|---|
| UPPER_CASE constants at the top of each file | e.g. `utils-audio_thread.py`: `VERBAL_RECORD_S` 8, `VERBAL_ATTEMPTS` 2, `MOTOR_RESPONSE_S` 5, `FEED_STALL_S` 5, `PRESENCE_*`, `TRAUMA_POSTURE_FRAMES` 2, `TRAUMA_OBEYED_FRAMES` 2, `MOVEMENT_GRACE_S` 2. `casualty_flow.py`: `GAP_S` 2. `Trauma_Thread.py`: `PORT` 9843, `SOURCE`, `FCB_DRIVER`. `checks.py`: `RECORD_FEED` False |
| `triage/config.yaml` | Every verbal and motor setting; `verbal.dir` picks the chain. One-run override: `--set motor.timing.response_s=6` |
| `ocular/config.yaml` | The eye check: `enabled`, the area gate, the vote, the weight folders |
| Environment | `TELEOPS_HOME` (data root, `/data` in the container) · `DTC_TEAM` / `DTC_SYSTEM` (in the request bodies) · `PIPELINE_MODELS_DIR` / `PIPELINE_DEVICE` · `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1` (nothing downloads) · `TELEOPS_DEBUG` · `NO_COLOR` |

## 6. Command-line flags

<details>
<summary><b><code>Audio_Thread.py</code> flags</b></summary>

| Flag | What it does |
|---|---|
| *(none)* | Rover mode: Travel → GUIDED → Stand-By → verdict → MANUAL |
| `--bypass`, `--test` | One casualty now, then exit (no MAVROS); with `--trauma`, Trauma_Thread too |
| `--smoke` | No models, camera or ROS: `g` / `m` / `q` |
| `--smoke_mic` | Like `--smoke`, listening on the Pico (8 levels per second) |
| `--smoke_ros`, `--ros` | The real `/mavros/state` instead of the keyboard |
| `--verbal-first` | The old order |
| `--trauma` | Old order: always the angles. Bypass / test: load Trauma_Thread |
| `--skip-audio`, `--audio-dummy` | No verbal task / a stand-in that only counts down |
| `--skip-motor`, `--skip-ocular`, `--skip-trauma`, `--skip-gallery` | Leave a task out |
| `--source fcb\|ros\|v4l2\|file`, `--device`, `--fcbros`, `--fcb-driver fcbbbb\|manipulator`, `--image-topic`, `--fallback-source` | The camera |
| `--flip` | Every frame turned 180° more (folded into the upright turn, no extra cost) |
| `--no-speaker` | Prompts printed, their time waited |
| `--verbal-wav a.wav [b.wav]` | Recorded 8-channel takes instead of the Pico |
| `--steer` | Aim the microphones at the face |
| `--lidar`, `--support` | The 3D LiDAR decides sitting support / force the answer |
| `--port N` | The trauma server's port (9843) |
| `--clip-sec`, `--clip-every`, `--angles`, `--yoloe` | Old-order trauma angles |
| `--set key=value` | One `triage/config.yaml` override |
| `--preload` | Only load the models these flags need |

`Trauma_Thread.py` has its own modes (`--bypass`, `--test`, `--manual`, `--smoke`, `--smoke_ros`,
`--smoke-camfeed`) and every gallery setting as a flag (`--help`).

</details>

## 7. Test modes

Through the launcher, `./rover.sh <flags>`:

| Mode | Runs | Models | Camera | Pico | MAVROS | What happens |
|---|---|:-:|:-:|:-:|:-:|---|
| *(none)* | Audio + Trauma | ✓ | ✓ | ✓ | ✓¹ | The mission |
| `--audio-bypass` / `--audio-test` | Audio (+ Trauma with `--trauma`) | ✓ | ✓ | ✓ | | One casualty now |
| `--smoke_ros` | Audio + Trauma | | | | ✓ | RC check: GUIDED → "Listening..." + one test angle |
| `--audio-smoke` | Audio | | | | | Keys G / M / Q only |
| `--audio-smoke-mic` | Audio | | | ✓ | | Really listening on the Pico |
| `--audio-smoke-ros` | Audio | | | | ✓ | GUIDED → "Listening...", MANUAL → stop |
| `--trauma-smoke` | Trauma | | | | | Test crops published once |
| `--trauma-smoke-ros` | Trauma | | | | ✓ | Each GUIDED = one test angle |
| `--trauma-bypass` | Trauma | ✓ | ✓ | | | Angle 1 now, `G` for each next |
| `--trauma-test` | Trauma | ✓ | ✓ | | | Every angle back to back |
| `--smoke-camfeed` | Trauma | | ✓ | | | One camera frame, served like real crops |
| `--manual` | Trauma | YOLOE | ✓ | | opt. | Pictures by hand: Enter, the web button or any RC mode change |

¹ Without MAVROS the terminal keys drive the modes.

Handy combinations: `--dummy` (audio faked, no motor) · `--audio-bypass --skip-audio` (motor alone, ~1.6 GB) ·
`--dry-run` · `--load`.

**Tests that need no hardware** (`tests/`):

| Test | Checks |
|---|---|
| `casualty_flow_check.py` | The flow's schedule: the plan's six cases (standing / lying, obeyed / not, verbal NORMAL / not), within 0.2 s |
| `motion_settle_check.py` | `Motion.settle` judges at its deadline and drops the rest of the queue |
| `motion_parallel_check.py` | The parallel motion detector matches the validated one, and how much faster it is |
| `pico_sim.py` + `pico_sim_test.py` | A fake Pico against `pico_driver.py`: normal takes, an old take still streaming, buffer overflows, a stream that never starts, the stopped take |

## 8. Fallbacks and failure handling

| Area | What fails | What the pipeline does |
|---|---|---|
| 📷 Camera | Can't open | Tries `--fallback-source` (the launchers set none, so the two camera modes never fight) |
| | Opens but sends nothing | Warns after 15 s and keeps waiting; steps needing frames end after a 5 s stall → NOT TESTABLE |
| | Held by another program | The launcher stops before starting and names the holder |
| 🎛️ Mode | No MAVROS | "DUMMY flags": the keys G / M stand in for the RC (said once) |
| | `/mavros/set_mode` unavailable | "pilot must set MANUAL"; the flow goes on |
| 🎙️ Audio | No Pico | Each take fails in red; verbal NOT TESTABLE; motor and eyes go on |
| | Pico hangs | Timeouts end the take with a message; unplug and replug the Pico |
| | A silent microphone | Dropped before WPE |
| | Silence / Whisper repeating itself | Empty transcript → ABSENT (sent as 2) |
| | Take 1 NORMAL during round 2 | Round 2 cancelled at once |
| | No speaker | Prompts printed, their time waited |
| 🎯 Steering | No face | The shoulders instead; no person → straight ahead |
| | No answer in 1 s, nobody listening, an unbelievable position, no LiDAR points | Straight ahead for that take: `DEFAULT, NOT STEERING - <why>` |
| 💪 Motor | No person | NOT TESTABLE, no motor prompts; verbal at once |
| | Below 10 fps | A warning; the result may be NOT TESTABLE |
| 👁️ Eyes | No face, or the worker fails | NOT TESTABLE; nothing else changes |
| ⚙️ System | GPU missing | Refuses to start (`--allow-cpu` runs anyway, very slowly) |
| | Not enough memory | The Loader warns with the biggest programs; with no swap the run may be killed |
| | Weights missing | Every missing file listed; exit 2 |
| | Code changed under the model server | It restarts once |
| | DGX verdict never comes | The NX waits; the DGX waits 240 s for the rover's half |
| | Mistyped flag | Stops at once with the closest flag and the corrected command |
| | Any setup problem | `ERROR: ... / fix: ...`, exit 2 |
| | Ctrl-C / `Q` | Once: the open casualty closes, pictures still served. Twice: exit |

## 9. Files it writes

Under the data root (`/data` in the container = `~/teleops/data` on the rover):

| Path | Contents |
|---|---|
| `recordings/<date_time>/` | One folder per run, never overwritten: each step's video and audio take while it records, `images/` (everything sent to the DGX), `verbal/<casualty>/` (processed takes, hard links), `run.json`, `timings.jsonl` |
| `triage_runs/<casualty>__<time>/` | The readable casualty folder (above). Convert old ones: `python3 casualty_folder.py convert /data/triage_runs` |
| `frame_extraction_sessions/run-<stamp>/` | The trauma runs the DGX pulls (+ `frame_extraction_archive/`) |
| `~/teleops/stdout/debug_<stamp>.txt` | Every console line with its time, debug details included. `python3 timings.py report <run folder>` adds the timing section |

## 10. Interfaces

<details>
<summary><b>ROS topics and services</b></summary>

| Topic / service | Type | Direction |
|---|---|---|
| `/mavros/state` | `mavros_msgs/State` | MAVROS → the pipeline (the mode) |
| `/mavros/set_mode` | `mavros_msgs/SetMode` (service) | The pipeline → MAVROS (MANUAL after a casualty) |
| `/mavros/statustext/send` | `mavros_msgs/StatusText` | The pipeline → the ground station |
| `/teleops/operator` | `std_msgs/String` | The pipeline → a pilot display |
| `/fcb_driver/image_raw/compressed` | `sensor_msgs/CompressedImage` | `fcb_jazzy` → the pipeline (`--fcbros`) |
| `/bf_lidar/point_cloud_out`, `/bf_lidar/imu_out`, `/tf_static` | `PointCloud2`, `Imu`, `TFMessage` | The LiDAR → the motor task (`--lidar`), `lidar_xyz` |
| `/teleops/face_pixel` → `/teleops/face_xyz` | `geometry_msgs/PointStamped` | The pipeline ↔ `lidar_xyz` (`--steer`; frame `fcb_camera_upright_optical_frame`) |
| `/frame_extraction/trigger` | `std_msgs/String` | Any → Trauma_Thread (standalone `--trigger ros`) |

Nodes: `teleops_audio`, `teleops_audio_smoke`, `frame_extractor`, `frame_extractor_trigger`, `triage_lidar_support`,
`teleops_face_steer`, `teleops_mavros_bridge(_net)`. Each module starts `rclpy` only if it isn't up yet, and shuts it
down only if it started it.

</details>

<details>
<summary><b>HTTP: the trauma server (port 9843), the reports (port 9865) and lidar_xyz (port 8099)</b></summary>

| Request | Answer |
|---|---|
| `GET /runs` | Every run: segments, state, `casualty`, `casualty_id`, and `nx_report` once the verdict is in |
| `GET /status` | The trauma controller's status (`{"loading": true}` while the models load) |
| `GET /<run>_sNN/gallery_manifest.jsonl`, `GET /<run>_sNN/<run>/<crop>.jpg` | A segment's manifest and crops |
| `POST /verdict` | The DGX's injury verdict for a run (starts the FINAL REPORT) |
| `GET /manual`, `POST /capture`, `POST /next` | The `--manual` page and its buttons |
| `GET /camfeed.jpg` | `--smoke-camfeed`'s frame |
| `GET /trigger?kind=..&state=..` | Standalone HTTP trigger |
| `:9865` `GET /reports` | The ICD reports: casualty, file, mtime, size |
| `:9865` `GET /reports/casualty_NN/<file>.json` | One report, its bytes exactly as stored |
| `lidar_xyz` `GET /xyz?u=&v=`, `/box?x1=&y1=&x2=&y2=`, `/target`, `/persons`, `/status` | A pixel or box → x y z in camera, LiDAR and array axes; the current casualty (`detect` mode) |

</details>

## 11. Known limits

- A take takes ~16.5 s to process alone, up to 33 s beside the motor rounds.
- The LFM2.5 model has answered "No Region" to "My right leg is hurt".
- Respiration isn't measured, so "deceased" is never set.
- The Oppila camera board needs a 12 V power cycle after its stream closes (above).
- All models need ~8–10 GB of the NX's 16 GB, shared by CPU and GPU, with no swap.
- `lidar_xyz` is tested on recorded bags only, not live. Its calibration holds for the 2026-10-21 camera mount at 1×
  zoom, and it expects the pixels of the `cw90` turn of the ROS image: teleops' frame with `--fcbros --flip`, or the
  direct camera **without** `--flip`.
- Per `lidar_xyz`'s own check on saved frames, the direct camera's picture is the ROS one turned 180°, so
  **`--flip` with the direct camera gives an upside-down frame** (the 2026-10-21 20:48 run found no person). Check
  a saved frame before relying on `--flip` with the direct camera.

---

<div align="center">

[`ENVIRONMENT.md`](ENVIRONMENT.md) · [`requirements.txt`](requirements.txt)

</div>
