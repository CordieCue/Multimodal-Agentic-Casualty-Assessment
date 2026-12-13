# PIPELINE.md — the Tele-Ops casualty pipeline, complete working context

Written 2026-10-22 for another Claude (or engineer) who must understand, operate, debug or change this pipeline
without the conversation history behind it. It describes the code **as it is on the NX in `~/teleops` on
2026-10-22**, verified against the code, not copied from older docs. Where an older document says something
different, this file is the newer truth (section 18 lists which docs are stale where).

Conventions in this file:
- `NX` = the rover's on-board computer (Jetson Orin NX, a rover host, user `rover1`). `DGX` = the DGX Spark that
  runs the trauma VLM (user `uas`).
- `file.py:Thing` = a symbol in a file under `~/teleops` unless another root is given.
- "the user" = the person operating this rover and directing the work; their rules are in section 16. Read them
  before you touch anything.

---

## Contents

0. One-screen summary
1. What the pipeline is for (the simulated triage challenge, Gate 3)
2. Hardware
3. Software layout (NX, DGX, containers)
4. Networks, IP addresses and ports
5. Launching: rover.sh → Teleops.sh → Audio_Thread.sh → run_lib.sh → humble.sh / the warm process
6. Runtime architecture: processes, threads, modes
7. One casualty, step by step (the casualty flow)
8. The tasks in detail: motor, verbal, ocular, trauma, priority, Lazy Assessment
9. ICD reports, server.py and IRIS (on the DGX)
10. The DGX side: run_vlm (dgx_trauma_live.py) and the trauma VLM
11. The console: colorize.py, ui.sh, the status box, what is shown and what is not
12. Files on disk (NX and DGX)
13. Configuration: every knob that matters, with its file
14. Testing and verification (sensor-free first)
15. Operating runbook and troubleshooting
16. Rules for working on this system (the user's)
17. Known issues, open items, planned work
18. Document index and what is stale
19. Glossary
20. Change log of 2026-10-22
21. Where to change what (a map for the next edit)

---

## 0. One-screen summary

- The autonomy (the mission `casualty_orbit6`, in **GUIDED**) or the pilot (RC, **MANUAL**) brings the rover (Ackermann
  UGV, Pixhawk/ArduRover) to each casualty. When the teleoperator switches the flight mode to **HOLD** (the RC's CH5
  middle; or presses **H** in the pipeline's terminal), the NX pipeline assesses the casualty
  automatically: **posture → motor test ("raise one arm") and verbal test ("describe your injuries") taking turns
  2 s apart → eyes (ocular) read during a prompt → evacuation priority**. Trauma frames (person crops) are sent to
  the **DGX**, which runs a fine-tuned **Qwen3.5-2B VLM** per body region and sends its injury verdict back.
- If **trauma is needed** (the casualty did not answer NORMAL *and* name an injury), the pipeline switches the
  vehicle to **MANUAL** ("Change"), the pilot drives to a **2nd angle** of the casualty and switches HOLD again;
  10 s of camera there (`--trauma-feed`, from the HOLD on) give 2 more trauma frames and a 2nd eye window. Then
  the casualty's trauma run closes, the DGX gives its final verdict, and the eyes are voted over every window. When
  the casualty is done the pipeline sets **GUIDED**: the mission drives to the next casualty.
  Meanwhile, from the posture on, the **main feed** (`--trauma-main-feed`, 10 s, in the background) sends its 4 best
  frames to the DGX whatever the answer said: the trauma is the **OR** of the casualty's answer and the DGX (a region
  both name keeps the answer's value).
- Every result becomes an **ICD Gate 3 JSON body** (`POST /api/assessment` format, **not posted yet**), **one per
  field per casualty**. They stay in the **NX's RAM** for the run and are served on **port 9865**; on the DGX,
  `~/receive/server.py` shows them live and `~/receive/iris.py` (**IRIS**) stores them with proof images in `~/icd`.
- **Ports never change** (each has one job): **9843** = NX → DGX stream (the DGX pulls the crops, GET only),
  **9821** = DGX → NX JSON (its trauma verdict), **9865** = NX reports → the DGX's `server.py` / IRIS.
- **IP addresses are never guessed. Each side names the OTHER:** on the NX `./rover.sh teleops ... --ip <DGX IPv4>`
  (**optional** since 2026-10-23: no `--ip` = no DGX); on the DGX `run_vlm / server.py / iris.py --ip <NX IPv4>`
  (required). A wrong address → STOP at once.
- Start (typical, NX `~/podman_rover`, DGX anywhere):
  ```bash
  # NX terminal 1 (the pipeline; --flip because the camera is mounted upside down on this rover)
  ./rover.sh teleops --flip --ip 192.168.1.106          # the DGX's address (DHCP: check hostname -I on the DGX)
  # DGX terminal 2 (optional: the ICD reports, live) and 3 (optional: IRIS, the database)
  python3 ~/receive/server.py --ip <NX IPv4>
  python3 ~/receive/iris.py --ip <NX IPv4>
  # DGX terminal (the trauma inference)
  run_vlm --ip 192.168.1.128                            # 192.168.1.128 = the NX's address today (DHCP: can change)
  ```
- Console rule: **every prediction / decision is shown ONCE** (Gate 3 accepts one report per field), and **a
  casualty's block ends with exactly one empty line**. No JSON on the console, ever.

---

## 1. What the pipeline is for

**The triage challenge, Systems Competition, Finals (rules: `docs/DTC.pdf`, 2026-09-11; on the DGX in
`~/.ignore_gate3_frame_extraction/docs/`), Gate 3 "Detailed Assessment".** For each casualty found, the team reports
(each optional, scored):

| Field (ICD `type`) | Values (ICD `value`) | Who produces it here |
|---|---|---|
| `alertness_ocular` | 0 OPEN, 1 CLOSED, 2 NOT_TESTABLE | NX, `ocular/` (eye classifier) |
| `alertness_verbal` | 0 NORMAL, 1 ABNORMAL, 2 ABSENT, 3 NOT_TESTABLE | NX, `triage/verbal*` (speech chain + small LLM) |
| `alertness_motor` | 0 NORMAL, 1 ABNORMAL, 2 ABSENT, 3 NOT_TESTABLE | NX, `triage/motor/ma/` (YOLO11m-pose) |
| `trauma_head`, `trauma_torso_front`, `trauma_torso_back`, `trauma_arm_right`, `trauma_arm_left`, `trauma_leg_right`, `trauma_leg_left` | 0 Amputation, 1 Open, 2 Closed, 3 Burn (only injured regions are reported) | DGX VLM (from the NX's crops); also injuries the casualty NAMES in the verbal answer |
| `evacuation_priority` | 1 URGENT (rapid evac), 2 URGENT (surgery <24 h), 3 PRIORITY (delayed), 4 ROUTINE | NX, `priority.py` (the motor alone + the legs, the user's rule of 2026-11-03) |

Rules that shape the code (DTC 9.8.2.3):
- **Each alertness field and the evacuation priority may be reported ONCE per casualty_id; an injury once per
  type + region; reports cannot be revised.** Hence the "show once / report once" discipline everywhere.
- An image (`POST /api/casualty_image`) is required for any points (not implemented here; IRIS keeps proof images).
- `casualty_id` must be 0–99 (ICD).
- No incentive for early reporting in Gate 3; teams are encouraged to report as soon as assessed.
- **Evacuation priority, since 2026-11-03 (the user's rule): the MOTOR alertness alone** — motor ABSENT → 1,
  ABNORMAL → 2, NORMAL (obeyed, or standing) → 3 if there is an injury on the legs, else 4. The legs come from the
  verbal answer when it did the trauma task (verbal NORMAL + an injury named); otherwise from the DGX's trauma
  verdict (port 9821 again), so such a priority is reported after that verdict (section 8.5). Motor NOT TESTABLE / not
  run is not in the rule yet (to be discussed): it keeps the Table 9b rule below. The verbal alertness no longer
  decides the priority. **Before 2026-11-03 (Table 9b, still the motor NOT TESTABLE case):** it depended ONLY on
  motor + verbal alertness, ambulatory, deceased — not on injuries and not on ocular. Terms
  (Table 10): Unresponsive = motor ABSENT **and** verbal ABSENT; Abnormal alertness = motor ABNORMAL **and** verbal
  ABNORMAL; Normal alertness = neither; Ambulatory = standing/walking (or able to when asked — never asked here);
  Deceased = no respiration and unresponsive (never inferred here). A mixed case (verbal ABSENT, motor ABNORMAL) is
  "Normal alertness" by the literal definitions → 3 PRIORITY if not standing. This literal reading is deliberate.
- Gate 2 ("Rapid Triage", first-pass triage class) has **no ocular field**; the `~/gate_2*` pipelines on the NX
  contain no eye code. Do not look there for ocular work.

ICD = Interface Control Document, Systems, Phase 3 Rev 4 (July 2026), section 6.4 (`docs/ICD.pdf` on the DGX).
Body: `{"casualty_id": int, "team": str, "system": str, "type": str, "value": int, "time_ago": int}` — exactly
these six keys (`icd.py` builds and validates them).

---

## 2. Hardware

| Device | Details | Code that talks to it |
|---|---|---|
| **NX** | NVIDIA Jetson Orin NX 16 GB (unified CPU/GPU memory, no swap headroom; GPU compute capability 8.7), aarch64, Ubuntu with podman (rootful, `sudo -n podman` works without password; plain `sudo` needs one). Host Python 3.12; the pipeline runs in a container with **Python 3.10** + ROS 2 Humble. | everything in `~/teleops` |
| **Camera** | Sony **FCB-EV9520L** block camera behind an **Oppila USB board** (Cypress FX3: `/dev/video0` frames, `/dev/ttyACM0` VISCA control). Mounted **rolled 90°**: every frame is rotated `ccw90` to an upright **1080×1920** portrait picture; `--flip` adds 180° (this rover's camera is upside down: **the user always runs with `--flip`**; verified upright on saved frames 2026-10-22). 1× zoom (the LiDAR calibration is only valid at 1×). | `frame_sources.py` (`FcbSource` direct, `RosImageSource` via ROS) |
| **Oppila quirk** | Closing the camera stream can leave the board at **0 fps until a 12 V power cycle** of the camera. Repeated starts are safer with `--fcbros` (the ROS driver container `fcb_jazzy` keeps the camera open). Direct mode needs `fcb_jazzy` DOWN (`./rover.sh down fcb`, then often a power cycle). | `rover.sh`, `checks.CameraWatchdog` warns "no frame for Ns" |
| **Pico 8-mic array** | Raspberry Pi Pico (USB id `2e8a`, `/dev/ttyACM*`), MicroPython raw REPL + `mic8` firmware (only on the board). 8 ch, 16 kHz, 24-bit. **All 8 mics are used since 2026-11-04** (`triage/config.yaml verbal.ignore: []`; Mic 2 was left out 10-31 – 11-04, Mic 7 on the first array; `pico_driver.MISSING_MICS` = {7} is only the CLI mic check's text). Every teleops change to the host driver is in `PICO_CHANGES.md` (re-check it whenever new Pico code arrives). | `triage/verbal*/pico_driver.py` (3 copies must stay byte-identical: `triage/verbal/`, `triage/verbal_gated/`, `~/Audio/`), `audio_io.py` |
| **RØDE VideoMic GO II** (fallback mic, 2026-10-24) | One USB-C mic (ALSA card, 48 kHz mono), used **only when the Pico array is not on USB** - chosen again before every take (both: the array). No beams / gate: Silero VAD -> the same Whisper (+ a retry without the prompt) -> the same LFM. **Neither mic: SERIOUS ERROR** (the run STOPs at its start; mid-run the take is not recorded). Never the speaker card (`humble.sh`, USB vendor 19f7). | `triage/verbal_nulling/rode.py`, `audioPipe.process_rode_take`, `verbal_runner.Verbal._mic`, `checks.check_audio` |
| **Speaker** | USB sound card (ALSA card id via `ALSA_CARD`; `humble.sh` picks the USB one). Prompts are WAV files played with `aplay`. **No speaker → the prompt text is printed and an "Act in N" countdown replaces the speech.** | `utils-audio_thread.py` (`speaker_present`, `_prompt_setup`), `checks.check_audio` |
| **Autopilot** | Pixhawk (ArduRover) via **MAVROS** (in `rover_humble`). Flight modes used (2026-10-23; the RC's CH5): **GUIDED** (the autonomy drives), **HOLD** (= "stopped at a casualty, run"), **MANUAL** (the pilot drives); **HOLD** = the E-STOP. RC switch or the pipeline sets them (GUIDED / MANUAL, only from HOLD). | `checks.subscribe_mode`, `Audio_Thread.attach_ros`, `mavros_bridge.py` |
| **LiDAR** | Blickfeld **Cube 1** at `192.168.26.26`, NX Ethernet `enP8p1s0` = `192.168.26.42/24`. Driven by the autonomy stack (`rover_ws/.../Blickfeld`, node `bf_lidar`, ~9.75 Hz, 27+27 lines, ~9.7k points/scan). Teleops uses it only for the motor task's optional `--lidar` sitting-support check. Mic steering from LiDAR was **removed** on 2026-10-22 (section 17). | `triage/motor/ma/lidar_support.py` |
| **DGX** | NVIDIA DGX Spark (GB10, **119.7 GB unified memory**), user `uas`, conda env `ai_env` (`/home/uas/miniconda3/envs/ai_env/bin/python`). Runs the vLLM engine + the trauma receiver. | `~/receive/`, `~/big_vlm/` |

---

## 3. Software layout

### 3.1 NX: `~/teleops` (ours — the ONLY place on the NX we edit, plus `~/podman_rover` when asked)

Mounted into the container `teleops_humble` at `/opt/teleops` (code) and `~/teleops/data` at `/data`.

| File / dir | Role |
|---|---|
| `Audio_Thread.py` | **The main program** (rover mode): `AudioController` — modes, the casualty flow, verdict, REPORT, ICD reports, DGX verdict handling, 2nd angle, console end line. Also argparse for all flags, `run_rover()`, `preload()`. Loads `Trauma_Thread` in-process. |
| `Trauma_Thread.py` | The trauma side: `TraumaThread` (HTTP server **9843** for the DGX, the **9821** VLM listener, runs/segments of trauma frames, the ocular windows/vote), `RunController`, `RunStore`, `Handler`; standalone modes (`--smoke`, `--smoke_ros`, `--camfeed`, `--bypass`, `--test`, `--manual`, rover with `--trigger mavros`). Also the old gallery path (YOLOE/Sapiens2) used by `--verbal-first`. |
| `utils-audio_thread.py` | Helpers for the tasks (hyphen in name: loaded by path, fresh every run): `TriageRunner` (motor + verbal models, the face check, motor/verbal per casualty, trauma frame picking, `angle_frames`, `snapshot` for IRIS), constants (record seconds, presence rule, trauma frame counts). |
| `casualty_flow.py` | `CasualtyFlow`: the per-casualty schedule (posture → motor/verbal turns 2 s apart → verdict). Its docstring still says "no Change"; the 2nd angle was added in `Audio_Thread.py` on 2026-10-22. |
| `audio_tests.py` | Bench modes without ROS: `run_smoke` (`--smoke`, `--smoke_mic`), `run_bypass` (`--bypass` / `--test`: the tasks once, now; with `--trauma` also Trauma_Thread). |
| `report.py` | `casualty_report()` (the REPORT lines + all ICD packets of the verdict), `priority_lines()`, `nx_report()`, `final_report()` (merged files only — never printed). |
| `priority.py` | `evacuation_priority(verbal, motor, posture, legs=, legs_from=)` — the motor alone, NORMAL → the legs (2026-11-03); `legs_from_dgx(payload)`, `is_leg()`; motor NOT TESTABLE → `_table_9b` (the old rule, literal). |
| `icd.py` | ICD 6.4 bodies (`packet`, `problems`), value tables, `write_reports()` (the RAM store `_mem` + proof images `_img`, ONE report per field, `skipped`), `serve_reports()` (port 9865: list + run id, bodies, images), `RUN`, `REPORTS_PORT`. |
| `gate3_submission.py` | `ORDER` (sending order of the 11 types). |
| *(DGX)* `~/receive/server.py`, `iris.py`, `rovers.py` | The ICD reports' viewer and IRIS, on the DGX since 2026-10-23 (section 9); `server.py` is gone from the NX. |
| `colorize.py` | The console renderer (badges, colours, rewrite rules, hidden details, countdowns, the **status box**, `@@STAT`/`@@CD`/`@@GAP` hidden-line protocol, the debug log). |
| `ui.sh` | The launchers' console style (bash): `say`, `sayd` (debug-only), `warn`, `err`, `die`, `pid_names`. |
| `ip_rule.sh` | `require_ip` (a given `--ip` must be an IPv4 not this NX's own; none = no DGX), `teleops_needs_ip` (which modes would serve a DGX). Sourced by `rover.sh` and `run_lib.sh`. |
| `run_lib.sh` | Shared launcher library: locks, camera/Pico/port/GPU/memory checks, `check_flags` (typo checker → `suggest.py`), mavros bridge start, run folder (`run_store.py`), `run_in_humble` (direct or via the warm process). |
| `Teleops.sh` | Front door: routes test flags to `Audio_Thread.sh` / `Trauma_Thread.sh`, runs `--smoke_ros` as two processes, else rover mode. |
| `Audio_Thread.sh`, `Trauma_Thread.sh` | Per-program launchers: parse flags, compute what the mode needs (`TRAUMA_ON`, `NEED_CAM`, ...), checks, then run. |
| `humble.sh` | The container `teleops_humble` (image `teleops:humble`, built on `uas_rover:latest`): `on/shell/run/off/status/build`. `run` pipes the program through `colorize.py` when `TELEOPS_COLOR=1` and sets `TELEOPS_COLORIZE=1` for the program. |
| `warm.py`, `warm_client.py`, `warm_cache.py` | The **warm process** (models stay loaded between runs): `./rover.sh load/loaded/unload`. |
| `loader.py` | Lists the models a run needs (from the flags) before loading; `audio_models()` follows `triage/config.yaml verbal.dir`. |
| `checks.py` | Start-up checks (`SetupError(what, fix)` → one ERROR block, exit 2), `check_ip`, `open_camera`, `CameraWatchdog` (+ the `@@STAT` fps/VRAM lines), `StateWatchdog` (MAVROS), port checks, `close_media`, `hard_exit`. |
| `frame_sources.py` | Camera sources with one interface (`subscribe/unsubscribe/fps/w/h/close`): `FcbSource` (direct, `~/fcbbbb` driver mounted at `/opt/fcbbbb`), `RosImageSource` (`/fcb_driver/image_raw/compressed`), `V4L2Source`, `FileSource` (looping clips). Fan-out to every consumer; rotation + `--flip`. |
| `rc.py` | `ModeBus` (mode changes from RC + terminal), `TerminalRC` (keys **H/G/M/Q**, escape sequences ignored; in the warm process the keys come through `data/warm/keys`). |
| `run_store.py` | One folder per run: `data/recordings/<stamp>/` + `run.json`. |
| `casualty_folder.py` | Makes each casualty folder readable (numbered step folders + `README.txt`). |
| `timings.py` | Per-task / per-model timings → the `TIMINGS` table at the end of each debug log. |
| `countdown.py` | In-place countdowns (`@@CD` lines for colorize). |
| `mavros_bridge.py` | Bridges a few MAVROS names between the two DDS networks (section 4). |
| `ocular/` | The eye task: `eyes.py` (`EyeEngine`, `vote`, `alertness`), `watch.py` (`OcularWatch`, windows), `worker.py` (own process), `scrfd.py` (vendored InsightFace SCRFD), `config.yaml`, `weights/` (ResNet-18, DeiT-Tiny, calibration, unused yolov8n), `insightface/models/buffalo_l/det_10g.onnx`, `pylibs/` (onnxruntime 1.23.2 CPU + timm, not in the image). |
| `triage/` | Copy of the motor/verbal team code (`~/triage_system`), with teleops changes: `verbal_runner.py` (verbal takes in a thread), `verbal/` (**the chain in use**), `verbal_gated/` (the new chain, installed, not active), `motor/ma/` (motor decision tree, pose worker), `pose_eval/weights/yolo11m-pose.pt`, `config.yaml` (the settings file). |
| `tests/` | `casualty_flow_check.py` (flow timing, stand-ins), `motion_parallel_check.py`, `motion_settle_check.py`, `pico_sim.py` + `pico_sim_test.py` (fake Pico, run first before any hardware). |
| `data/` | Runtime data (runs, casualties, trauma sessions, warm process files, logs). See section 12. |
| `stdout/` | `debug_<stamp>.txt` — every console line of every run, with times. |
| Docs | `PIPELINE.md` (this), `README_PIPELINE.md`, `ABOUT.md` (huge, historical detail), `FLAGS.md`, `CASUALTY_FLOW_PLAN.md`, `pipeline-ros.md`, `PICO_CHANGES.md`, `TIMING_STRATEGY.md`. See section 18. |
| Legacy (do not use) | `frame_extractor.py`, `folder-audio_thread/`, `launch.sh`, `start_*.sh`, `smoke_audio_thread.sh`, `docker-compose.yml`, `gallery.py`/`segmenter.py`/`sapiens_fp4.py`/`person_detector.py` (used only by the old gallery path), `*.before_*` backups. |

### 3.2 NX: other folders (NOT ours — read-only unless the user explicitly asks)

| Folder | What |
|---|---|
| `~/podman_rover/` | `rover.sh` (the single entry point for containers + the pipeline), `FLAGS.md` (copy), `pipeline_launch.md`, `cyclonedds_local.xml`. Edit only when the user asks. |
| `~/rover_ws/` | The autonomy (navigation) workspace: `src/<navigation-package>` (Nav2, GenZ-ICP, patchwork, MAVROS, Blickfeld driver, `lirovo/stack2` launches, `deploy/nx_podman/start_autonomy.sh`, `drivers_tmux.sh`). |
| `~/fcb_orin_ros/`, `~/fcbbbb/` | Camera drivers (ROS Jazzy package `fcb_orin_driver`; the non-ROS bundle used by direct mode). |
| `~/calib_work/` | Camera ↔ LiDAR calibration and fusion tools (`EXTRINSICS.yaml`, `LIDAR_CAMERA_FUSION.md`, `person_overlay.py`). |
| `~/geo_ws/` | Person geolocation (`person_geolocation`, container `person_geo`): YOLOE + LiDAR → GPS; its `config/cyclonedds_both.xml` is a DDS profile that sees both networks. |
| `~/eye_classifier_nx/` | The eye-classifier project our `ocular/` came from (newer `pipeline.py` of 2026-10-17, TensorRT engines). |
| `~/Audio/` | The audio team's code (source of `triage/verbal_gated/`). |
| `~/gate_2*`, `~/dtc_g3_data/` | Other gates / last year's finals material. |
| `~/pipeline-backup/` | A git-ready snapshot of the in-use teleops code made for the user (they push it; **never git init/commit/push there**; `push_branch.sh` exists — run only when asked). Snapshot is older than today's changes. |
| `~/rover1_pipeline/` | The user's GitHub repo working copy (`update_and_push.sh`). Not ours. |

### 3.3 Containers on the NX (`sudo -n podman ps -a`)

| Container | Image | Role | Ours? |
|---|---|---|---|
| `teleops_humble` | `localhost/teleops:humble` (built from `~/teleops/Dockerfile` on `uas_rover:latest`) | Runs every teleops program (`sleep infinity`; programs are `podman exec`'d). `--net host --ipc host --privileged -v /dev:/dev`, mounts `~/teleops→/opt/teleops`, `~/teleops/data→/data`, `~/icd→/icd` (+ `TELEOPS_ICD_DIR=/icd`), `~/fcbbbb→/opt/fcbbbb`. **Container clock is UTC** (run ids/casualty ids are UTC; the console shows local time via `TELEOPS_UTC_OFFSET`). | yes |
| `rover_humble` | `docker.io/library/uas_rover:latest` | MAVROS, Blickfeld, SF45/B, Nav2, rosbag (`./rover.sh rec`). | no (rover team) |
| `fcb_jazzy` | `localhost/fcb_jazzy:latest` | The ROS camera driver (`fcb_orin_driver`), JPEG stream `/fcb_driver/image_raw/compressed` at 15 Hz full width. Needed for `--fcbros`; must be DOWN for direct camera mode. | no |
| `person_geo`, `person_fusion` | `teleops:humble` | Other teams' tools (geolocation, LiDAR person overlay). | no — never touch |

### 3.4 DGX

| Path | What |
|---|---|
| `~/receive/dgx_trauma_live.py` | **The DGX receiver** (alias `run_vlm` in `~/.bashrc`). Re-execs itself under `ai_env` unless `DGX_TRAUMA_REEXEC=1`. |
| `~/receive/gate3_submission.py` | Copy of the NX's (no longer used by the receiver). |
| `~/receive/stdout/debug_<stamp>.txt` | Every receiver console line with its time. |
| `~/receive/dgx_live_results/` | Default `--out`: per run results (section 12). |
| `~/big_vlm/finalised_pipeline/` | The trauma pipeline the receiver imports: `trauma_pipeline.py` (`TraumaPipeline`), `obc_receiver.py` (`ObcReceiver` polls the NX), `segmenter.py` (Sapiens2 7-region), `qwen_backend.py` (vLLM client), `frame_assess.py`, `verdict.py` (vote/decide), `vocab.py` (`REGIONS`, `CLASSES`, `INJURED`), `config.py` (`TraumaConfig`). |
| `~/big_vlm/serve_qwen35_triage.sh` | Starts/stops the vLLM engine (container `qwen35-triage-<tag>`), port 8100. |
| `~/big_vlm/new_gcp_weights/` | `trauma_final_weights` (THE model: Qwen3.5-2B, all-data SFT epoch 2), `trauma_backup_final_weights` (GRPO backup), `sapiens2_regions_all/best` (the region segmenter). |
| `~/NX_rover1_pipeline/` | The user's `#export` backup of the NX code (refresh only when they write `#export`). |

---

## 4. Networks, IP addresses and ports

### 4.1 Addresses (2026-10-22; DHCP, they can change — that is why `--ip` exists)

| Machine | Interface | Address |
|---|---|---|
| NX | Wi-Fi `wlx00c0cab86656` (rover LAN) | **192.168.1.128/24** on 2026-10-22, **.133** again on 2026-10-23 (DHCP) |
| NX | Ethernet `enP8p1s0` (LiDAR link) | 192.168.26.42/24 (LiDAR 192.168.26.26) |
| NX | others | `l4tbr0` 192.168.55.1, tailscale 100.104.195.114, docker 172.17.0.1 |
| DGX | `enP7s7` wired | 192.168.1.106 |
| DGX | `wlP9s9` Wi-Fi | **192.168.1.147** |
| DGX | others | tailscale 100.91.110.16, docker bridges, `enx...` 192.168.69.67 |

The rover's mDNS name is unreliable (it can resolve to the LiDAR-side address), and an old NX Wi-Fi dongle
(`...66:54`) now belongs to another machine — this is why discovery was rejected. ssh from the DGX:
`ssh -i ~/.ssh/rover1 rover1@<the NX's IPv4>`.

### 4.2 The `--ip` rule (the user's, 2026-10-22)

- **Each side names the OTHER.** NX: `--ip <DGX IPv4>`; DGX: `--ip <NX IPv4>`. No default, no guess, no
  auto-discovery, no `--obc`.
- **NX: `--ip` is OPTIONAL since 2026-10-23 (the user): not given = no DGX is there.** The run is the same; nothing
  waits for a DGX verdict and no proof images are kept (no IRIS). Given (`ip_rule.sh:require_ip` in the launchers,
  before anything starts — camera driver, container — and again `checks.check_ip` in `Audio_Thread.py` /
  `Trauma_Thread.py` before any model loads): it must be IPv4, not loopback/0.0.0.0, and **not one of the NX's own
  addresses** (catches swapped sides; checked against the interface list and a bind). Failure → `[Launcher] STOP: ...`
  + `fix: --ip <the DGX's IPv4> (or no --ip: no DGX); on the DGX: run_vlm --ip <this NX's IPv4>`, exit 2.
- The NX **shows the DGX's address once**: `Trauma_Thread  DGX link · <ip>` (none: `No DGX (no --ip)`). It never
  prints its own address (no IP guessing anywhere: hints say `<this NX>` or "port 9843").
- The NX only **serves** (binds 0.0.0.0); the DGX's address is checked and shown, **not used to filter** (the DGX
  has two NICs on the LAN and may connect from either).
- **DGX** (`dgx_trauma_live.py:main`): `--ip` required, strict IPv4, not 0.0.0.0/broadcast, **not one of the DGX's
  own addresses**; else `STOP` and exit 2 before the engine or any model.
- `server.py` and `iris.py` run on the **DGX** (2026-10-23) and take the NX's address the same way (`--ip A [B]`:
  two rovers later), required, never the DGX's own.

### 4.3 Ports — constant, one job each

| Port | Direction | Job | Code | Override flag |
|---|---|---|---|---|
| **9843** | DGX → NX (GET) | The **stream**: the DGX pulls runs/segments/crops: `GET /runs`, `GET /status`, `GET /<run>_sNN/gallery_manifest.jsonl`, `GET /<run>_sNN/<run>/<crop>.jpg`; plus `/manual` page + `POST /capture`, `/next` in `--manual`, `POST /trigger` with `--trigger http`. **Nothing is POSTed here by the DGX** (`/verdict` was removed 2026-10-22). | `Trauma_Thread.py` `PORT`, `Handler`, `TraumaThread.start` | NX `--port`/`--stream-port`; DGX `--stream-port` |
| **9821** | DGX → NX (POST) | The **DGX's JSON**: its trauma verdict payload (`run_id`, `casualty`, `casualty_id`, `injuries`, `regions`, `lines`, `packets`, ...). Closed 2026-11-01 – 11-03; **open again since 2026-11-03 with `--ip`**, used ONLY for the evacuation priority's legs (no reports, no lines from it; plain ICD bodies are answered and ignored). | `Trauma_Thread.py` `VLM_PORT`, `_vlm_listen` (in `start()` when `--ip`), `vlm_json` → `_dgx_verdict` → `Audio_Thread.on_dgx_legs` | NX `--iris-port`; DGX `--iris-port` |
| **9865** | DGX → NX (GET) | The **ICD reports** for the DGX's `server.py` and IRIS: `GET /reports` (the run's id + every report so far), `GET /reports/casualty_<id>/<name>.json` (bytes exactly as made), `GET /reports/casualty_<id>/<name>.jpg` (its proof image). Read-only, the NX's RAM store of this run. | `icd.py` `REPORTS_PORT`, `serve_reports`, `listing` | NX `--server-port`; DGX `server.py` / `iris.py --server-port` |
| 8100 | DGX local | vLLM engine (Qwen3.5-2B injury model, OpenAI API at `/v1`) | `serve_qwen35_triage.sh` | DGX `--vllm` |
| 8099/8097/8096/8095 | — | Not ours / old: 8099 was the deleted `lidar_xyz` service, 8097 another team's `person_overlay.py`, 8095 was a bench-test port. |

### 4.4 Two DDS (ROS 2) networks on the NX

All ROS here is ROS 2 with CycloneDDS (`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`), `ROS_DOMAIN_ID=0`, containers on
the host network.

| Network | Profile | Who |
|---|---|---|
| **loopback ("local")** | `~/podman_rover/cyclonedds_local.xml` (interface `lo`, unicast to localhost) | `teleops_humble` (the pipeline), `fcb_jazzy` (camera), anything started by `./rover.sh rec` |
| **rover network ("net")** | `lirovo/stack2/cyclonedds_wifi2.xml` (Wi-Fi dongles + `enP8p1s0`, multicast) | the autonomy stack (`start_autonomy.sh`): MAVROS, Blickfeld, GenZ-ICP, Nav2; laptops/GCS |

They do not see each other. **`mavros_bridge.py`** (two processes: local node `teleops_mavros_bridge`, net node
`teleops_mavros_bridge_net` on `~/teleops/docker/cyclonedds_net.xml`, joined by a JSON-lines pipe; log
`data/mavros_bridge.log`) carries only: net→local `/mavros/state`, `/mavros/rc/in`, `/frame_extraction/trigger`;
local→net `/mavros/statustext/send`, `/teleops/operator`; service `/mavros/set_mode`. `/bf_lidar/*` is NOT bridged
(so `--lidar` only works when the LiDAR driver runs on loopback, `./rover.sh rec`). The geo team's
`cyclonedds_both.xml` (`lo multicast="true"` + Wi-Fi + LiDAR NIC) sees both networks — tested by them, not used by
teleops. Details: `pipeline-ros.md`.

Without MAVROS (`/mavros/state` silent for 5 s) the pipeline uses **DUMMY flags**: the terminal keys H/G/M drive the
modes and nothing is sent to the vehicle.

---

## 5. Launching

### 5.1 The chain

```
~/podman_rover/rover.sh teleops [flags]          (host; "teleops" may be omitted when the 1st arg is a flag)
  ├─ IP rule first (ip_rule.sh: teleops_needs_ip / require_ip)  → STOP exit 2 if needed and missing/wrong
  ├─ camera choice: direct (default; a running fcb_jazzy is stopped for it) | --fcbros (starts fcb_jazzy if needed) | --file
  └─ exec ~/teleops/Teleops.sh [flags]
        ├─ a single-thread test flag → Audio_Thread.sh / Trauma_Thread.sh <mode>
        ├─ --smoke_ros → Trauma_Thread.sh --smoke_ros (background) + Audio_Thread.sh --smoke_ros
        └─ else rover mode → Audio_Thread.sh [flags]
              ├─ parse; check_flags (unknown flag → STOP + closest + corrected command)
              ├─ TRAUMA_ON / NEED_CAM / NEED_PICO / NEED_GPU / NEED_MAVROS from the mode
              ├─ require_ip when TRAUMA_ON; locks (camera, pico, port_9843); camera/port/GPU/memory checks
              ├─ ensure_bridge (mavros_bridge.py) when MAVROS is needed
              └─ run_in_humble Audio_Thread.py <args>       (run_lib.sh)
                    ├─ run folder: run_store.py new → TELEOPS_RUN_DIR
                    ├─ warm process up and the run needs models? → warm_client.py run (in the warm process)
                    └─ else humble.sh run Audio_Thread.py … | colorize.py   (TELEOPS_COLORIZE=1 for the program)
```

`--dry-run` stops after the checks and prints `--dry-run: checks passed, not started` (with `--debug` also the exact
command). A dry-run takes no camera/Pico lock and starts nothing — safe. `bash -n` alone is not enough after a
launcher edit (a `set -e` + `$( … && echo …)` inside an assignment exits silently; write `|| true`).

### 5.2 `rover.sh` commands (from its header)

| Command | What |
|---|---|
| `./rover.sh teleops [flags]` | The pipeline (rover mode or a test). |
| `./rover.sh load [flags]` | Start the warm process and load only the models those flags need (they stay). |
| `./rover.sh loaded` / `unload` | Show / free the loaded models (`unload` ends the warm process). |
| `./rover.sh server` | Gone (2026-10-23): says to run `python3 ~/receive/server.py --ip <this NX>` on the DGX. |
| `./rover.sh kill [--dry-run]` | (2026-10-23) EVERY gate-3 program stops: a run going or left behind, the model server, the mavros bridge, test containers - Ctrl-C first, then for good. The containers, `fcb_jazzy` and `rover_humble` stay (`~/teleops/clean.sh`). |
| `./rover.sh prep [--dry-run] [-y] [--unload]` | (2026-10-23) Before a run: a gate-3 run left behind, the desktop's audio services and background apps (pipewire, wireplumber, gnome-software, update-notifier), this user's other python / ros2 programs (e.g. `nvpmodel_indicator.py`) stop, after a [y/N] on the list; the model server stays (`--unload`: it goes too). Never: containers, `fcb_jazzy`, `rover_humble`, ssh, NoMachine, terminals, tmux, the flight tools of `~/fcb_orin` / `~/podman_rover` (kept by command line or working folder). |
| `./rover.sh up/down [rover\|fcb\|teleops]` | Containers (down fcb asks first). |
| `./rover.sh rec [args]` | Sensors + one rosbag in `rover_humble` (`record_sensors.sh --no-camera`). |
| `./rover.sh shell/status/logs/keys/doctor/autostart/boot` | Container shell, status, logs, camera keys, DDS check, boot autostart. |

### 5.3 Flags (rover mode + switches; full list `FLAGS.md`)

| Flag | Meaning |
|---|---|
| `--ip IPv4` | **The DGX's address** (rule 4.2). |
| `--fcbros` / `--camera ros` | Camera from `fcb_jazzy`'s JPEG stream (default: direct via `~/fcbbbb`). |
| `--flip` | Frames turned 180° more (this rover: always). |
| `--file <clip>` | A video inside `~/teleops` instead of the camera (loops; bench tests). |
| `--angle2` (= `--second-angle`) | **2026-11-04: the 2nd angle is OFF by default.** With this flag a casualty with verbal ABSENT / NOT TESTABLE, motor ABSENT and lying gets one (the 10-31 rule). Without it every casualty ends after angle 1 (posture, obeyed, main feed). |
| `--trauma` | Every casualty gets the 2nd angle (trauma always needed), with or without `--angle2`. |
| `--skip-audio` / `--audio-dummy` / `--dummy` | No verbal / a dummy "Listening…" / dummy + no motor. |
| `--skip-motor`, `--skip-ocular`, `--skip-trauma`, `--skip-gallery` | Skip a task (skip-trauma: no Trauma_Thread, no DGX). |
| `--no-speaker` | Print prompts instead of playing them. |
| `--verbal-wav t1.wav t2.wav` | Recorded 8-ch takes instead of the Pico. |
| `--lidar` | Motor sitting-support from the 3D LiDAR (needs `/bf_lidar` on loopback). |
| `--verbal-first` | The OLD order (2 takes → motor → angle clips through the gallery). |
| `--angles N`, `--clip-sec S` | Angles per casualty (2); old-order clip length. |
| `--trauma-main-feed S` | The main feed: S s of camera in the background from the posture on → its 4 best frames to the DGX (default 10; 0 = none). |
| `--trauma-feed S` | A later angle (Change → HOLD): S s of camera from the HOLD on (default 10). |
| `--iris` | Gone from the NX (2026-10-23): stops with the pointer to `~/receive/iris.py` on the DGX. |
| `--port/--stream-port`, `--server-port`, `--iris-port` | Port overrides (normally never needed). |
| `--debug` | Also the details (marked DEBUG) and the time on every line. |
| `--load` | Keep the models loaded after this run. |
| `--force` / `--only` | Stop another teleops program holding camera/port/Pico (as Ctrl-C) / plus unrelated programs. |
| `--dry-run` | Checks only. |
| Tests | `--rc` (just the RC: rover modes, CH5, the pipeline's reactions with stand-ins; nothing sent to the rover), `--smoke_ros`, `--audio-smoke`, `--audio-smoke-mic`, `--audio-smoke-ros`, `--audio-bypass`/`--audio-test`, `--trauma-smoke`, `--trauma-smoke-ros`, `--trauma-bypass`, `--trauma-test`, `--smoke-camfeed`, `--manual`, `--program Trauma_Thread.py`. |

Environment: `TELEOPS_STATBOX=0` (no status box), `TELEOPS_COLS` (force width), `NO_COLOR`, `ROS_NET=net`,
`ROS_DOMAIN_ID`, `FCB_ARGS`, `FCB_START_ZOOM`, `FCB_JPEG_WIDTH`, `FCB_JPEG_HZ`, `DTC_TEAM`, `DTC_SYSTEM`,
`ALSA_CARD`.

### 5.4 The warm process (models loaded once)

- `./rover.sh load` starts `warm.py` detached in `teleops_humble` (`TELEOPS_WARM_DAEMON=1`). It waits for
  `data/warm/request.json` = `{id, prog, argv, env}`; a run executes **inside it** (stdout/stderr → `data/warm/run.log`,
  ending with `@@WARM-END <id> <rc>`); `warm_client.py` on the host tails that log through **colorize.py running on
  the host (Python 3.12)** and forwards terminal keys into `data/warm/keys`.
- After each run: HTTP servers, cameras, video, ROS closed (`warm_cache.close_tracked`); models stay.
- Per run, `warm.py` reloads `RELOAD = ["checks", "rc", "report", "loader", "Trauma_Thread", "audio_tests",
  "Audio_Thread"]`; `utils-audio_thread.py` is exec'd fresh each run. **Any other module (e.g. `icd.py`,
  `casualty_flow.py`, `triage/*`, `warm.py` itself) is loaded once — after editing those, `./rover.sh unload` and
  start again.** The warm process running at the time of writing started 10:37 local (before today's `report.py`,
  `icd.py`, `rc.py` and `warm.py` changes): it needs that restart.
- The run's env (e.g. `TELEOPS_RUN_DIR`, `TELEOPS_COLORIZE`) is applied for the run and restored after.

---

## 6. Runtime architecture

### 6.1 Processes and threads (rover mode)

```
colorize.py  ◄── stdout pipe ──  Audio_Thread.py (main process, in teleops_humble or inside warm.py)
                                   ├─ AudioController (modes, casualty flow, verdict, reports)
                                   ├─ TraumaThread (in-process): HTTP :9843, VLM listener :9821, RunController,
                                   │    ocular windows (OcularWatch threads) → ocular worker process
                                   ├─ icd.serve_reports: HTTP :9865
                                   ├─ camera source thread (FcbSource / RosImageSource) → fan-out queues
                                   ├─ CameraWatchdog thread (stall warnings; @@STAT fps/VRAM, checked every 0.1 s)
                                   ├─ TriageRunner: verbal (verbal_runner thread + processing thread on GPU),
                                   │    motor (pose worker process, GPU), face check (pose model)
                                   ├─ rclpy node (mode subscription, set_mode client, statustext)
                                   └─ TerminalRC thread (keys H/G/M/Q)
mavros_bridge.py (2 processes)   pose worker (triage/motor/ma/pose_worker.py)   ocular worker (ocular/worker.py)
```

- Workers communicate by shared memory + pipes (frames are not pickled).
- The camera fan-out never blocks: a slow consumer just skips frames (queue of 1 for the ocular task).
- Model memory: all loaded ~8–10 GB of the NX's 16 GB. Another team's `llama-server` (~5 GB) at the same time makes
  the NX swap and the LiDAR/MAVROS streams drop. Check `free -m`.

### 6.2 Modes (pipeline side; the vehicle's since 2026-10-23: GUIDED / HOLD / MANUAL - HOLD is also the E-STOP)

The vehicle's modes come from the mission `casualty_orbit6` (rover_humble, the rover team) and the custom ArduRover
build (RC override passes through in GUIDED). The RC's CH5: low **GUIDED** = the autonomy drives (Nav2 → `/cmd_vel` →
the motor bridge's RC override), middle **HOLD** = the teleoperator's trigger (the motors stop; the mission
marks the casualty within 6 m as assessed and publishes `/mission/assess_target`), high **MANUAL** = the teleoperator
drives. The middle was LOITER until 16:55 (`~/podman_rover/TELEOPS_HOLD_SPEC.md`: HOLD needs no GPS, ignores the
sticks and every RC override). **HOLD is also the E-STOP** (rover_console SPACE / `h`). The mission drives only in
GUIDED; any other mode cancels its Nav2 task.

- **The casualty and the E-stop guard** (`_at_casualty`, `_mission_target`, `MISSION_WAIT_S` = 1.5 s): at every HOLD
  the first `/mission/assess_target` after it (the bridge carries it) is waited for. **0** = no casualty within 6 m =
  an E-stop or a failsafe HOLD → `HOLD away from every casualty (E-stop?) - ignored`: no Stand-By, no mode set (a
  GUIDED after the verdict would let the mission drive off). **An id** → the casualty's ICD `casualty_id` and console
  number (`_new_id`; the same casualty again keeps it, so its fields are reported once - `icd.write_reports`).
  **Nothing** (no mission) → this run's next free number, with a warning (no wait at all without MAVROS). In Change
  the id is not taken again (the 2nd angle keeps the casualty's), but 0 still ignores the HOLD. Not covered: an
  E-stop **within 6 m** of a casualty starts a Stand-By (open).

```
TRAVEL ──HOLD (RC or H)──► STAND-BY: the casualty flow ──► verdict
   ▲                                                         ├─ trauma not needed: GUIDED → TRAVEL (the mission drives on)
   │                                                         └─ trauma needed: MANUAL → CHANGE
   │                                         CHANGE ──HOLD──► STAND-BY: angle 2 (10 s) → run closes → GUIDED → TRAVEL
   │                                         CHANGE ──GUIDED──► no more angles: the run closes with what it has → TRAVEL
   └─────────────────────────────────────────────────────────────────────────────────────────────┘
```

- `AudioController.on_mode`: only **HOLD** (`ASSESS_MODE`) moves the flow on (Travel → assess; Change → next angle);
  **GUIDED in Change** ends the angles (`_no_more_angles`: the teleoperator sent the rover on, the mission counts the
  casualty as done). Other modes during a step are logged; the step finishes (a GUIDED during Stand-By: no 2nd angle).
- The pipeline sets GUIDED / MANUAL itself (`_vehicle` → `rc.ModeBus.pipeline`, `SET_MODE`) **only while the rover is
  still in HOLD**: a mode the teleoperator chose meanwhile (MANUAL, GUIDED) stays, with the line
  `the rover is in MANUAL (the teleoperator's) - left as it is, not GUIDED`. A failed assessment / angle sets MANUAL.
- The switch stays where it is: after the models move CH5 to GUIDED (low) or MANUAL (high) yourself, so that the
  next HOLD is a change again (ArduPilot acts on a switch MOVE).
- `_mode(state)` prints the transition (shown as `Mode: CHANGE` / `Mode: TRAVEL` etc.); entering TRAVEL from a
  casualty triggers the casualty-end logic (section 11.4).
- Keys (terminal, single key, no Enter): **H** = HOLD (assess), **G G** = GUIDED (twice within 2 s, `rc.CONFIRM`;
  2026-10-24: one stray key never sends the rover driving), **M** = MANUAL, **Q** = quit
  (= Ctrl-C: first closes the open casualty and keeps serving crops, second exits). Arrow keys/mouse wheel/Alt+key
  escape sequences are swallowed silently; a wrong letter shows `keys: H = HOLD (assess) · G G = GUIDED (drives) · M = MANUAL ·
  Q = quit` once. With MAVROS up, H/G/M also set the vehicle's mode (**G = the autonomy drives**).
- Every change of the rover's own mode is one console line under the RC badge: `Rover mode: GUIDED -> HOLD`
  (`rc.ModeBus(show=True)`: the RC, the GCS, a failsafe or the pipeline's own set; the first `/mavros/state` →
  `Rover mode: GUIDED · MAVROS up`). Until 2026-10-23 these were debug-only.
- **`--rc`** (`./rover.sh --rc [--trauma]`, `audio_tests.run_rc`): just the RC - the real `AudioController` mode rules
  on the real `/mavros/state` with 5 s stand-ins for the work (no models, camera, Pico, DGX, reports), **never sends a
  mode** (each one it would set is printed). Also `/mavros/rc/in`: `RC switch CH5: middle (1495 µs) = HOLD` (the
  first one: `the RC is bound and sending`), `CH5 middle should give HOLD, but the rover is in GUIDED - HOLD
  refused?` after 2.5 s, `Rover ARMED / disarmed`, `no RC data for 3 s`. CH5 low < 1300 µs < middle < 1700 µs < high.

---

## 7. One casualty, step by step (the casualty flow — the default)

Code: `Audio_Thread.AudioController._assess_flow` + `casualty_flow.CasualtyFlow`; plan `CASUALTY_FLOW_PLAN.md`.
Rules: one sound at a time; `GAP_S` = **2.0 s** of silence between the end of a prompt (or take) and the next
prompt; mics record only during takes; camera work never blocks the speaker; each test repeated at most once and
only if its first result is not NORMAL; no step waits longer than `WAIT_MAX_S` = 120 s.

### 7.1 Timeline (worst case: lying, not obeyed, verbal not NORMAL; prompts 5.59 s motor / 6.43 s verbal)

| t (s) | Foreground (speaker / mics) | Background (camera, GPU) |
|---|---|---|
| 0–2 | **Posture** (YOLO11m-pose, `posture_s` 2 s, up to 3 windows) | **2 posture trauma frames → DGX at once** (segment 1 of the casualty's trauma run; frames where the pose model sees most of the body, ≥0.5 s apart, cropped with its person box). IRIS snapshot `start`. |
| | Standing / sitting unsupported → motor NORMAL, no motor prompt → verbal prompt 1 at once (eye window opens with it). Nobody (presence rule) → motor NOT_TESTABLE, no prompts to an empty scene. | |
| 2.0–7.6 | **Motor prompt 1** "Can you hear me? Please raise one arm straight up, toward the sky, and hold it there." | **Eye window** opens (`motor prompt 1`; ≥ `OCULAR_MIN_S` 5 s, ≤ `OCULAR_MAX_S` 20 s, until 30 face frames) |
| 7.6–12.6 | | **Response 1** judged (5 s after the prompt ends). Obeyed → motor NORMAL, **2 frames of the held arm → DGX** (segment 2). |
| 9.6–16.0 | **Verbal prompt 1** "Describe your injuries, be specific about locations and tell us as much as you can." | |
| 16.0–26 | **Take 1** (10 s since 2026-11-04, was 8; Pico; `VERBAL_RECORD_S` = 10 overrides `triage/config.yaml record_s`) | |
| 24 → | | Take 1 processed (~16.5 s alone; up to ~33 s beside the motor rounds) |
| ~26–32 | **Motor prompt 2** (only if not obeyed; 2 s after take 1) | Response 2; then the **movement check** judged 2 s after it ends (`MOVEMENT_GRACE_S`) → ABNORMAL (moved) / ABSENT (no movement) |
| ~34–40 | **Verbal prompt 2** (if take 1 not NORMAL or not in yet; 2 s after motor prompt 2) | Take 1 comes back NORMAL meanwhile → round 2 cancelled at once (prompt cut, Pico capture stopped) |
| ~40–48 | **Take 2** | processed |
| ~50–67 | **Verdict**: verbal = first NORMAL take else the last; motor; posture; → priority; REPORT; ICD reports; `decision.json` | |

Case estimates (plan): standing + verbal NORMAL ~34 s; lying + obeyed + NORMAL ~42 s; worst ~67 s. Measured on
recorded material (2026-10-21): sitting + obeyed 31 s, sitting + not obeyed 38–51 s.

**Presence rule** (no person → no prompts): a frame counts as a person only with a pose box **and ≥ 10 of 17
keypoints at conf ≥ 0.5**; checked on 8 frames ~0.2 s apart; < 2 → nobody (an empty office chair got boxes with ≤ 8
keypoints).

### 7.2 After the verdict

- **2026-11-04 (the user): the vision trauma only when the verbal answer is not NORMAL.** The trauma frames (posture,
  obeyed, main feed) are KEPT on the NX until the verbal result is in (after the last take; `CasualtyFlow(hold_frames)`,
  `release()`), then `Audio_Thread.vision_due(audio)`:
  - verbal **NORMAL** -> the answer IS the trauma (the injuries named; **none named = no injury**): the frames are
    **dropped**, nothing goes to the DGX (no run, no DGX trauma report), the legs for the priority come from the
    answer (nothing named -> no leg injury). Console once: `Trauma: NOT NEEDED · verbal NORMAL, no injury` /
    `· injuries described: ...`.
  - verbal **ABNORMAL / ABSENT / NOT TESTABLE** (also a failed / dummy / skipped audio task, or `--trauma`) -> the
    kept frames go to the DGX now: `Trauma: NEEDED · verbal ...`; the DGX's trauma report (`~/icd_trauma`) and the
    NX's report (`~/reports/g3-N`) are merged at the GCS (same `g3-N`; `gate3_send.py dgx` sends the DGX half).
  - an assessment that fails before the verbal result: the kept frames go to the DGX.
  The takes no longer print `Trauma:` in the casualty flow (`TELEOPS_TRAUMA_LINE=verdict`; `--verbal-first`: as before).
  Without the frames, a verbal-NORMAL casualty has no `t*` trauma images in `~/images/g3-N` (its report image stays).
- **2026-11-04 (the user): every trauma frame is also KEPT ON THE NX beside the casualty's reports**, sent to the
  DGX or not: `~/teleops/data/icd/images/<N>/trauma/t<k>_<label>_<i>.jpg` (posture, obeyed, main feed, angle 2; as
  the trauma task picked them) + `trauma/frames.json` (`file`, `label`, `sent`, `wall`, `box`). Written in the
  background (`icd.save_trauma_frames`, `AudioController._save_trauma`): after the release, and for each later angle.

- **Trauma done by the answer** (`trauma_done`): verbal NORMAL **and** an injury named → no 2nd angle; the trauma run
  closes now (posture ± obeyed frames already at the DGX) → the eyes are voted now (over the windows so far) → GUIDED
  → TRAVEL.
- **2026-11-04 (the user): the 2nd angle below happens ONLY with `--angle2`** (verbal ABSENT / NOT TESTABLE, motor
  ABSENT, lying) **or `--trauma`** (every casualty). `run_rover teleops --ip <DGX IP>` alone: no 2nd angle, every
  casualty is closed at the verdict like the case above. The start line says `2nd angle: off (--angle2 to turn it on)`.
- **Trauma needed** (with `--angle2` or `--trauma`; requires Trauma_Thread, the pose model and `trauma_angles` > 1):
  the console says `Assessed in N s · next: angle 2`; **no ocular vote yet** (angle 2's window must join first);
  MANUAL → **CHANGE**; pilot drives to another side, HOLD → **angle 2**: from the HOLD on (never while the rover
  moves), `TRAUMA_FEED_DURATION` = 10 s (`--trauma-feed`; 2 s until 2026-10-23) of camera through the pose model, a
  `Recording` countdown on the console, a frame every `ANGLE_EVERY_S` = 0.2 s → the 2 frames with the most body → DGX (next segment) +
  an eye window `angle 2` → the trauma run closes (the DGX's final verdict) → **ocular vote over every window**
  (e.g. motor prompt 1 + angle 2: "60 of 60 frame(s)") → ICD ocular report → MANUAL → TRAVEL.
- **Ctrl-C while waiting in CHANGE** (angle 2 never comes): `ocular_cut_short()` votes the eyes on the frames there
  are and writes the ocular report, then the run shuts down.
- When the DGX's verdict arrives (port 9821, usually 0–20 s after the run closes; since 2026-11-03): it is used only
  by a priority that waits for the legs (section 8.5) — then the `Evacuation priority: …` + `Rules: …` lines and
  `ICD reports: priority`. Otherwise nothing is shown (the DGX writes its own trauma reports).

### 7.3 The old order (`--verbal-first`)

Two verbal takes first (prompt + 10 s each, pipelined), then the motor task, with angle 1's 10 s clip (`CLIP_SEC`, one
frame every 2.5 s → gallery: person finder + Sapiens2 → K=2 crops) beside them; trauma needed → Change → angle 2's clip
→ run closes. The eyes there are judged at the verdict (they feed `occular_done`). Kept for comparison; not the default.

### 7.4 What the console shows for one casualty (default flow, current rules; illustrative)

```
 RC             L -> HOLD
 Audio_Thread   Casualty 2
   Motor        Posture: SITTING
 Trauma_Thread  Trauma frames: POSTURE  ·  2 frame(s) to the DGX
   Motor        Motor prompt 1: "Can you hear me? Please raise one arm straight up, toward the sky, and hold it there."
   Motor        Act now                                   (no speaker: "Act in 5 … Act now" countdown)
 Audio_Thread   Verbal prompt 1: "Describe your injuries, be specific about locations and tell us as much as you can."
 Audio_Thread   Listening 3                               (countdown, drawn in place)
   Motor        Take 1: NOT OBEYED
 Audio_Thread   Recorded (attempt 1)                      (the countdown's end text)
 Audio_Thread   Transcript 1: (nothing heard)
 Audio_Thread   Take 1: ABSENT/NOT TESTABLE                (per-take prediction)
 Audio_Thread   Trauma: NEEDED  ·  verbal ABSENT/NOT TESTABLE      (once per casualty)
   Motor        Motor prompt 2: "…"
   Motor        Take 2: NOT OBEYED
   Motor        Motor result: ABNORMAL  ·  did not obey; movement seen     (the motor decision)
 Audio_Thread   Recorded (attempt 2)
 Audio_Thread   Transcript 2: "Take it from there."
 Audio_Thread   Take 2: ABNORMAL
 Audio_Thread   Verbal result: ABNORMAL  ·  injuries named: NONE            (the verbal decision)
 Audio_Thread   Assessed in 50 s  ·  next: angle 2
 Report         REPORT  ·  casualty 2
 Priority       Evacuation priority: 2 URGENT  ·  surgery within 24 h  ·  rule 2
 Priority       Rules: 1 URGENT NO  ·  2 URGENT YES  ·  3 PRIORITY NO  ·  4 ROUTINE NO
 Report         ICD reports: verbal, motor, priority
 Audio_Thread   Mode: CHANGE
 Audio_Thread   Pilot: drive to angle 2 of the casualty, then HOLD
 RC             L -> HOLD
 Audio_Thread   Angle 2
 Trauma_Thread  Trauma frames: ANGLE 2  ·  2 frame(s) to the DGX
 Trauma_Thread  Trauma run closed  ·  the DGX judges it
   Occular      Ocular: CLOSED  ·  60 of 60 frame(s) with a face         (the ocular decision)
 Report         ICD reports: ocular
 Audio_Thread   Pilot: 2 angle(s) done - the DGX runs the trauma inference
 Audio_Thread   Mode: TRAVEL
 Report         Trauma (DGX): Arm-Left OPEN                               (the DGX's decision)
 Report         ICD reports: trauma arm left
                                                           ← ONE empty line: the casualty's block ends
```
(The REPORT holds only what is new at the verdict — priority and its rules. With no 2nd angle the `Ocular: …` line
comes before the REPORT and `ICD reports:` includes `ocular`.)

---

## 8. The tasks in detail

### 8.1 Motor — `triage/motor/ma/` (+ `utils-audio_thread.TriageRunner`)

- **Model:** YOLO11m-pose (`triage/pose_eval/weights/yolo11m-pose.pt`), imgsz 640, FP16, conf 0.25, ByteTrack, lock
  onto the nearest person (switch only if another is 1.5× nearer for 2 s); frames resized to long side 1280; target
  15 fps (min 10). Runs in its **own process** (`ma/pose_worker.py`) so the speech models don't slow it (7–8 → 13 fps).
  Frames are buffered (`FEED_BUFFER` 300) so inference can lag real time without losing frames.
- **Decision tree** (`ma/pipeline.py`): posture over `posture_s` 2 s (vote windows 0.5 s) → **standing → NORMAL**;
  **sitting → support check** (default `always_supported` → prompt; `--lidar`: `ma/lidar_support.py` on
  `/bf_lidar/point_cloud_out` + IMU) → unsupported → NORMAL, supported → prompt; **lying → prompt**; nobody →
  NOT_TESTABLE. Prompt test `raise_arm` (`triage/config.yaml motor.prompt.test`; `cross_arms` exists): a hand clearly
  up, arm fairly straight, **held 1.0 s** within the response window (~5 s after the prompt ends:
  `MOTOR_RESPONSE_S` 5.0; config `timing.response_s` 5.3) → **OBEYED → NORMAL**. Not obeyed twice → **movement check**
  (keypoint/optical-flow motion from the prompt start): movement → ABNORMAL, none → ABSENT, not judgeable →
  NOT_TESTABLE.
- **Outputs:** posture video, response videos, `result.json` per step (`raw/motor`, linked into the casualty folder),
  the trauma frames (2 posture + 2 held arm), the face check before each verbal take (`face_xy`, recorded only).
- **Console:** `Posture: X`, `Take n: OBEYED/NOT OBEYED`, `Motor result: X · reason` (once).

### 8.2 Verbal — `triage/verbal_runner.py` + the chain in `triage/verbal/` (in use)

- **Which chain runs:** `triage/config.yaml verbal.dir: verbal` → the OLD processing (`triage/verbal/audioPipe.py`:
  **WPE → GSC → SepFormer → RTF-MVDR → Whisper → LLM triage**, no direction gate) **with the NEW models** (since
  2026-10-21): **Whisper base.en LoRA** (`triage/verbal_gated/pretrained_models/whisper/base.en-lora-ft.pt`, fine-tuned
  on the array's takes) and **LFM2.5-350M triage** (`.../lfm2.5-350m-triage`), plus SepFormer
  (`folder-audio_thread/pretrained_models/sepformer-wham16k-enhancement`). The NEW chain (`triage/verbal_gated/`:
  WPE → direction gate ±15° → GSC → MVDR → SepFormer → MVDR → 100 Hz high-pass + de-esser → Whisper LoRA v9ep7 →
  LFM2.5) is installed but switched off "until checked" (the user, 2026-10-21 08:20). `loader.audio_models()` follows
  the setting. teleops' edits to the audio team's files: `triage/verbal_gated/TELEOPS_CHANGES.md`.
- **Takes:** always up to 2 per casualty (`VERBAL_ATTEMPTS` 2), **10 s** each (8 s until 2026-11-04), Pico 8-ch 16 kHz 24-bit, all 8
  used (2026-11-04), a fully silent channel auto-dropped (it makes WPE singular). Take 1 is processed while the flow goes on;
  take 2 is cancelled the moment take 1 comes back NORMAL. **Kept result = the first NORMAL take, else the last.**
- **The LLM:** LFM2.5-350M reads the transcript in 2 steps (verbal alertness; injuries — always) → JSON
  `{verbal_alertness, injury_regions, injury_types}`. Nothing heard → "ABSENT/NOT TESTABLE": ABSENT (2) or NOT TESTABLE (3) is decided by the
  **Lazy Assessment** (section 8.6) with the trauma verdict and the person detections.
- **Steering (beamforming direction):** fixed — the array looks **straight ahead, 1.5 m** (`mic_array.TARGET_DIST`;
  `audioPipe.process_take(target=None)` is the hook for a future steering point). The LiDAR-based `--steer` was
  removed 2026-10-22 (section 17).
- **Pico protections** (see `PICO_CHANGES.md`): write timeouts, soft reset per take, cancel support, deadlines — a
  hung Pico can no longer freeze the run silently.
- **Outputs:** per take each stage's wav (`1_answer_as_recorded_8_mics.wav` … `5_WHISPER_INPUT.wav`),
  `6_WHISPER_OUTPUT.txt`, `7_LLM_OUTPUT.json`; `verbal.json`, `triage.json`; the raw take in the run folder.
- **Console:** `Verbal prompt n: "…"`, `Listening N` countdown, `Recorded (attempt n)`, `Transcript n: "…"`,
  `Take n: X`, `Trauma: NEEDED · …` (once), `Verbal result: X · injuries named: …` (the decision, once).

### 8.3 Ocular — `ocular/` (driven by `Trauma_Thread`)

- **Windows:** the casualty flow opens an eye window with the first prompt (`motor prompt 1`, or `verbal prompt 1`
  when there is no motor prompt), and one per extra angle (`angle 2`). Each window: newest camera frame (queue of 1),
  ≤ 15 fps, until **30 frames with a face** or the window ends (`OCULAR_MIN_S` 5 s ≤ open ≤ `OCULAR_MAX_S` 20 s).
- **Per frame** (`ocular/eyes.py:EyeEngine.frame_label`, own process `ocular/worker.py`):
  1. SCRFD `det_10g.onnx` on the **CPU** (onnxruntime from `ocular/pylibs`, 4 threads, input 640; after a face is
     found the next frames search a region 3× the face at 256 px input: ~95 ms/frame instead of 290–700 ms);
  2. the largest face; **area gate 4,000–30,000 px²** (outside → non-testable);
  3. **eye strip** (rotation-aligned, 2.2 × 1.1 × the inter-ocular distance) when the eye keypoints look reliable
     (roll ≤ 30°, eye distance ≥ 0.22 × face width), else the **top 60 % of the face box**;
  4. 224×224 → ResNet-18 + DeiT-Tiny logits averaged / temperature → softmax; p(non-testable) × 0.5; abstain if
     max(open, closed) < 0.3 → label closed / open / non-testable.
- **Vote** (`eyes.vote`, threshold 0.4) over every window's frames with a face: NT ≥ 40 % → majority of open/closed;
  closed ≥ 40 % → CLOSED; open ≥ 40 % → OPEN; both > 15 % → OPEN (BLINKING) = OPEN; else UNCERTAIN → NOT_TESTABLE.
  Fewer than 10 face frames over all windows → NOT_TESTABLE. YOLO fallback detector is **off** (its COCO boxes were
  classified as faces).
- **When decided:** no 2nd angle → at the verdict; 2nd angle → after it (one vote over all windows). Never twice.
- **Weights:** identical to `~/eye_classifier_nx` (md5-checked 2026-10-22). Output: `raw/ocular/<window>/ocular.json`,
  `crops/NNNN_<label>.jpg` (what the model saw), `window.mp4` (half size); the vote in `raw/ocular/ocular.json`.
- **Known weakness (found 2026-10-22, not fixed — see 17):** on today's runs 100 % of classified frames used the
  "top 60 %" fallback (mostly hair; eyes barely in the crop) because SCRFD's eye keypoints sat 4–13 px apart on
  60–80 px faces (turned/small faces). The newer `~/eye_classifier_nx/pipeline.py` handles this with head pose
  (1k3d68 landmarks), a one-eye crop, a per-frame quality score and a different vote rule (OPEN if ≥ ⅓ of readable
  frames have p(open) ≥ 0.8). Also: the `max_area` 30,000 px² gate rejects faces closer than ~1.7 m at 1× zoom.

### 8.4 Trauma — NX side (`Trauma_Thread.py`, casualty-frames mode)

- **Per casualty one trauma run** `run-YYYYMMDD-HHMMSS` (UTC) with segments `_s01`, `_s02`, …: posture frames,
  obeyed frames (if obeyed), the **main feed** (2026-10-23: `--trauma-main-feed`, 10 s from the posture on, in the
  background - a frame every 0.5 s as JPEG in RAM, scored with the motor task's newest pose result (no extra model
  call: the pose model is the motor task's), its 4 best ≥ 1.5 s apart (spread over the feed), cropped to the
  casualty's box; cut short when the casualty's verdict comes; `utils-audio_thread.TriageRunner.main_feed`,
  `casualty_flow._main_feed_start/_end`), angle-2 frames (if trauma needed). Crops come from the pose model's person box
  (`casualty_frames=True`: no YOLOE/Sapiens2 gallery on the NX in this mode). Each segment is "published" as soon as
  its frames are known (`gallery_manifest.jsonl` + JPEG crops), saved under
  `~/teleops/data/frame_extraction_sessions/` and in the run folder `images/sent_to_dgx/`.
- **Run record** fields (served on `/runs`): `run_id`, `casualty`, `casualty_id`, `segments` (`t_start`, `t_stop`,
  label), state open/closing/closed; `nx_report` (the rover's half, kept for the files); `dgx_verdict` when it came.
- `hold_run`: the run stays open until the verdict (and until angle 2 when trauma is needed), then `close_casualty()`
  → `GLOBAL STOP` → `CLOSED - every segment published` → the DGX finalises.
- **DGX verdict in** (`_dgx_verdict` via port 9821): stored in the run record, listeners called:
  `Audio_Thread.on_dgx_verdict` prints the one `Trauma (DGX): …` line, writes `trauma_<region>` ICD reports
  (`_trauma_reports`; `time_ago` from the last segment's `t_stop`) - AFTER the casualty's own verdict (a DGX verdict
  that comes first waits, `_final_nx`), so a region the casualty named keeps the casualty's value (the OR rule,
  section 9.1) - and files the merged `final_report.json`. Plain ICD bodies on 9821 → `on_icd_bodies` → reports (team/system replaced by ours).

### 8.5 Evacuation priority — `priority.py`

**The user's rule (2026-11-03): the motor alertness alone.**

| Motor | Legs | Priority |
|---|---|---|
| ABSENT | — | **1** URGENT (rapid evacuation) |
| ABNORMAL | — | **2** URGENT (surgery within 24 h) |
| NORMAL (obeyed, or standing) | an injury on a leg (any type) | **3** PRIORITY (delayed treatment) |
| NORMAL | no injury on the legs | **4** ROUTINE |
| NORMAL | not known (no DGX, its verdict did not come in `PRIO_WAIT_S` = 120 s, the legs not seen, the run ended) | standing **4**, else **3** |
| NOT TESTABLE / not run | — | the Table 9b rule (section 1), unchanged — not in the user's rule yet |

Where the legs come from (`Audio_Thread.priority_of`): **the verbal answer** when it did the trauma task
(`trauma_done`: verbal NORMAL and an injury named; `legs_named`: LegLeft / LegRight of any type); **otherwise the
DGX's trauma verdict** (`priority.legs_from_dgx`: an injury on Leg-Right / Leg-Left → injured; both legs seen
(`frames_seen` > 0) without one → not injured; else not known). Waiting (`_report` → `_legs_due`: motor NORMAL, legs
not known, a DGX `--ip`, trauma frames sent): the verdict's lines say `Evacuation priority: after the DGX's trauma
verdict · the legs`, the priority report (and so the GCS file, which waits for the priority) is held; the verdict on
9821 → `on_dgx_legs` → `_prio_decide`: the Priority lines, `ICD reports: priority`, decision.json / run.json. No
verdict in `PRIO_WAIT_S` after the casualty is done (`_lazy_watch`) or at the exit (`lazy_flush`): decided with the
legs not known. A verdict that comes before the casualty's report is kept (`_dgx_early`).

Output `{value, level, rule, why, inputs, terms, rules[4], complete, gaps, legs_text}`. Console: `Evacuation
priority: N LEVEL · meaning · rule N · legs: no injury (verbal answer)` (motor NORMAL; not known: grey `incomplete:
legs not known`) + `Rules: 1 URGENT YES/NO · 2 … · 3 … · 4 …` (the inputs are not repeated — each was shown when
decided). `time_ago` = the later of motor and verbal observation.

### 8.6 Lazy Assessment — the verbal ABSENT / NOT TESTABLE (2026-10-24, the user)

When the verbal answer is ABSENT or NOT TESTABLE — the model's "ABSENT/NOT TESTABLE": nothing heard after the 2
prompts — **which of the two** is decided by the **Lazy Assessment** (`Audio_Thread.lazy_verdict`), with the trauma
verdict and the person detections, instead of always reporting ABSENT:

| Case | Verbal reported | Why |
|---|---|---|
| 1. The DGX's trauma verdict has an injury on the **head** (any type) | **NOT TESTABLE** (3) | a head injury: the verbal response is not testable |
| 2. No head injury, and the casualty **was detected**: by the rover's pose model (the motor task found the target), the face check before a take (a face position), the eye frames (a face), or the DGX (an injury found / a person judged in the crops) | **ABSENT** (2) | seen, and no answer to 2 speech prompts |
| 3. No head injury, and **nobody was detected** anywhere | **NOT TESTABLE** (3) | the person was not in the frame |

How it runs (`Audio_Thread._report`, `on_dgx_verdict`, `_lazy_decide`):
- **At the casualty's verdict, with a DGX (`--ip`):** the verbal report and the evacuation priority WAIT (the
  priority rested on the verbal then: Unresponsive = motor ABSENT **and** verbal ABSENT → 1 URGENT; since
  2026-11-03 it does not, section 8.5). The console says
  `Verbal: ABSENT or NOT TESTABLE · Lazy Assessment after the trauma verdict` and `Evacuation priority: after the Lazy
  Assessment`; the motor (and ocular) reports go out as usual.
- **When the DGX's trauma verdict comes (port 9821):** one line — `Verbal: NOT TESTABLE · Lazy Assessment · head injury
  (OPEN, the DGX)`, or `Verbal: ABSENT · Lazy Assessment · the person was detected (the pose model, the DGX)`, or
  `Verbal: NOT TESTABLE · Lazy Assessment · nobody detected (not in the frame)` — then the priority lines and
  `ICD reports: verbal, priority`.
- **Decided at once** (cases 2 / 3 on the rover's detections, "no trauma verdict"): no DGX (no `--ip`); no frames went
  to the DGX; or the DGX's verdict came before the casualty's own (then with it).
- **Decided without the trauma verdict** when it does not come within `LAZY_WAIT_S` (120 s) after the casualty is done
  (its angles over), or when the program exits — so the two reports are never lost.
- **Recorded:** the verbal report's `source` is `Lazy Assessment: <why>` (server.py / IRIS show it); `decision.json`
  gets `verbal_alertness_final`, `lazy_assessment {verbal, why}` and the final `evacuation_priority`; `run.json` the
  same; the FINAL REPORT's rover half (`final_report.json`) the decided verbal + priority.
- **Unchanged:** a NORMAL / ABNORMAL answer is reported at the verdict as before; `icd.norm` still reads
  "ABSENT/NOT TESTABLE" as ABSENT wherever no Lazy Assessment runs.
- **The verbal task FAILED (2026-10-31, the user): no Lazy Assessment.** Every take errored - the prompt did not play
  (`aplay` error: the speaker), no microphone - so nothing was recorded and there is no answer to judge
  (`Audio_Thread.verbal_failed`). The verbal is reported **NOT TESTABLE (3)** at once, the priority computed with it,
  the report's `source` = `verbal task failed: <why>`, and one line: `Verbal task failed (the prompt did not play (the
  speaker)): NOT TESTABLE, no Lazy Assessment`. (Seen 10-31: a speaker plugged in after `teleops_humble` was created
  got no `ALSA_CARD` - the container picks the speaker when it is CREATED: `./rover.sh down teleops` after plugging
  one in.) One take errored and the other recorded: the task ran - as before.

---

## 9. ICD reports, server.py and IRIS (on the DGX)

### 9.1 The bodies, their names and the rules (`icd.py`, `gate3_submission.ORDER`)

- One report per prediction, **exactly the 6-key ICD body**, named `<order>_<type>.json`: `01_alertness_motor`,
  `02_alertness_ocular`, `03_alertness_verbal`, `04_trauma_head`, `05_trauma_torso_front`, `06_trauma_torso_back`,
  `07_trauma_arm_right`, `08_trauma_arm_left`, `09_trauma_leg_right`, `10_trauma_leg_left`, `11_evacuation_priority`.
- **ONE report per field per casualty** (Gate 3 takes no second report of a field and no revision; 2026-10-23, the
  user): the first value of a field is its report; a later one is not made and lands in `icd.skipped` + a debug line
  `ICD: casualty N has a <type> report already - <source>'s value V not made`. There are no `_2` files any more.
- **Trauma = the OR of the casualty's answer and the DGX** (2026-10-23 noon, the user): the verbal model's injury list
  is reported at the verdict; the DGX judges the main feed (and any later angle) whatever the answer said, and each
  region it finds that the answer did not name gets its report too; a region both name keeps the **answer's** value.
  Guaranteed by order: the DGX's reports are made only after the casualty's verdict (`on_dgx_verdict` defers to
  `_final_nx` when its verdict comes first). A verbal answer that names an injury still means *trauma not needed*
  (no angle 2).
- `team`/`system` from env `DTC_TEAM`/`DTC_SYSTEM` (defaults `CordieCue`/`mark_1`). Since 2026-11-05 `humble.sh`
  `system_flags` passes `DTC_SYSTEM` = this rover's GCS name: `~/.config/uxv/uav.env` `VEHICLE=UGV<i>` → `mark_<i+1>`
  (rover1 UGV0 → mark_1, rover2 UGV1 → mark_2; only read; a `DTC_SYSTEM` you set wins). `casualty_id`: this run's 1, 2, 3 … (IRIS keeps the global id). Must be 0–99.
- **`time_ago`** = whole seconds from the observation to when the report is made: motor = arm held / last response
  window end / posture; verbal = end of the kept take; ocular = last eye frame with a face; trauma = last frame sent
  to the DGX; priority = later of motor and verbal.
- **When made:** motor, verbal, priority (+ injuries the casualty named) at the verdict; ocular when no more frames
  come (verdict, or after angle 2); the DGX's trauma when its verdict arrives (after the casualty's). Console: `ICD
  reports: verbal, motor, priority` (names only, never JSON).
- **Not posted.** `--post` (real `POST /api/assessment` to the Command Post) comes later — do not build it until asked.

### 9.2 Storage: the NX's RAM for the run

- Every report lives in the NX's RAM (`icd._mem`) for the whole run (this rover script; the warm process forgets it
  at the run's end), with its **proof image** (`icd._img`) when a DGX is given: the camera frame of when that
  report's sensors started their feed (motor/trauma/priority: posture start; ocular: first eye window; verbal: the
  kept take's recording start). Nothing is written on the NX (no `icd_assessment.json`, no `gate3_submission.md`, no
  bodies in `final_report.json`).
- Served read-only on **9865** (all interfaces): `GET /reports` → `{"rover": {system, team, run, started},
  "reports": [{casualty_id, file, path, image, made, size}]}`; `GET /reports/casualty_<id>/<name>.json` (exactly as
  made); `GET /reports/casualty_<id>/<name>.jpg` (its image). `run` = the run's id (start + pid): a restarted rover
  is a new run.
- **At the exit (2026-10-31, the user): the reports nobody has taken are kept up to 20 s** (`REPORTS_WAIT_S`,
  `AudioController.hand_over`, `icd.untaken` / `icd.wait_taken`): they live only in RAM, and the last casualty's
  (the ocular, a Lazy Assessment decided at Ctrl-C) were made in the same second the program exited, so IRIS never
  got them. A report counts as taken when a client GETs its JSON (the listing alone does not). Only with `--ip`;
  `[report] N report(s) not taken by the DGX yet - kept up to 20 s (Ctrl-C: exit now)`, then `The DGX has every
  report` or `!! N report(s) never reached the DGX (IRIS not running? ...)`. Ctrl-C: exit at once.

### 9.3 On the DGX: `server.py` (the viewer) and IRIS (the database), 2026-10-23

- `python3 ~/receive/server.py --ip <NX> [<NX2>]` (two rovers: `--ip A B` or `--ip A --ip B`; `--dir ~/icd`,
  `--server-port`): whenever it starts it shows **every** report the rover has made in this run, then each new one;
  each with a two-line header (`── rover <ip> · casualty NN · global_casualty_id G · <file>` / `   HH:MM:SS · ICD
  valid`) and the JSON exactly as made, coloured token by token (VS Code Dark+). Never exits by itself (Ctrl-C):
  waits for a rover that is down, follows a restarted one (`Started again: rover <ip>`). `global_casualty_id -`:
  IRIS not running / not stored yet (with IRIS running it waits up to 3 s for the id). Stdlib only.
- `python3 ~/receive/iris.py --ip <NX> [<NX2>]` (`--dir`, default `~/icd`): **IRIS**, the database. Pulls every
  report + image of each rover's run and stores `~/icd/reports/<gid>/<name>.json` (byte for byte) and
  `~/icd/images/<gid>/<name>.jpg` (none from the rover: a "NO CAMERA FRAME" picture), and `~/icd/index.json`
  ((rover, run, casualty) → global id, the rover's system). The global id = 1 + the highest folder (the NX's old
  `~/icd`, copied there on 2026-10-23, keeps its numbers), shared by every rover. Never overwrites; restart-safe; one
  IRIS per database (`.iris.pid` / `.iris.lock`). No DGX = no IRIS. Shared code: `~/receive/rovers.py`.
- The NX's `server.py`, `./rover.sh server`, `--iris` and the container's `~/icd` mount are gone (`--iris` stops
  with the pointer; `./rover.sh server` says where it went).

## 10. The DGX side

### 10.1 `run_vlm --ip <NX IPv4>` (`~/receive/dgx_trauma_live.py`)

The DGX's job is **inference only**. Flow:
1. `--ip` checked (strict IPv4, not the DGX's own) → else STOP exit 2.
2. Engine: if no vLLM at `--vllm` (`http://127.0.0.1:8100/v1`), starts it (`serve_qwen35_triage.sh`, ~3 min; tag
   `final`, `--backup-model` for the GRPO backup, `--util` 0.20 of unified memory ≈ 24 GB; `--no-start-engine` waits).
3. Loads the **Sapiens2 7-region segmenter** (`new_gcp_weights/sapiens2_regions_all/best`, min-conf 0.85, min region
   0.005 of the crop) and connects the **Qwen3.5-2B injury model** (`qwen35-triage-final`); prompt v1; vote
   plurality (None weight 0.6, an injury needs ≥ 1 frame); `--decide conf` (default, confidence with T=3) or `vote`.
4. `Link` thread polls `http://<ip>:9843/status` every second: `Waiting for the rover's pipeline`, `Rover connected
   · <ip>`, `The rover is not reachable at <ip> - waiting for it (is --ip the NX's address?)`.
5. `ObcReceiver` polls `/runs`, pulls each finished segment's crops (restart-safe state
   `<out>/pulled/receiver_state.json`). Runs that existed when it started are skipped (`--include-old` judges them).
6. Each segment: every crop → segmenter → per-region view → VLM → per-region class probabilities; console
   `<Label> frames: JUDGED · N frame(s) · so far: …` (a running prediction).
7. Run closed → pool all frames → verdict per region (`verdict.py`: `reported_injury`; classes None/Open/Closed/Burn/
   Amputation) → console **`Trauma: Arm-Left OPEN · casualty 1 · 4 frame(s)`** (once) → files → **POST the JSON to
   `http://<ip>:9821/verdict`** (only 9821; a few tries) → `Sent to the NX · casualty 1` → **one empty line**.
8. Ends when the NX's server refuses for `--done-after` (15 s) after being up, or is unreachable for `--gone-after`
   (180 s); prints `The rover's work is done · N casualty run(s) reported` (no per-casualty repeat). Ctrl-C any time
   (restart-safe).

The DGX shows **nothing of the NX** (no alertness, no priority, no FINAL REPORT) — removed 2026-10-22.
Flags: `--ip` (required), `--stream-port`, `--iris-port`, `--out`, `--vllm`, `--poll`, `--done-after`,
`--gone-after`, `--include-old`, `--exit-after-run`, `--decide conf|vote`, `--no-start-engine`, `--backup-model`,
`--tag`, `--util`, `--debug`.

### 10.2 The payload sent to the NX (`dgx_payload`)

`{run_id, casualty, casualty_id, verdict{region: class}, regions{region: {injury, frames_seen, frames, conf}},
injuries[{region, type}], n_frames, n_segments, latency_s, incomplete, judged, packets[ICD bodies], lines[["Report",
"Trauma (DGX): …"]], at}`. Sent again since 2026-11-03 (`post_verdict` in a background thread, after the DGX's own
trauma reports). The NX uses only `injuries`, `regions[Leg-*].frames_seen` and `judged`, for the priority's legs.

---

## 11. The console

### 11.1 `colorize.py` (the program's stdout → the terminal)

- Every line: a **badge** (component name on its colour, 14 wide; sub-components `Motor` (of Audio_Thread) and
  `Occular` (of Trauma_Thread) start with 2 characters of the parent's colour). Components: Launcher, Audio_Thread,
  Trauma_Thread, Motor, Occular, Triage, Speaker, Mode, Camera, Bridge, Smoke, Camfeed, System, Loader, RC, Report,
  Priority. Tags in program output: `[audio]`, `[extract]`, `[motor]`, `[ocular]`, `[report]`, `[priority]`,
  `[mode]`, `[rc]`, `[loader]`, `[triage]`, `[prompt]`, `[camera]`, `[bridge]`, …
- Colours: **red** error, **yellow** warning/fallback, **green** a model's prediction, bold section heads; Report /
  Priority lines carry `[[colour:text]]` markup (red urgent/bad, yellow degraded, blue normal/routine, grey not tested).
- **REWRITE rules** turn technical lines into short ones (e.g. `-- FRAMES posture -> run… 2 frame(s)…` → `Trauma
  frames: POSTURE · 2 frame(s) to the DGX`; `Prompt 1: "…"` → `Motor prompt 1: "…"` / `Verbal prompt 1: "…"` by
  component; `verbal: X injuries: …` → `Verbal result: X · injuries named: …`).
- **DETAIL patterns** hide specifics on screen unless `--debug` (paths, settings, per-window details, `serving …`,
  `DGX viewer: …`). **Every raw line still goes to `~/teleops/stdout/debug_<stamp>.txt`** — so redundant lines must not
  be printed at all (hiding is not enough).
- **Hidden-line protocol** (never shown, never logged as text): `@@STAT fps=… vram=…` (status box values, sent by
  `CameraWatchdog` only when `TELEOPS_COLORIZE=1`), `@@CD …`/`@@CD-END …` (countdowns drawn in place), `@@GAP`
  (a casualty's end: one empty line, also in the debug log).
- Folds known harmless noise (PyTorch "compute capability 8.7" warning, ROS rcutils serdata notice), shows
  tracebacks in red, turns argparse errors into `unrecognized flag --x (did you mean --y?)`.
- `Trauma: NEEDED` is shown once per casualty whatever the reason text.

### 11.2 What is shown — the "once" rule (the user's, 2026-10-22)

Each prediction/decision has ONE line, printed when it is made: Posture, Take n (per-take predictions),
`Motor result`, `Verbal result`, `Trauma: NEEDED` (once), `Ocular` (when final), `Trauma (DGX)`. The REPORT adds only
the priority + rules. There is **no FINAL REPORT** on either console (the NX still writes `final_report.json` with both
halves). Keep every number with its noun/unit ("2 frame(s) to the DGX", not "2 to the DGX") — simple, not cryptic.

### 11.3 The status box (top right)

Grey-blue box, black text, redrawn every **0.1 s**: `STATUS hh:mm:ss`, `Camera nn.n fps` (from the source's own rate;
"no frames" after 2 s silence; "-" when no camera), `GPU %` (Orin load file `/sys/devices/platform/gpu.0/load`, mean
of the last 1 s), `CPU %` (`/proc/stat`, mean of 1 s), `VRAM` (PyTorch reserved in the pipeline process), `RAM used /
total` (`/proc/meminfo`; the Orin GPU shares it). Text is wrapped 27 columns short of it; it is wiped before every new
line (no copies in scrollback) and overwritten in place on timer redraws (no flicker). Needs ≥ 100 columns and ≥ 12
rows; `TELEOPS_STATBOX=0` turns it off; `ui.sh` launcher lines are narrowed the same way.

### 11.4 A casualty's end = ONE empty line

`AudioController._mode(TRAVEL)` after a casualty → `_casualty_over`: if its trauma run got frames and the DGX's
verdict is not in yet, the empty line waits (`_gap_due`) and is printed **right after** the `Trauma (DGX)` +
`ICD reports: trauma …` lines; if the next casualty starts first (`_assess` → `end_due`) or on Ctrl-C, it is printed
then, and a late DGX line carries `· casualty N` to say whose it is. No trauma run → printed at Travel. Through
colorize it is the hidden `@@GAP` (colorize drops plain empty program lines); without colorize a plain empty line.
The DGX prints one empty line after each casualty too.

### 11.5 Launcher style (`ui.sh`)

Same badges (`Launcher`), `say` / `sayd` (debug only) / `warn` / `err` / `die "what" "fix"` → `[Launcher] STOP: …` +
`fix: …`, exit 2. PIDs in messages always come with the program name: `PID 107141 "run_gate2.py"` (`pid_names`).

---

## 12. Files on disk

### 12.1 NX (paths on the host; in the container `~/teleops/data` = `/data`)

| Path | Content |
|---|---|
| `~/teleops/data/recordings/<YYYY-MM-DD_HH-MM-SS>/` | **One per run, never overwritten**: `run.json` (command, launcher, every file, each casualty's results, exit), `NN_<casualty>_audio_take<n>.wav` (8-ch), `NN_<casualty>_motor_<step>.mp4`, `images/sent_to_dgx/`, `verbal/<casualty>/attempt_<n>/` (hard links). No whole-run camera video (`checks.RECORD_FEED = False`). |
| `~/teleops/data/triage_runs/<casualty_HHMMSS>__<YYYYMMDD_HHMMSS>/` | **One per casualty**, readable (`casualty_folder.py`): `README.txt` (START HERE: results, timeline, every file), `decision.json`, `final_report.json` (no ICD bodies: they live in the NX's RAM for the run), numbered step folders (`1_posture/`, `2_motor_prompt_1/`, `3_eyes_during_motor_prompt_1/`, `4_verbal_prompt_1/` with each audio stage, …), `raw/motor`, `raw/verbal`, `raw/ocular` (the programs' own records; step folders hard-link them). |
| `~/teleops/data/frame_extraction_sessions/` | The trauma server's runs/segments/crops/manifests (served on 9843). |
| `~/teleops/data/warm/` | `request.json`, `state` (`idle` / `running <id>`), `run.log`, `keys`, `models`, `pid`. |
| `~/teleops/data/mavros_bridge.log` | The bridge. |
| `~/teleops/stdout/debug_<stamp>.txt` | Every console line of a run with its time (+ `DEBUG` lines), then the `TIMINGS` table. |
| `~/icd/` on the NX | IRIS's old database (until 2026-10-23), copied to the DGX's `~/icd`; no longer written. |
| `~/teleops/data/test_clips/`, a sample casualty folder | Kept bench material (forward-then-reverse clips; a file source loops, and a plain loop's jump looks like movement). |

### 12.2 DGX

| Path | Content |
|---|---|
| `~/receive/dgx_live_results/<run_id>/<segment>/video_predictions.jsonl` | Each segment's frames (per-region readings). |
| `~/receive/dgx_live_results/<run_id>/video_predictions.jsonl`, `verdict.json`, `icd_assessment.json` | Pooled frames + aggregate; the final verdict (torso facing, latency after GLOBAL STOP); the trauma ICD bodies (not sent). |
| `~/receive/dgx_live_results/annotated/<run_id>/<segment>/f*.jpg` | Annotated crops. |
| `~/receive/dgx_live_results/pulled/` | Pulled crops + `receiver_state.json` (restart-safe). |
| `~/receive/stdout/debug_<stamp>.txt` | Every receiver line. |

---

## 13. Configuration (where each knob lives)

| Knob | Value | Where |
|---|---|---|
| Trauma server port / VLM port / reports port | 9843 / 9821 / 9865 | `Trauma_Thread.PORT`, `VLM_PORT`; `icd.REPORTS_PORT` |
| Angles per casualty | 2 | `Trauma_Thread.TRAUMA_ANGLES` (`--angles`) |
| Angle-2 capture | 10 s from the HOLD on, a frame every 0.2 s, best 2 | `utils-audio_thread.TRAUMA_FEED_DURATION` (`--trauma-feed`), `ANGLE_EVERY_S` |
| Main feed | 10 s from the posture on, a frame every 0.5 s, best 4 ≥ 1.5 s apart | `TRAUMA_MAIN_FEED_DURATION` (`--trauma-main-feed`), `TRAUMA_MAIN_FEED_FRAMES`, `MAIN_FEED_EVERY_S`, `MAIN_FEED_GAP_S` |
| Trauma frames posture / obeyed | 2 (≥0.5 s apart) / 2 (≥0.3 s apart) | `TRAUMA_POSTURE_FRAMES/GAP_S`, `TRAUMA_OBEYED_FRAMES/GAP_S` |
| Verbal takes / seconds | 2 / 8 | `VERBAL_ATTEMPTS`, `VERBAL_RECORD_S` (override `triage/config.yaml`) |
| Verbal chain | `verbal` (old processing, new models) | `triage/config.yaml verbal.dir` |
| Motor response window | 5.0 s | `MOTOR_RESPONSE_S` (config `timing.response_s` 5.3) |
| Posture window / tries | 2.0 s / 3 | `triage/config.yaml motor.timing` |
| Motor prompt test | `raise_arm` | `triage/config.yaml motor.prompt.test` |
| Sitting support | `always_supported` (`--lidar` → lidar) | `triage/config.yaml motor.support.method` |
| Presence rule | 8 frames, ≥2 with box + ≥10 kps @0.5 | `PRESENCE_*` in `utils-audio_thread.py` |
| Flow gap / ocular min / max / wait max | 2.0 / 5.0 / 20 / 120 s | `casualty_flow.GAP_S`, `OCULAR_MIN_S`, `Trauma_Thread.OCULAR_MAX_S`, `WAIT_MAX_S` |
| Ocular | fps 15, target 30 frames, min 10, area 4000–30000, **open < 30 % = CLOSED else OPEN** (2026-11-04, `eyes.OPEN_MIN_PCT`; NOT_TESTABLE: unreadable ≥ 0.4 with open = closed), det 640, ROI 3×/256, 4 threads | `ocular/config.yaml` |
| Camera source / fallback / rotation | `fcb` / `ros` / ccw90 (+180 with `--flip`) | `Trauma_Thread.SOURCE`, `FALLBACK_SOURCE`, `frame_sources.CAMERA_ROTATE` |
| Status box | 0.1 s redraw, CPU/GPU mean 1 s, box 26 wide, ≥100 cols | `colorize.BOX_*`; `checks.STAT_EVERY_S` |
| Team / system | `CordieCue` / `mark_<i+1>` from the GCS `VEHICLE=UGV<i>` (default `mark_1`) | env `DTC_TEAM` / `DTC_SYSTEM` (`icd.py`; `humble.sh system_flags`) |
| DGX engine | :8100, `qwen35-triage-final`, util 0.20 | `dgx_trauma_live.py` flags, `serve_qwen35_triage.sh` |

---

## 14. Testing and verification

**Order of preference: static → sensor-free unit checks → dry-runs → bench run on recorded material → live.** Never
start a real run on the NX without telling the user first (it takes the camera/Pico/port locks they need).

- **Static:** `python3 -m py_compile`, `pyflakes` (compare against the pre-change warning list; a few "imported but
  unused" in `checks.py` are deliberate import checks), `bash -n` for scripts.
- **Python 3.10 in the image without touching anything:**
  `sudo -n podman run --rm --network none -v ~/teleops:/t:ro --entrypoint python3 localhost/teleops:humble -c "import sys; sys.path.insert(0,'/t'); import Audio_Thread, Trauma_Thread"`
  (add `-i` to pipe a script on stdin).
- **Launcher dry-runs (safe, no locks):** `./rover.sh teleops --flip --ip <DGX> --dry-run`, with/without the flag
  you changed, `--trauma-bypass --dry-run`, and a STOP case (e.g. no `--ip`). Check the exit code and, with
  `--debug`, the `command:` line. Note: a `--fcbros` dry-run that passes the checks would START `fcb_jazzy` if it is
  down — check `podman ps` first.
- **In-repo tests:** `tests/casualty_flow_check.py` (6 timing cases with stand-ins), `tests/pico_sim_test.py` (fake
  Pico; the "leak" mode must pass 6/6) — run in `teleops_humble`.
- **Stand-in style checks used during development (2026-10-22, on the DGX against a copy of the code):** reports/IRIS
  (28 checks), DGX→NX link via the real `dgx_payload`/`post_verdict` + the real 9821 listener (14), port overrides
  (8), trauma-needed 2nd angle (with stand-ins for camera/models/trauma server), "nothing shown twice", the casualty
  end line, the status box in an emulated terminal (pyte), key escape sequences. They import the real modules and
  replace only hardware/models; they are not stored in `~/teleops` — rebuild them in that spirit when needed.
- **Bench run without hardware** (only when the user agrees): `./rover.sh --audio-test --file
  /home/rover1/teleops/data/test_clips/<clip>.mp4 --verbal-wav /data/<take1>.wav /data/<take2>.wav --no-speaker
  --trauma --ip <DGX> --debug`; read progress from the newest `stdout/debug_*.txt`. To drive a run yourself, start it
  in a detached tmux session on the NX and send keys (`tmux send-keys -t <session> g`); never `pkill -f` a pattern
  your own command line contains.
- **Live checks of the network path without the pipeline:** a throwaway `python3 -m http.server`-like listener on the
  NX port for ~10 s + `curl` from the DGX (used 2026-10-22 to prove 9843/9821/9865 are open — no firewall).

---

## 15. Operating runbook and troubleshooting

### 15.1 Start sequence

1. NX: containers up (`./rover.sh up`), MAVROS/rover side as the rover team runs it. Camera: direct (a running fcb_jazzy is stopped automatically)
   or `--fcbros` (fcb_jazzy up). Check `free -m` (≥ 8 GB free for the full pipeline).
2. Optional: `./rover.sh load --flip` once (models stay; later runs start in seconds; `load` needs no `--ip`).
3. NX: `./rover.sh teleops --flip --ip <DGX IP>` → waits in TRAVEL for HOLD. It prints `DGX link · <DGX IP>`
   and `ICD reports on port 9865 · server.py on the DGX shows them`.
4. DGX (optional): `python3 ~/receive/server.py --ip <NX IP>` (the reports, live) and/or `python3 ~/receive/iris.py
   --ip <NX IP>` (IRIS: stores them in `~/icd`). Either may start any time: it gets every report of the run so far.
5. DGX: `run_vlm --ip <NX IP>` (starts the engine if needed, ~3 min the first time) → `Rover connected · <ip>`.
6. At each casualty: HOLD (RC CH5 middle, or H). Done → the pipeline sets GUIDED (the mission drives on; move CH5 to
   GUIDED). Trauma needed → the pipeline sets MANUAL → CH5 to MANUAL, drive to a 2nd side → HOLD → then GUIDED.
7. Stop: `Q` or Ctrl-C (closes the open casualty, keeps serving crops) → Ctrl-C again exits. `./rover.sh unload` to
   free the models.

### 15.2 Common problems

| Symptom | Cause / fix |
|---|---|
| `STOP: --ip … is this NX's own address` | `--ip` is the DGX's address (DGX: `hostname -I`); or leave it out (no DGX). |
| `STOP: --ip X is this NX's own address` | Sides swapped: the NX gets the DGX's address. |
| DGX `The rover is not reachable at X` / never "Rover connected" | Wrong `--ip` on the DGX (the NX moved: was .133, now .128), or the pipeline is not running (9843 only listens during a run). Check from the DGX: `curl -s -m3 http://<NX>:9843/status`. |
| `Camera … 0 fps` / "no frame for Ns" with direct mode | Oppila board needs a 12 V power cycle after the stream was closed; or use `--fcbros`. (`fcb_jazzy` holding the camera is no longer an error: a direct run stops it, 2026-10-23.) |
| `STOP: another teleops program is using the port_9843: PID … "Audio_Thread.sh"` | A previous run still serving crops (it waits for a 2nd Ctrl-C) — finish it, or `--force`. |
| Keys show `(got '\x1b')` | Old key reader in a warm process started before the 2026-10-22 fix → `./rover.sh unload`. |
| REPORT still shows Ocular/Verbal/Motor cells or a FINAL REPORT appears | The warm process has old `report.py`/`Audio_Thread`… loaded → `./rover.sh unload` and start again. |
| `No MAVROS · the keys H / G / M drive the modes` | `/mavros/state` silent (rover_humble/MAVROS down or the bridge cannot reach the net side — the Wi-Fi dongle must be listed in `docker/cyclonedds_net.xml`). Keys still work (DUMMY flags). |
| Pico: take recorded but nothing after, or no Pico | See `PICO_CHANGES.md`; `tests/pico_sim_test.py`; a stuck thread in the warm process may hold `/dev/ttyACM*` → `./rover.sh unload`. |
| Ocular "NOT TESTABLE"/odd results | See 8.3 weakness; faces too far/turned; check `raw/ocular/*/crops/`. |
| NX swaps / LiDAR+MAVROS drop | Another big model (llama-server) on the NX; free memory. |
| `--iris` stops at start | IRIS runs on the DGX now: `python3 ~/receive/iris.py --ip <this NX>` there. |

---

## 16. Rules for working on this system (the user's — follow them)

1. **Edit only `~/teleops` on the NX** (and `~/podman_rover` only when explicitly asked). Never change other teams'
   files, containers (`fcb_jazzy`, `rover_humble`, `person_geo`, `person_fusion`, `gate1_geo`…), images, workspaces.
   Read-only inspection is fine when asked. Do nothing big (installs, builds, refactors) without asking.
2. **Every change lands on the NX in the same step** (no work left only on the DGX). Before pushing a file, md5-check
   that the NX copy is still the one you edited from (others edit too); push with `rsync -r` (no `-t`); verify md5
   after; back up what you change (locally) first.
3. **No surprise runs.** Tell the user before any real pipeline run on the NX; check
   `sudo podman exec teleops_humble ps -eo pid,etime,args` and `data/warm/state` first. When asked for a code change,
   verify with sensor-free code (no camera, Pico, GPU, ROS) unless told otherwise; "without testing" means static
   checks only.
4. **After any launcher (`*.sh`) edit: dry-runs** with and without the new flag (`set -e` traps).
5. **No JSON on the console**, short lines, no file paths / `===>` / bracketed internals (they go to the debug log).
6. **Each prediction/decision shown ONCE**; no FINAL REPORT; a casualty ends with ONE empty line; the DGX shows only
   its inference.
7. **Simple, not cryptic:** keep each number's noun/unit.
8. **IPs never guessed or discovered**; each side's `--ip` names the other; on the NX optional (none = no DGX), on
   the DGX's programs required.
9. **Ports keep one job each** (9843 stream, 9821 DGX JSON, 9865 reports).
10. **One report per field per casualty** (Gate 3); trauma = the OR of the answer and the DGX, the answer first.
10. Messages naming another process give PID + program name (`ui.sh pid_names`).
11. **Pico code:** keep the three `pico_driver.py` copies identical; re-check `PICO_CHANGES.md` whenever new Pico/verbal
    code arrives; run the fake Pico first.
12. Don't build `--post` (posting to the challenge server) until asked. Don't run `~/pipeline-backup/push_branch.sh` (it pushes)
    unless asked; never git init/commit/push in `~/pipeline-backup`.
13. `#export` (only when the user writes it) = copy the NX code to `~/NX_rover1_pipeline` on the DGX (weights excluded).
14. The user's runs use `--flip`. Their camera often points at an empty office: a person must be in view for motor/
    ocular/trauma results to mean anything.

---

## 17. Known issues, open items, planned work

- **Ocular input quality (found 2026-10-22, report only):** see 8.3 — fallback "top 60 %" crops on small/turned faces;
  newer logic exists in `~/eye_classifier_nx/pipeline.py` (needs the `1k3d68.onnx` landmark model from there; it would
  run on CPU — our image has no TensorRT, so their TRT engines don't load as-is). A smaller fix: don't count fallback
  crops, remove the upper area limit, adopt their vote rule. Not done — the user decides.
- **Mic steering:** all LiDAR steering code was deleted on 2026-10-22 at the user's request (no backup) to rebuild from
  scratch. Known facts for the rebuild: calibration `~/calib_work/EXTRINSICS.yaml` (= `~/geo_ws/.../extrinsics.yaml`;
  koide3; lidar → `fcb_camera_optical_frame` of the SIDEWAYS raw image; fx 1790.8 fy 1788.1 cx 936.3 cy 503.5 at
  1920×1080; valid only at 1× zoom, stabilizer on, day mode, mount of 2026-10-21); reusable geometry
  `~/geo_ws/src/person_geolocation/person_geolocation/geometry.py` (numpy+PyYAML: `Geolocator.project`, `pixel_ray`,
  `locate_box`, `locate_mask`); the LiDAR band covers only ±16.6° vertical (a standing face closer than ~3.5 m is above
  it); the Python `blickfeld_scanner` 2.20.6 in `teleops:humble` reads the LiDAR directly (tested read-only: 3 scans of
  9,774 points, ~0.6 s each in Python; `get_point_cloud_stream(as_numpy=True, reference_frame=…)` should be faster);
  co-existence with the autonomy's driver is untested; mic array ≈ at the camera (array axes x right, y up, z forward).
- **`--post`:** later (Ground Control System settings unknown).
- **`DTC_SYSTEM`** passed into the container since 2026-11-05 (`humble.sh system_flags`, from the GCS `VEHICLE`).
- **Warm process restart needed** after today's changes (8.x / 15.2).
- **`casualty_flow.py` docstring** says "no Change"; the 2nd angle lives in `Audio_Thread.py` (`more`, `_after_angle`,
  `_next_angle_flow`).
- **Backups:** `~/pipeline-backup` = branch `time-optimised` of the upstream Gate-3 repository (named `pipeline-backup` until
  2026-10-23; laid out like `main` since then; pushed by `./push_branch.sh "msg"`); the DGX code = branch `dgx` (`~/dgx-backup/push_dgx.sh` on the DGX). The DGX
  export `~/NX_rover1_pipeline` predates 2026-10-22's changes (refresh only when asked).
- `~/calib_work/LIDAR_CAMERA_FUSION.md` still mentions the deleted `~/teleops/lidar_xyz` (not our file).
- Ideas staged on the user's laptop (`~/_claude_/pipelining/rover_deploy_20261021/ROVER_PLAN.md`): LiDAR on by default,
  a "both arms" motor prompt, a shorter verbal prompt.

---

## 18. Document index (and what is stale)

| Doc | Use it for | Stale parts (as of 2026-10-22) |
|---|---|---|
| `PIPELINE.md` | This complete context | — |
| `README_PIPELINE.md` | Overview + casualty-folder layout | Reports section rewritten 2026-10-23; "Ocular: … from angle 1 / gallery angles" wording, verbal chain intro (see 8.2 and `triage/verbal_nulling/TELEOPS_CHANGES.md`). |
| `triage/verbal_nulling/TELEOPS_CHANGES.md` | The audioNulling verbal chain in teleops (`verbal.dir: verbal_nulling`, 2026-10-23, another session) | — |
| `ABOUT.md` | Deep history, every past decision, model/stack notes (torch on the Orin) | Much is historical; the "History" section is dated; LiDAR steering sections removed. |
| `FLAGS.md` (+ copy in `~/podman_rover`) | Every flag | Current for `--ip`. |
| `CASUALTY_FLOW_PLAN.md` | The user's flow plan and timing cases | Predates the 2nd angle. |
| `pipeline-ros.md` | Every ROS topic/service/node, DDS details | §6 steering note only. |
| `PICO_CHANGES.md` | Pico driver changes + re-check list | — |
| `TIMING_STRATEGY.md` | Timing analysis of 2026-10-21 | — |
| `triage/verbal_gated/TELEOPS_CHANGES.md` | Our edits to the audio team's chain | — |
| DGX `~/big_vlm/finalised_pipeline/README.md` | The trauma pipeline, engine, batch use | Mentions port 8090 and the old OBC/Orin addresses. |
| DGX `~/receive/dgx_trauma_live.py` docstring | The receiver | Current. |

---

## 19. Glossary

| Term | Meaning |
|---|---|
| NX / rover1 / OBC | The rover's Jetson Orin NX (on-board computer). |
| DGX / Spark | The NVIDIA DGX Spark running the trauma VLM. |
| Travel / Stand-By / Change | Pipeline modes: driving / assessing at a casualty / driving to the next angle. |
| GUIDED / HOLD / MANUAL | ArduRover flight modes (2026-10-23): the autonomy drives / the teleoperator's trigger ("run now"; also the E-STOP) / the pilot drives. |
| DUMMY flags | No MAVROS: the terminal keys stand in for the RC. |
| Casualty flow | The default per-casualty schedule (posture → motor/verbal turns). |
| Take | One verbal recording (10 s) after a verbal prompt. |
| Trauma run / segment | A casualty's trauma frames on the NX server: one run per casualty, a segment per group of frames (posture, obeyed, angle 2). |
| Trauma needed | Not (verbal NORMAL and an injury named), or `--trauma`. |
| Angle 2 | The 2nd view of the casualty after Change. |
| ICD body / report | One `POST /api/assessment` JSON body (6 keys); one file `<order>_<type>.json`. |
| IRIS | ICD-Report-Image System: reports + proof images in `~/icd` - on the DGX since 2026-10-23 (`~/receive/iris.py`). |
| Main feed | The main angle's background recording (`--trauma-main-feed`, 10 s from the posture on) → its best frames to the DGX. |
| Warm process | `warm.py`: models kept loaded between runs. |
| Status box | The top-right live box (fps, GPU, CPU, VRAM, RAM). |
| `@@STAT` / `@@CD` / `@@GAP` | Hidden lines from the program to colorize (status values / countdowns / casualty end). |
| Occular | The console badge of the ocular task (spelled so in the code). |
| run_vlm | Alias on the DGX for `~/receive/dgx_trauma_live.py`. |
| koide3 | The camera–LiDAR calibration tool (`direct_visual_lidar_calibration`). |

---

## 20. Change log of 2026-10-22 (what moved today, newest last)

- Whole-run camera recording off; per-step recordings only. Old test data deleted (bench samples kept).
- ICD reports: one strict body per prediction, chronological ids, correct `time_ago`; ocular waits for more frames;
  no JSON on the console; `server.py` + port 9865; ports 9843 (was 8090) / 9821 / 9865.
- Trauma needed → Change + a 2nd angle (2 s, 2 best frames) instead of ending the casualty.
- IRIS (`--iris`) with global ids and proof images.
- LiDAR: checked; mic steering (`--steer`, `steer.py`, `lidar_xyz/`) **deleted** for a rebuild.
- Prompts printed with their words again (`Motor prompt n: "…"`, `Verbal prompt n: "…"`).
- Status box (0.1 s), `TELEOPS_STATBOX`.
- Escape sequences in the terminal keys ignored; `rc` reloaded per warm run.
- DGX receiver: the stale default address caused "no crops"; after a brief auto-discovery, **`--ip` became mandatory
  on both sides, each naming the other**; `server.py` needs no address.
- Ocular deferred to one vote after angle 2 (no partial verdict); Ctrl-C in Change still votes and reports the eyes.
- Ocular check vs `eye_classifier_nx` (report only, section 8.3/17).
- "Each decision once": no FINAL REPORT on either console; REPORT = priority + rules; `Verbal result` line shown;
  `Trauma: NEEDED` once; DGX = inference only, JSON to 9821 only, no end-summary repeat; 9843 GET-only.
- `Trauma frames: … 2 frame(s) to the DGX` (unit kept).
- A casualty's end = ONE empty line (NX: after the DGX's lines when they are coming; DGX: one line).
- This file.

### 2026-10-23
- The audioNulling verbal chain (`triage/verbal_nulling/`, `verbal.dir: verbal_nulling`, `verbal.ignore: [2]` after
  the array's rewire, Whisper large-v3-turbo FT, steering at the face from the take's own frame): another session, see
  its `TELEOPS_CHANGES.md`.
- **Reports**: ONE per field per casualty (no `_2`); kept in the NX's RAM for the run with proof images, served on
  9865 with a run id; **server.py and IRIS moved to the DGX** (`~/receive/server.py`, `iris.py`; `--ip A [B]`, every
  report whenever they start, never exit; IRIS = `~/icd` on the DGX, global ids across runs and rovers); the NX's
  `server.py`, `./rover.sh server`, `--iris` and the `~/icd` mount are gone.
- **Trauma = the OR** of the casualty's answer and the DGX (a region both name keeps the answer's); the DGX's
  reports come only after the casualty's verdict.
- **`--trauma-main-feed S`** (10): the main feed in the background → the DGX. **`--trauma-feed S`** (10): a later
  angle's camera from the trigger on, with a countdown (was 2 s).
- **`--ip` optional on the NX** (none = no DGX); own-address check also from the interface list.
- **Posture fix**: nobody in view → `Posture: none · nobody in view` (printed after the presence rule; was the stray
  box's posture, e.g. STANDING → "ambulatory" → priority 4).
- **`./rover.sh kill` / `./rover.sh prep`** (`clean.sh`): every gate-3 program stops / what a run does not need stops.
- **Direct camera runs stop fcb_jazzy themselves** (`rover.sh teleops` and `run_lib.check_camera`): it starts at every
  boot and held the camera, so every default run stopped with `fcb_jazzy holds the camera` until `./rover.sh down
  fcb` was typed (the direct runs after it: ~61 fps). `--dry-run` only says it would; `./rover.sh load` leaves it.
- **`./rover.sh --rc`**: just the RC (rover modes, CH5, refused modes, arming, the pipeline's reactions with stand-ins;
  never commands the rover). Every rover mode change is now a console line (`Rover mode: A -> B`), not debug-only.
  The pipeline no longer asks for a mode the rover is in already. The bridge's net profile
  (`docker/cyclonedds_net.xml`) + `wlx00c0cab39c88`, as the autonomy stack's `cyclonedds_wifi3.xml`.
- **The vehicle's modes changed** (the rover team's mission `casualty_orbit6` + the custom ArduRover build; the RC's
  CH5 = GUIDED / middle / MANUAL): the trigger was GUIDED; now the CH5 middle (LOITER first, **HOLD** since 16:55 -
  `~/podman_rover/TELEOPS_HOLD_SPEC.md`); when a casualty is done the pipeline sets **GUIDED** (was MANUAL) so the
  mission drives on; trauma needed → MANUAL (Change) → HOLD = the next angle; GUIDED in Change = no more angles. The
  pipeline changes the mode **only from HOLD** (never out of the teleoperator's MANUAL / GUIDED). Keys: **H** = HOLD,
  G G = GUIDED (twice within 2 s), M = MANUAL, Q = quit.
- **HOLD trigger + the mission's casualty id + the E-stop guard** (TELEOPS_HOLD_SPEC.md 0, 2026-10-23 ~17:30): the bridge
  carries `/mission/assess_target` + `/mission/current_casualty`; at a HOLD the mission's id becomes the ICD
  `casualty_id` (a 2nd Stand-By of the same casualty keeps it: no second set of reports); a HOLD at no casualty (0) is
  an E-stop: ignored. `--rc` shows both (CH5 middle = HOLD).
  `rc.py`, `Audio_Thread.py`, `Trauma_Thread.py` (`--assess-mode`, `--guided-mode` = the old name), `audio_tests.py`,
  `checks.subscribe_mode(on_start=)`, `colorize.py`, the launchers' help, the docs.

### 2026-10-24
- **The RØDE fallback microphone** (the audio team's `~/S2T2T/fallback_pipeline` on the DGX): no Pico 8-mic array on
  USB -> the RØDE VideoMic GO II (USB) with VAD -> Whisper -> LFM, no beamforming; both -> the array; neither ->
  **SERIOUS ERROR: no microphone**. `triage/verbal_nulling/TELEOPS_CHANGES.md` (2026-10-24).
- **IRIS gives the global_casualty_id at the casualty's START** (the user: "the runs must bring the global_casualty_id
  at the time of run start"): `icd.casualty_started()` (called by `Audio_Thread._new_id`) lists each Stand-By on
  `GET /reports` ("casualties") before any report; IRIS (`~/receive/iris.py`) gives it the next global id at once
  (`casualty 3 started -> global_casualty_id 17`) and later files its reports + proof images under it; `server.py`
  shows `casualty 03 started · global_casualty_id 17`. The same casualty again in the run keeps its id; a new run =
  new casualties. Checked on the DGX with a fake rover (the new icd.py): ids at the start, reports + images stored,
  the NO CAMERA FRAME picture for a report without one.
- **The 20.8 cm mic array** (another session, ~02:29; `triage/verbal_nulling/TELEOPS_CHANGES.md`): `mic_array.ARRAYS`
  `ring21` (default) / `ring18` (the first array, for its old takes), `triage/config.yaml verbal.mics: {array: ring21,
  mirror: true}`, `verbal.ignore: [6]` (Mic 7). Open, for the user: Mic 8's height (+4 cm, as given) and whether the
  mirror stays on with the new wiring (the first live take shows it: camera and mics on the same side).
- **`G G` = GUIDED** in the terminal (`rc.CONFIRM`, another session): one `G` only says the rover would drive.
- **The MAVROS bridge**: `/mavros/rc/in` (the Cube streams it at ~390 Hz over USB) is received only while something on
  the loopback network subscribes to it (fcb_jazzy's RC knob, `--rc`) and forwarded at most 20 Hz - it cost ~60 % of a
  core. `--rc` now says when the Cube gets no RC receiver input (its RC messages with 0 channels, RSSI 255).
- `./rover.sh load` no longer needs a microphone (only `teleops` runs check it).
- **fcb_jazzy no longer starts at boot** (the user): `./rover.sh boot` (the @reboot crontab line, `./rover.sh
  autostart`) starts only rover_humble. fcb_jazzy starts with `./rover.sh up fcb`, or by itself with a `--fcbros` run.
- The automatic stop of fcb_jazzy for a direct-camera run is one line under the **Camera** badge
  (`fcb_jazzy (the ROS camera driver) stopped automatically (4 s) · the direct driver (fcbbbb) takes the camera ·
  keep it: --fcbros`); `--dry-run`: "would be stopped".
- **Lazy Assessment** (section 8.6): the verbal ABSENT / NOT TESTABLE is decided with the DGX's trauma verdict (head injury → NOT TESTABLE) and the person detections (seen → ABSENT, nobody → NOT TESTABLE); the verbal + priority reports wait for it.

### 2026-10-31
- **A failed verbal task** (every take errored, e.g. the speaker) is reported NOT TESTABLE at once - no Lazy
  Assessment (section 8.6). Before, it went through it and came out ABSENT (a person was seen), which set the priority.
- **The exit keeps the untaken reports up to 20 s** for IRIS / server.py (section 9; `REPORTS_WAIT_S`): a run ended
  with Ctrl-C right after the last casualty lost its ocular / verbal / priority reports.
- Files: `Audio_Thread.py` (`verbal_failed`, `REPORTS_WAIT_S`, `AudioController.hand_over`, `_report`), `icd.py`
  (`untaken`, `wait_taken`, `_fetched`), `audio_tests.py` (the bypass exit). Backup:
  `~/teleops_backup_20261031a_verbal_fail_handover.tgz`.
- **`--cw90`** (the user): every CAMERA frame turned 90 deg clockwise (camera mounted sideways: a 1080x1920 portrait
  picture; with `--flip` ccw90) instead of `frame_sources.CAMERA_ROTATE`, for this run only. The audio's face steering
  gets the same turn (`checks.open_camera` sets `TELEOPS_UPRIGHT`; `face_target.upright()` reads it, `ray()` uses it).
  A `--file` clip is never turned (ignored with a warning); no camera (`--rc`): ignored. The launcher line shows
  `camera: direct, turned 90 cw`. Files: `frame_sources.py` (`open_source(cw90=)`, `turn_of`), `checks.py`,
  `Audio_Thread.py`, `audio_tests.py`, `Audio_Thread.sh`, `Teleops.sh`, `triage/verbal_nulling/face_target.py` +
  `audioPipe.py`. Not in the standalone `Trauma_Thread.sh`. Backup: `~/teleops_backup_20261031b_cw90.tgz`.
- **The camera is mounted sideways again (10-31, later): `CAMERA_ROTATE = "cw90"` is the default** (`frame_sources.py`;
  `face_target.CAMERA_ROTATE` / `UPRIGHT` "cw90", `audioPipe.FACE_FRAME_WH` (1080, 1920)). Checked on Gate-2's frame of
  the same camera (its `--rotate 90` = cv2 clockwise gives an upright 1080x1920 picture). Every camera frame is now a
  portrait picture, as before 10-24; `--cw90` changes nothing now. The face steering is always told the camera's
  actual turn (`TELEOPS_UPRIGHT`, so `--flip` steers right too). The 10-24 "camera upright, none" notes are history.
  Backup: `~/teleops_backup_20261031c_camera_cw90_mount.tgz`.
- **The 2nd angle only for an unresponsive casualty lying down** (10-31, the user): verbal ABSENT / NOT TESTABLE AND
  motor ABSENT AND posture `lying` (`Audio_Thread.angle2_due`; both flows). Before: every casualty that did not answer
  NORMAL and name an injury. `--trauma` still gives every casualty a 2nd angle. The DGX judges every casualty's frames
  (posture, obeyed, main feed) whatever the rule; the verbal's "Trauma: needed" line now says "the DGX judges the
  frames"; `Assessed in N s · next: angle 2 (verbal ..., motor ..., posture lying)`. Backup:
  `~/teleops_backup_20261031e_angle2_rule.tgz`.
- **LFM2.5-350M triage v3 -> v5** (10-31, the user; from the DGX's `~/w/crazy_test/text_part/lfm2.5-350m-triage`,
  trained 10-25, md5 `1fdc3635...`): `triage/verbal_nulling/pretrained_models/lfm2.5-350m-triage` (+ a hardlinked copy in
  verbal_gated). v5 was trained with 2 more injury rules, so `SYS_INJURY` in all 3 `lfm_infer.py` has them too ("Each
  region is listed once ..."; "An arm or leg named without a side is the right one; plural or both means right and
  left") - checked identical to its training prompt. On the NX: verbal 250/250, injuries 109 of the 110 labelled (the
  same as its DGX eval; `lfm_infer.py --eval` counts the 98 unlabelled NORMAL examples as misses: "109/208").
  Test set: `data/verbal_nulling_checks/lfm_v5_test.json`. v3 + the old prompts: `~/teleops_backup_20261031f_lfm_v3/`.
- **LFM2.5-350M triage v5 -> v13** (2026-11-05, the user: "put v13 lfm weights on rover1"; DGX
  `~/w/crazy_test/text_part/lfm2.5-350m-triage-v13-step4250`, trained 11-05): only `model.safetensors` changed in
  `weights/audio/lfm2.5-350m-triage/` (tokenizer / template / config identical to v5); the training prompts
  (common.py, unchanged since 10-25) = all 3 `lfm_infer.py`, so no code change. DGX test suite: v13 2542/2607 (97.5%),
  v12 2548, v5 2459 (93.3%). v5 = the bundle's orig/ (DGX `nx_pending_20261105_lfm_v13`) and `rovers.sh undo`.
- **No casualty carried into the next run** (2026-11-06, the user: "with --load don't run the pipeline directly, wait
  for the rc flick or keyboard"). Seen 11-06 04:53: H, then Ctrl-C 3 s into casualty 2 of a `--load` run - its flow
  thread went on in the model server (warm.py) and recorded / reported / changed the mode INSIDE the next run, with no
  H or RC. Now: Ctrl-C / Q while a casualty is being assessed (`_busy`) -> `checks.end_warm_after_run` -> warm.py
  ends after the run (= `./rover.sh unload`, every thread with it); console `[warm] Models freed: casualty N was cut
  short ...` and the launcher `Models freed (a casualty was cut short)`. The next run loads the models again and
  waits for HOLD (RC or H). A run stopped between casualties: the models stay, as before.
- **`--fake-gps LAT,LON`** (2026-11-06, the user: "create a fake gps argument to send reports while there is no gps").
  `Audio_Thread._location_now`: no real location (no fix / no heading / no MAVROS or Cube) -> this one, used as the
  casualty's location (NOT moved 2.5 m ahead). A real fix is always used first. Its GCS file says
  `location_source: fake_gps` (the GCS may treat it as a test location); the NX reports and the DGX run record get
  the plain latitude / longitude. Console: `Fake GPS: ...` at the start, `Location: ... FAKE (--fake-gps; <why>)`
  per casualty, `..., FAKE LOCATION` on the GCS line. Passed through rover.sh / Teleops.sh / Audio_Thread.sh as is
  (check_flags knows it from Audio_Thread.py). E.g. `./rover.sh teleops --ip <DGX IP> --fake-gps 28.75,77.117`.
- **The kept verbal take = the best one** (2026-11-05, the user): NORMAL, then ABNORMAL, then ABSENT / NOT TESTABLE;
  a tie keeps the earlier take (`verbal_runner._finish`, `VERBAL_RANK`). Was: the first NORMAL take, else the LAST
  - take 1 ABNORMAL + take 2 ABSENT gave ABSENT; now ABNORMAL (take 1). Take 1 ABSENT + take 2 ABNORMAL = ABNORMAL.
- **The whole run's camera video again** (2026-11-06, the user, after a comp run with only step recordings):
  `checks.RECORD_FEED = True` (was False since 2026-10-21) -> `data/recordings/<run>/NN_camera_feed.mp4`, then
  `NN_camera_feed_partK.mp4` every `FEED_PART_S` = 5 min (a killed run loses at most the open part), MEDIA_FPS 10,
  ~65 MB a minute. Also copied to `data/casualties/<run>/`. No continuous audio (the Pico is the takes').
- **Every casualty in one folder** (2026-11-06, the user: "all the recordings + a copy of the reports in the same
  folder for every casualty, ids in the correct order"). `collect_casualties.py` -> `~/teleops/data/casualties/<run>/`:
  `RUN_SUMMARY.txt`, `console.txt`, `run.json`, `timings.jsonl`, and per casualty `NN_casualty-<id>_g3-<N>_<HH-MM-SS>/`
  (NN = order in the run) with `SUMMARY.txt`, `recordings/` (videos, takes, verbal/, DGX frames), `assessment/` (the
  triage folder), `reports_nx/` (ICD JSONs + images), `reports_gcs/` (g3-N.json + images). COPIES only (hard links
  where possible): nothing moves. Audio_Thread: after each casualty's reports (`_collect`, background) and at the run
  end (`_collect_end`: `Saved: N casualties in ...`). By hand: `python3 collect_casualties.py [<run>]`. The DGX's own
  trauma reports stay on the DGX (~/icd_trauma).
- **The Cube's flag lights follow the casualty** (2026-11-05, the user): LEDF_COLOR (the Cube's flag_lights
  script; 1 and 2 swapped 2026-11-06, the user) = **2** moving, **1** from the casualty's HOLD (`_assess` / an angle's `_next_angle`) to its last recording
  (`flow.run()` returns: every take recorded + the motor verdict in; the old order: after the motor task), **3** until
  the report is written (`_report`), then **2** (also after a failure / Q, at every run's start and before the Cube's
  reader stops). `location.lights(n)` -> a `{"led": n}` line on `mavlink_pose.py`'s stdin: the only write to the Cube -
  the value is read first, written only when it differs, confirmed by its PARAM_VALUE echo, 3 tries (`[lights] !!`
  line if the Cube never answers); never waits, never stops the pose / the HOLD. Only while the pipeline reads the
  Cube itself (no MAVROS); MAVROS up = the lights stay as they are. MAVProxy / Gate 2 on the Cube's port at the same
  time = the same clash as for the location.
- **Motor speed-ups branch (`motor-speedups`, PR #1) reviewed** (10-31, the user): its parallel motion check is
  ALREADY here (our own `ParallelSlightMotionDetector`, 10-21, `motion.parallel: true`) - nothing to merge; its
  TensorRT pose engine needs an image rebuild (TensorRT in the image) and speeds only the pose net, which keeps up
  (49-63 ms/frame at 15 fps) - not merged. Measured instead (08:37 run): the casualty's 80 s ends with 27 s waiting
  for the last take's processing; there, Whisper took 12.3 s on a LOOPING decode ("the back of the back of ...": each
  of its up to 3 passes ran to Whisper's 224-token limit).
- **Whisper: each decode pass capped at 96 tokens** (`transcribe.MAX_TOKENS`, `sample_len`; verbal_nulling): on all 20
  saved Whisper inputs since 10-24 the SAME text (the longest real one: 24 tokens), 76 -> 62 s in all; a looping take
  12.8 -> 6.0 s. Backup `~/teleops_backup_20261031h_whisper_cap.tgz`. Still open: the motion check is ~4x slower than
  real time at 15 fps (264-312 ms/frame) and drops frames ("113 not checked in time") - verdict-safe, but fewer frames.
- **Audio front-end profiled** (10-31, 20 saved takes, NX alone): enhance() ~10.7 s per 8 s take = SepFormer 3.6 s,
  WPE 3.4 s, DOA tracking 3.0 s, everything else < 0.8 s. **DOA tracking fixed**: `doa_tracks.block_peaks` scanned
  every grid cell in Python; now one numpy pass - 1000/1000 maps and 20/20 takes' tracks IDENTICAL, 2.71 s -> 0.02 s
  per take. Backup `~/teleops_backup_20261031i_doa_peaks.tgz`. Open: SepFormer (fp16?) and WPE (complex128 ->
  complex64?) change the numbers - only after a check on the saved takes.
- **SepFormer in fp16** (10-31, `sepformer.HALF`, CUDA autocast): full verbal chain on all 20 saved takes - the SAME
  transcript, gate verdict and LFM result 20/20; cleanup 8.1 -> 6.6 s per take. Backup
  `~/teleops_backup_20261031j_sepformer_fp16.tgz`. **WPE in complex64 REJECTED**: 5.6 s, but 3/20 takes changed
  (2 of them the gate verdict and the LFM result) - not deployed. Rule (the user): a speed-up that changes a result is
  reverted. Verbal cleanup today: 10.7 -> 6.6 s per take (+ Whisper's loop cap).
- **SepFormer in TensorRT REJECTED** (10-31, the user asked): TensorRT 10.16.1.11 runs in the container without an
  image rebuild (NVIDIA's cp310 aarch64 wheels, kept in `~/teleops/wheels/`). On all 20 saved takes vs the current
  fp16 PyTorch: fp16 engine 2.04 -> 0.43 s per take, fp32 engine -> 1.14 s, but BOTH changed the same 2 takes'
  transcript and LFM result (casualty_030700 take 2, casualty_060622 take 1, both gate "uncertain") - TensorRT's own
  kernels, not only fp16. Nothing deployed; engines, ONNX and the unpacked libraries removed.
- **Reports split NX / DGX + the casualty's location** (2026-11-01, the user). Backup
  `~/teleops_backup_20261101a_reports_split_location.tgz`; DGX `~/receive/dgx_trauma_live.py.before_reports_20261101`.
  - The NX's reports (motor, ocular, verbal, the injuries the casualty named, the priority) are written ON THE NX,
    IRIS's layout: `~/teleops/data/icd/reports/<folder>/<order>_<type>.json`, `images/<folder>/<same>.jpg` (the proof
    frame; none: `no_camera_frame.jpg`), `index.json`. `<folder>` = 1 + the highest there, given at the casualty's
    Stand-By, going on across runs. Nothing is served (no port 9865; `--server-port` unused), no 20 s exit wait.
  - The DGX's trauma reports (from the frames) are written ON THE DGX only: `~/icd_trauma/` in the same layout, the
    SAME folder number, casualty_id, team, system and location (they come with the frames: the run record gets
    `folder, team, system, latitude, longitude, level`). Image: the received trauma frame that shows that region's
    injury best. Both sides report every region they find; the user merges them at submission.
  - Nothing comes back from the DGX: port 9821 is not opened, no verdict listeners, the NX's own results are not put
    into the run record. The Lazy Assessment decides at once on the rover's own detections (person seen -> ABSENT,
    nobody -> NOT TESTABLE; the DGX head-injury rule no longer applies).
  - Location (`location.py`): `/mavros/global_position/global` (NavSatFix) + `/mavros/global_position/compass_hdg`
    (Float64), read at the trigger (the HOLD that starts the casualty; angle 2 keeps it): the point 2 m ahead along
    the heading -> every report gets `latitude`, `longitude` (7 decimals) and `level` 1 next to `casualty_id`
    (DTC 9.8.2.3: Gate 3 needs "casualty ID, and location"). No fix / no heading / older than 5 s: the keys are left
    out and the console says why. `mavros_bridge.py` forwards both on demand, at most 5 Hz.
  - Tests: location maths (2 m N / E exact), validity (no fix, stale, no heading), the report writer (folders, one
    per field, index, images, placeholder), the DGX writer on real pulled frames (same key order and values as the
    NX), container imports, both topics over ROS (best-effort and reliable publishers). Old `~/icd` on NX and DGX
    (IRIS's copies) left untouched.
- **Reports for the GCS GUI** (2026-11-02, the user: "we have to work with that only" = the other
  team's GCS; its code is never changed by us). Backup `~/teleops_backup_20261102a_gcs_reports.tgz`.
  - Their transmitter on this rover (`uxv-transmit`, `~/uxv`, sends as `mark_1`) ships `~/reports/*.json` and
    `~/images/<id>/*` to the GCS; the GCS finds the challenge casualty ID from the LOCATION (course point within 2 m) and
    POSTs `/api/assessment` itself (trauma_head, alertness_*, the evacuation field from `category`).
  - `icd.write_gcs`: ONE `~/reports/g3-<folder>.json` per casualty - `casualty_id` "g3-<folder>" (our label, no
    "_"), `location {latitude, longitude}`, `location_source`, `time_of_report`, `category` (from our priority:
    1/2 -> 0 urgent, 3 -> 3 priority, 4 -> 2 routine), `evacuation_priority`, `alertness_motor/verbal/ocular`,
    `trauma_*`. Written first once the priority is known, then only with MORE fields (a field never changes). No
    location: not written (console says so; 2026-11-06: no report without one - `--fake-gps` gives one). No system / team / gate (the transmitter / GCS add them).
  - Images: `~/images/g3-<folder>/g3-<folder>.jpg` = the casualty at the start (sorts first: the one the GCS sends
    to the challenge server), then the trauma frames (the person crops the DGX gets) `t<k>_<posture|obeyed|angle_k>_<frame>.jpg`
    for the vision trauma ON THE GCS (Audio_Thread `_gcs_sweep`, every 2 s until 180 s after the casualty; at exit).
    The GCS combines our report with the trauma later (its side).
  - Location now 2.5 m ahead (the GUI side asked). Our own labels: system `mark_1`, team `CordieCue`.
  - `humble.sh`: `~/reports` -> `/gcs/reports`, `~/images` -> `/gcs/images`, `TELEOPS_GCS_DIR=/gcs` (the real
    container only, not `test`). A STOPPED container is recreated by the next start, so the mounts come by themselves.
  - Tests: dry-runs (`rover.sh teleops` / `--trauma-bypass`, EXIT 0), the mounts (root writes, host sees),
    30 own checks in the container (report, frames, order, names, priority map), imports, location over ROS
    (2.505 m). Nothing of the GCS GUI was changed or run.
- **Speaker chosen at every prompt** (2026-11-03). Backup `~/teleops_backup_20261103a_speaker.tgz`. A container
  created BEFORE the USB speaker was plugged in had no ALSA_CARD -> every prompt went to card 0 (HDMI) ->
  `aplay: audio open error` (verbal NOT TESTABLE, motor judged with nobody hearing the prompt) for the container's
  whole life. New `speaker.py`: the USB playback card (never the RODE) is found again before each prompt and set as
  ALSA_CARD (the verbal player and the motor player call it). The motor prompt failing is now said
  (`!! Prompt 1 NOT played (the speaker)`), it was silent. The launch check counts only a USB speaker (HDMI can
  'play' too, so it never warned). humble.sh's message updated. Tests: 8 rule checks, imports in the container,
  dry-runs EXIT 0.
- **'Recording completed.' plays while the report is written** (2026-11-05, the user: the report ~1.9 s sooner):
  `announce_done()` starts it and goes on (`speaker.playing`); the next sound (`speaker.refresh` / `wait_quiet`) and the
  program's exit wait for it, so it is never cut and never overlaps a prompt. Results unchanged.
- **A failed Pico take is recorded again with the RØDE** (2026-11-05, the user) when a RØDE is plugged in: one
  `[verbal] !! the Pico take failed (...) - attempt N again with the RØDE ...` line, the error in `pico_failed_N.txt`, the
  prompt once more when the failure came > 1 s after it ended (`RODE_RESPEAK_S`), then the RØDE take (its chain). No RØDE /
  the RØDE fails too / Ctrl-C / a take stopped on purpose / `--verbal-wav`: as before. `verbal_runner._rode_retry`.
- **The Pico starts 0.8 s before the verbal prompt ends** (2026-11-04, the user): its start-up (~0.8-1.1 s, the 0.5 s
  burst dropped) overlaps the prompt's end, so the take's 10 s begin about as the prompt ends (before: ~1 s after it).
  `record_start` / "Listening" come from the driver (`pico_driver.ON_STREAM`), never before the prompt's end.
  `verbal_runner._Early`, `PICO_LEAD_S`; PICO_CHANGES.md change 13. The verbal prompt also calls `speaker.refresh()`.
- **The GCS outbox (~/reports, ~/images) is EMPTIED COMPLETELY at every start** (2026-11-04: our g3-* files only;
  2026-11-07, the user: "nothing should be in there"): `icd.clean_gcs()` at the start of each run (`AudioController`,
  also with --rc) removes EVERYTHING inside both folders - any team's files (e.g. Gate 2's), hidden files, folders;
  the folders themselves stay. Ours stay in `~/teleops/data/icd` and `data/casualties/<run>/`. Not at the run's end
  (the transmitter may not have sent them). A report NOT sent yet (no network) is cleared too - send it before
  restarting. Console: `Reports and images folders emptied: N report file(s), M image item(s) removed ...` or
  `Reports and images folders: empty`.
- **Speaker volume 100% on every run** (2026-11-04, the user: "make it always 100 when the pipeline is run"):
  `speaker.refresh()` also sets the chosen card's PCM to 100% (0 dB), unmuted (`amixer -c <card> sset PCM 100%`) - at
  the start (`checks.check_audio`) and before every prompt, so a re-plugged speaker (back at 61% on 11-03 / 11-04)
  is loud again. The card's mixer only, never the WAVs. A card it cannot set: one `!! speaker volume` line.
- **Location without MAVROS, from the Cube like Gate 2** (2026-11-03, the user: "dont start the autonomy stack, take
  the location just like gate 2 is doing"). Backup `~/teleops_backup_20261103b_cube_location.tgz`.
  - New `mavlink_pose.py` = a copy of Gate 2's reader (`~/gate_2_rd_final/pipeline/gcs.py` `_serve`): a child process
    reads the Cube's USB port (`/dev/serial/by-id/*CubePilot*-if00`, 115200, pymavlink; READ ONLY, nothing sent)
    and prints the latest GLOBAL_POSITION_INT / ATTITUDE yaw / GPS_RAW_INT 10 times a second.
  - `location.py`: MAVROS as before when it runs. No `/mavros/state` for 6 s (checks.mavros_up, the DUMMY test) ->
    the Cube reader starts, Gate 2's rule: 3D fix, position / heading / GPS status each <= 1.5 s old, 2.5 m ahead.
    MAVROS comes up -> the reader stops at once (two readers garble one serial port). It stops with the run
    (Audio_Thread calls location.detach(); the run's ROS context going down stops it too) - never held while idle.
  - Console: `Location: no MAVROS - from the Cube directly (MAVLink, as Gate 2)` (once).
  - Cost: the reader ~73 % of one core while a run is up (Gate 2's too; MAVROS was 86-110 %).
  - Tests: 12 logic checks (fake reader), the real Cube in the container: fix 4, 31 satellites, heading 266 deg ->
    the casualty 2.50 m ahead; the port free after the run. The mode (HOLD) still needs MAVROS or the H key.
  - 2026-11-03 05:33 fix (backup `~/teleops_backup_20261103c_late_location.tgz`): the run at 05:26 pressed H 3 s
    after the start, BEFORE the 6 s "no MAVROS" decision -> the casualty kept "no location" (taken once, at the HOLD).
    Now: no location at the HOLD -> tried again every 0.5 s while still at that HOLD (Stand-By, <= 120 s;
    Audio_Thread `_late_location`, `icd.set_location`: set once, never changed). Console: `!! No location yet: ...
    trying again while at HOLD`, then `Location: <lat>, <lon> · 2.5 m ahead of the rover (7 s after the HOLD)`.
    Test on the real Cube: HOLD at second 0 -> the location 6.6 s later, 2.50 m ahead. mavlink_pose.py also takes
    Gate 2's `ours()` filter (only the Cube's own messages: component 1 of the busiest system).
  - **HOLD from the RC's CH8, like Gate 2** (2026-11-03, the user: "copy the hold from ch8 like gate 2"; backup
    `~/teleops_backup_20261103d_ch8_hold.tgz`). Without MAVROS the Cube reader also reads RC_CHANNELS: Gate 2's
    rc_arrive.py `position()` / `step()` copied - CH8 (6-position switch) into position 3 or 5 for 0.5 s fires, out
    of HOLD 0.5 s re-arms; once per flick, a switch already at HOLD at the start never fires, no signal = nothing.
    Fired -> `[rc] CH8 -> HOLD (position 3)` and exactly the H key (bus.request). With MAVROS: off (the mode is
    MAVROS's). Tests: 13 rule checks, live: CH8 = 1425 = position 3 read from the Cube, location fix 4 / 32 sats.
- **Evacuation priority from the motor alone** (2026-11-03, the user: "evacuation priority will be decided by motor
  alertness alone ... absent 1, abnormal 2, normal: following the prompt and no injury on legs 4 (standing
  included), injury on legs 3"; the legs: "if verbal trauma works then its good otherwise it will be decided after
  the vision trauma on dgx" → port 9821 re-opened). Backup `~/teleops_backup_20261103e_priority_motor.tgz`.
  `priority.py` (new rule; the old one kept as `_table_9b` for motor NOT TESTABLE / not run), `Audio_Thread.py`
  (`legs_named`, `priority_of` at the 5 places the priority was made; `_legs_due` / `_prio_hold` / `on_dgx_legs` /
  `_prio_decide` / `_prio_save`; `PRIO_WAIT_S` in `_lazy_watch`; `lazy_flush`), `Trauma_Thread.py` (`_vlm_listen`
  in `start()` with `--ip`), `report.py` (`legs: …` on the Priority line), `gate3_submission.STATE`. DGX:
  `~/receive/dgx_trauma_live.py` posts its verdict to 9821 again (background thread; backup
  `dgx_trauma_live.py.before_priority_20261103`). Fallback (the user: "do anything"): legs not known → standing 4,
  else 3. Nothing else changed: the Lazy Assessment, the angle-2 rule, the reports (the DGX's stay on the DGX).

---

## 21. Where to change what (a map for the next edit)

| You want to change … | Edit | Watch out for |
|---|---|---|
| The order/timing of a casualty (gaps, which test first, repeats) | `casualty_flow.py` (`CasualtyFlow`, `GAP_S`, `OCULAR_MIN_S`) | Not reloaded by the warm process → `./rover.sh unload`. Keep "one sound at a time". |
| What happens after the verdict (trauma needed rule, Change, angle 2, closing the run, ocular timing) | `Audio_Thread.py` `_assess_flow`, `trauma_done`, `_after_angle`, `_next_angle_flow`, `ocular_cut_short` | `more` decides the 2nd angle; ocular is voted once (`final=True`) only when no more frames come. |
| Motor thresholds / prompt test / support method | `triage/config.yaml` `motor:` (+ `triage/motor/ma/*`) | `utils-audio_thread.py` constants override some config values (`MOTOR_RESPONSE_S`). |
| Verbal chain (old vs new), record length, takes | `triage/config.yaml verbal.dir`; `utils-audio_thread.VERBAL_RECORD_S/VERBAL_ATTEMPTS`; `triage/verbal_runner.py` | Keep the 3 `pico_driver.py` copies identical; log Pico changes in `PICO_CHANGES.md`; the Loader follows `verbal.dir`. |
| Eye classification / windows / vote | `ocular/eyes.py`, `ocular/watch.py`, `ocular/config.yaml`; windows opened in `casualty_flow.py` / `Audio_Thread._next_angle_flow`; vote in `Trauma_Thread.ocular_result` | The worker is its own process; `onnxruntime`/`timm` come from `ocular/pylibs`. |
| Trauma frames (how many, which, crops) | `utils-audio_thread.py` (`TRAUMA_*`, `angle_frames`), `Trauma_Thread.add_frames` | Each segment is published at once; the DGX pulls on 9843. |
| ICD bodies, value tables, names, IRIS | `icd.py`, `gate3_submission.ORDER` | Exactly 6 keys; one report per field per casualty; no JSON on the console. |
| The REPORT / priority lines | `report.py` (`casualty_report`, `priority_lines`), `priority.py` | Show only what is NEW at the verdict (the once rule). `report` is reloaded per warm run. |
| Lazy Assessment (verbal ABSENT / NOT TESTABLE) | `Audio_Thread.py` (`lazy_verdict`, `seen_on_rover`, `LAZY_WAIT_S`, `_lazy_decide`) | Head injury → NOT TESTABLE; else detected → ABSENT; nobody → NOT TESTABLE (section 8.6). |
| A console line's wording / visibility | `colorize.py` `REWRITE`, `DETAIL`, `_verbal`, `_motor`, `rewrite()` | Hidden ≠ absent: the debug log gets every raw line. Keep units. Test by piping sample lines through `colorize.py`. |
| The status box | `colorize.py` (`BOX_*`, `_sample`, `box_draw`), `checks.CameraWatchdog.send_stat` | Box drawn only by the colorize process that reads the program; `TELEOPS_COLORIZE=1` must reach the program (humble.sh / warm_client.py). |
| A new flag | `Audio_Thread.py` / `Trauma_Thread.py` argparse; the `.sh` launchers' parse loops (`Audio_Thread.sh`, `Trauma_Thread.sh`, `Teleops.sh` `--smoke_ros` TARGS, `rover.sh teleops)`); help headers; `FLAGS.md` (both copies) | `check_flags` learns flags from the program's argparse + the launchers' text; dry-run with and without it. |
| Who needs `--ip` / the IP checks | `ip_rule.sh` (`teleops_needs_ip`, `require_ip`), `checks.check_ip`, the `Audio_Thread.py`/`Trauma_Thread.py` early checks | Keep the bash rule and the Python rule in agreement; each side names the other. |
| Ports | `Trauma_Thread.PORT/VLM_PORT`, `icd.REPORTS_PORT`; DGX `OBC_PORT/VLM_PORT` | The user: ports never change, one job each. |
| The DGX's inference / what it shows / what it sends | `~/receive/dgx_trauma_live.py` (`main` loop `final()`, `report()`, `dgx_payload()`, `post_verdict()`); the model code in `~/big_vlm/finalised_pipeline` (not ours to change without asking) | Inference only; JSON to 9821 only; back up `~/receive/dgx_trauma_live.py` before editing; it re-execs under `ai_env`. |
| Container / mounts / env into the container | `humble.sh` (`start()`, `in_humble` env list) | A new mount needs the container recreated (`./humble.sh off` while nothing runs). |

