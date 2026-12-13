# Environment

Everything around the code in this repo: the machine, the container it runs in, the launchers, the model
weights, the hardware, the networks, and the code that lives elsewhere. None of it is in this repo; this file
says what it is and where it lives on the rover (`rover1@192.168.1.133`, user `rover1`).

---

## 1. The machine

| | |
|---|---|
| Board | NVIDIA Jetson Orin NX, 16 GB (shared by CPU and GPU), **no swap** |
| Software | JetPack 7 (L4T R39.2.1), driver 595.78, host CUDA 13.2. JetPack 7 uses SBSA CUDA (the same as servers) |
| GPU | Orin, compute capability 8.7 |
| Network | rover Wi-Fi, NX at `192.168.1.133`. **No internet by default**: the Wi-Fi interface has no default route. Temporary fix (sudo): `sudo ip route add default via 192.168.1.1 dev <wifi-if>`; or build on the DGX |
| Code | `~/teleops` (this repo's files), launchers in `~/podman_rover` |
| Data | `~/teleops/data` (recordings, casualty folders, trauma runs, the model server's state) |
| Logs | `~/teleops/stdout/debug_<stamp>.txt` |
| Reports | `~/teleops/reports/casualty_NN/*.json` (the ICD reports; empty it before a real run) |
| Ports | **9843** the trauma server (the DGX pulls the pictures, posts `/verdict`) · **9865** the ICD reports (read-only, `server.py`) · 8099 `lidar_xyz` · 22 ssh |

**GPU missing after some boots.** The kernel's `firmware_class.path=/etc/firmware` points at a folder that does
not exist, so nvgpu cannot load its firmware ("ACR bootstrap failed", no `/dev/nvgpu/igpu0/ctrl`, CUDA silently on
the CPU). Fix once: `sudo mkdir -p /etc/firmware && sudo cp -r /usr/lib/firmware/nvidia /etc/firmware/`, then
reboot. Check: `journalctl -k -b | grep -c "ACR bootstrap failed"` = 0. The launchers treat the GPU as up only
when `/dev/nvgpu/igpu0/ctrl` exists (`/dev/nvidia0` exists on JetPack 7 even when the GPU is down).

**Memory.** All the models need ~8–10 GB. Another program on the NX (e.g. another team's 5 GB `llama-server`)
can push it out of memory; with no swap the kernel then kills the run (`Killed`, exit 137). Check `free -m`
before a run; the launcher warns below 8 GB free.

---

## 2. The container

The code runs in **`teleops_humble`**, a container from the image **`teleops:humble`**, on **rootful podman**
(`sudo -n podman`). The code is not baked into the image: `~/teleops` is mounted over the image's copy, so an
edit is picked up on the next run.

### 2.1 The image

`teleops:humble` is built **on top of the rover's own image `uas_rover:latest`** (which is not changed):

| Layer | Contents |
|---|---|
| `uas_rover:latest` | `nvidia/cuda:12.6.3-cudnn` (SBSA), Ubuntu 22.04, ROS 2 Humble, Cyclone DDS, `mavros_msgs`, Python 3.10.12, pip 22.0.2 |
| apt | `python3-pip python3-dev gcc libc6-dev ros-humble-mavros-msgs ros-humble-rmw-cyclonedds-cpp v4l-utils alsa-utils ffmpeg psmisc iproute2 git curl ca-certificates libgl1 libglib2.0-0 libopenblas0 libgomp1` |
| torch | `torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 torchcodec==0.17.0` from `https://download.pytorch.org/whl/cu130` |
| pip | `requirements.txt` in this repo |
| openai-whisper | `20250625`, installed with a temporary newer pip (Ubuntu 22.04's pip 22.0 can't install that release) |
| image env | `PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1 TELEOPS_HOME=/data TRITON_CACHE_DIR=/data/.triton`, workdir `/opt/teleops` |

Why these choices:
- **torch 2.14.1+cu130, not the Jetson wheels.** JetPack 7 is SBSA CUDA, so the server aarch64 wheels run on it.
  They bring their own CUDA 13 libraries (`nvidia-*` pip packages); only the driver comes from the host. The
  wheel has `sm_80` kernels, which run on the Orin's 8.7 (a cubin for 8.x runs on any 8.y, y ≥ x).
- **torchaudio 2.11** is the last torchaudio release; its `load` / `save` go through torchcodec + FFmpeg 4.
- **numpy < 2**: ROS Humble and speechbrain are built against numpy 1.x; hence OpenCV 4.11.0.86.
- **gcc** in the image: Triton compiles a GPU launcher with it the first time a model with linear attention
  runs on CUDA.
- **Offline:** nothing downloads at run time. Verified by full runs in a container with `--network none`.
  Exceptions that would go online: editing the verbal prompt text (gTTS), the cross-arms prompt (RTMW download),
  a YOLOE without its baked "person" class (MobileCLIP).
- **`ocular/` libraries:** `onnxruntime` 1.23.2 (CPU) and `timm` 1.0.30 are not in the image. On the rover they
  are unpacked in `~/teleops/ocular/pylibs/` (from `ocular/wheels/`); only the ocular worker loads that folder, and
  last, so it never shadows the image's libraries. In a fresh environment, `pip install` them instead
  (`requirements.txt`).

Building it (on the NX, from `~/teleops`, needs internet or a proxy):
```bash
./humble.sh build                                   # teleops:humble FROM uas_rover:latest
TELEOPS_BUILD_PROXY=http://<DGX-IP>:3128 ./humble.sh build   # NX without internet
```

### 2.2 How the container is started (`humble.sh on`)

```bash
sudo podman run -d --name teleops_humble \
  --net host --ipc host --privileged -v /dev:/dev \
  -v ~/teleops:/opt/teleops -v ~/teleops/data:/data \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  --device nvidia.com/gpu=all                       # GPU through CDI (only when /dev/nvgpu/igpu0/ctrl exists)
  -e ALSA_CARD=<first USB card that can play>       # the speaker (container has ALSA only, no PipeWire)
  -v ~/podman_rover/cyclonedds_local.xml:/etc/cyclonedds_local.xml:ro \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds_local.xml   # the podman stack's DDS profile (loopback)
  -v ~/fcbbbb:/opt/fcbbbb:ro -e FCBBBB_DIR=/opt/fcbbbb  # the default FCB camera driver
  --entrypoint sleep teleops:humble infinity
```

Every program then runs with `sudo podman exec -w /opt/teleops teleops_humble bash -c 'source
/opt/ros/humble/setup.bash; python3 <program> ...'`.

Notes:
- **GPU / CDI:** podman 4.9 cannot parse the NVIDIA toolkit's own CDI spec (`/var/run/cdi/nvidia.yaml`, regenerated
  at boot); `rover.sh` writes a compatible copy to `/etc/cdi/nvidia-podman.yaml` whenever the NVIDIA one changes.
- **The data folder is mounted twice** (`/opt/teleops/data` and `/data`): a hard link from one mount to the other
  fails (EXDEV); `casualty_folder.py` links through the other path.
- **Speaker:** `aplay` plays on ALSA's card 0 (HDMI on the NX, silent) unless `ALSA_CARD` names a card; the
  launcher picks the first USB card with a playback device. Check the `speaker = ...` line at start.

### 2.3 The other containers on the NX

| Container | Image | What it does | Note |
|---|---|---|---|
| `rover_humble` | `uas_rover:latest` | MAVROS, Blickfeld LiDAR, SF45/B, Nav2, lirovo (the autonomy), rosbag recording (`./rover.sh rec`) | Never stopped by the pipeline |
| `fcb_jazzy` | `fcb_jazzy` (ROS 2 Jazzy) | The ROS FCB camera driver (`~/fcb_orin_ros`), its AVI recorder, RC zoom; publishes `/fcb_driver/image_raw/compressed` (1920 px, 15 Hz) | **Holds the camera while it runs.** Needed for `--fcbros`; must be stopped for the direct camera |
| `teleops_lidar_xyz` | `teleops:humble` | `lidar_xyz/box_xyz.py`, the `--steer` service (`lidar_xyz/box_xyz.sh start`) | Optional; needs the LiDAR streaming |
| `gate1_geo` | (another team's) | Not part of this pipeline | Don't touch |

---

## 3. Two DDS networks and the MAVROS bridge

- The navigation stack starts MAVROS in `rover_humble` with its own Cyclone profile on the Wi-Fi + LiDAR
  Ethernet. The podman stack (`fcb_jazzy`, `teleops_humble`) uses `~/podman_rover/cyclonedds_local.xml`
  (loopback only).
- One profile cannot join both (with `lo` in the interface list Cyclone 0.10.5 drops multicast and never finds
  MAVROS).
- `~/podman_rover/cyclonedds_local.xml`, the loopback profile `fcb_jazzy`, `teleops_humble` and
  `teleops_lidar_xyz` mount at `/etc/cyclonedds_local.xml` (`lidar_xyz/` keeps an identical copy for its launcher):
  ```xml
  <CycloneDDS xmlns="https://cdds.io/config">
    <Domain id="any">
      <General>
        <Interfaces>
          <NetworkInterface name="lo" multicast="false"/>
        </Interfaces>
        <AllowMulticast>false</AllowMulticast>
      </General>
      <Discovery>
        <ParticipantIndex>auto</ParticipantIndex>
        <MaxAutoParticipantIndex>120</MaxAutoParticipantIndex>
        <Peers>
          <Peer address="localhost"/>
        </Peers>
      </Discovery>
    </Domain>
  </CycloneDDS>
  ```
- **`mavros_bridge.py`** (in this repo) bridges them: its local side uses the container's loopback profile, its net
  side `docker/cyclonedds_net.xml` (in this repo, read at that path). It carries `/mavros/state`, `/mavros/rc/in`,
  `/frame_extraction/trigger` into the pipeline and `/mavros/statustext/send`, `/teleops/operator`,
  `/mavros/set_mode` back. The launchers start it when a mode needs MAVROS (log:
  `~/teleops/data/mavros_bridge.log`).
- Alternative: run the podman stack on the network too (`ROS_NET=net`, restart `fcb_jazzy` and `teleops_humble`;
  the camera board then needs its 12 V cycle).
- ROS: `ROS_DOMAIN_ID=0`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. Humble reading a Jazzy topic prints harmless
  `rcutils ... serdata ... invalid data size` lines.

---

## 4. Launchers (not in this repo)

The programs are started through shell launchers that check everything first, run the program in the container
and clean up after. They are podman-specific, so they stay on the rover.

### 4.1 `~/podman_rover/rover.sh`

| Command | What it does |
|---|---|
| `./rover.sh up [rover\|fcb]` / `down [rover\|fcb\|teleops]` | Start / stop the containers (asks before stopping the camera driver) |
| `./rover.sh shell [rover\|fcb]`, `logs [...]`, `status`, `doctor` | A shell, the logs, the status, a Humble ↔ Jazzy DDS check |
| `./rover.sh rec [args]` | Sensors + one rosbag in `rover_humble` |
| `./rover.sh keys` | Camera keys: zoom, RGB / IR, record |
| `./rover.sh teleops [flags]` (or just `./rover.sh [flags]`) | **The pipeline**: through `~/teleops/Teleops.sh` |
| `./rover.sh server [IP] [--new]` | The ICD reports, live, exactly as stored (`~/teleops/server.py`, in another terminal; IP = a pipeline on another machine) |
| `./rover.sh load [flags]` / `loaded` / `unload` | Load the models into the model server (`warm.py`) and keep them / what is loaded / free them |
| `./rover.sh autostart on\|off\|status`, `boot` | Start `rover_humble` + `fcb_jazzy` at boot (waits for the GPU) |

Pipeline flags (README Part 2 §4–5 and `FLAGS.md` on the rover): one mode (`--audio-bypass`, `--audio-smoke`,
`--trauma-*`, `--manual`, ...) plus any switches. Launcher-only flags: `--camera direct|ros` (= default /
`--fcbros`), `--driver fcbbbb|manipulator`, `--file <clip>` (a video inside `~/teleops`), `--dry-run` (checks and
the command only), `--load`, `--force` (stop the program holding the camera / port / Pico), `--only` (also stop
unrelated programs; never the rover containers), `--program Trauma_Thread.py`, `--debug`.

Environment knobs: `ROS_NET=net`, `ROS_DOMAIN_ID`, `FCB_ARGS`, `FCB_START_ZOOM`, `FCB_JPEG_WIDTH` (0 = full 1920),
`FCB_JPEG_HZ` (15; the motor task needs ≥ 10).

### 4.2 `~/teleops` launchers

| File | Role |
|---|---|
| `Teleops.sh` | The front door `rover.sh` calls: reads the mode and switches, picks `Audio_Thread.sh` or `Trauma_Thread.sh` |
| `Audio_Thread.sh`, `Trauma_Thread.sh` | Checks first: camera free / driver up, Pico, port, GPU, locks, the MAVROS bridge; then the program |
| `run_lib.sh` | Shared by them: the checks, the run folder (`run_store.py`), the debug log, the timing report, the model server (`warm_client.py`), clean-up after Ctrl-C |
| `humble.sh` | The container: `on`, `shell`, `run <file.py> ...`, `status`, `off`, `build`, `build-test`, `test` |
| `ui.sh` | The console look of the launchers (badges, colours) |
| `smoke_audio_thread.sh` | A smoke test of `Audio_Thread.py` in the container, no models |
| `Dockerfile`, `docker/install_deps.sh`, `docker/entrypoint.sh`, `docker/Dockerfile.test`, `docker-compose.yml` | The image recipes (`teleops:test` = the same Python stack without ROS, for bench tests) |

Exit code 2 from a launcher or program = a setup problem, with an `ERROR: ... / fix: ...` block.

### 4.3 `~/teleops/lidar_xyz/box_xyz.sh` (the `--steer` service)

Runs `box_xyz.py` in a container `teleops_lidar_xyz` from `teleops:humble`: `--network host --ipc host`, the GPU,
`~/teleops` read-only, the pose weights at `/opt/pose_weights`, the loopback DDS profile, as your user.

| Command | What it does |
|---|---|
| `./box_xyz.sh start` | Pixel / box → x y z: HTTP on 8099 and the `--steer` topics. Needs only the LiDAR on loopback |
| `./box_xyz.sh detect` | The same, plus its own YOLO11m-pose on `/fcb_driver/image_raw/compressed` (needs `fcb_jazzy`); live view on `http://<rover>:8099/` |
| `./box_xyz.sh bag BAG` / `replay BAG` | Offline check of a recorded bag (`check/`) / the live service fed by a looping bag on DDS domain 77, port 8098 |
| `./box_xyz.sh selftest`, `status`, `target`, `log`, `stop` | Geometry self-test, health, the current target, the log, stop |

### 4.4 Other scripts in `~/podman_rover`

`start_autonomy.sh`, `start_autonomy2.sh` (the navigation stack; start `rover_tools/costmap_view.py` on port 8095),
`drivers_tmux.sh` (the older driver tmux layout; uses `rover_tools/fcb_zoom.py`), `jazzy_bag.sh`, `host_env.sh`,
`cyclonedds_local.xml`, and the notes `nx.md`, `AUTONOMY_RUN.md`, `pipeline_launch.md`, `FLAGS.md`.

---

## 5. Model weights (not in this repo)

The code expects the weights at these paths, relative to the code folder (`~/teleops` on the rover). They are
excluded from this repo (size); copy them from the rover.

| Model | Task | Path | Size |
|---|---|---|---|
| SepFormer `sepformer-wham16k-enhancement` (hyperparams.yaml, masknet / encoder / decoder .ckpt) | Verbal, chain in use | `folder-audio_thread/pretrained_models/sepformer-wham16k-enhancement/` | 113 MB |
| Whisper base.en LoRA | Verbal, chain in use | `triage/verbal_gated/pretrained_models/whisper/base.en-lora-ft.pt` | 145 MB |
| Whisper base.en LoRA v9ep7 | Verbal, `verbal.dir: verbal_gated` (since 2026-10-22) | `triage/verbal_gated/pretrained_models/whisper/base.en-lora-v9ep7_merged.pt` | – |
| LFM2.5-350M triage (model.safetensors, config, tokenizer, chat template) | Verbal (both chains) | `triage/verbal_gated/pretrained_models/lfm2.5-350m-triage/` | 714 MB |
| SepFormer (the newer chain's copy) | Verbal, `verbal.dir: verbal_gated` | `triage/verbal_gated/pretrained_models/sepformer-wham16k-enhancement/` | 113 MB |
| YOLO11m-pose | Motor, face check, `lidar_xyz` detect | `triage/pose_eval/weights/yolo11m-pose.pt` | 42 MB |
| ResNet-18 + DeiT-Tiny eyes (+ calibration) | Ocular | `ocular/weights/best_resnet.pth`, `best_deit.pth`, `calibration.pth` | 67 MB |
| SCRFD `det_10g` | Ocular (face) | `ocular/insightface/models/buffalo_l/det_10g.onnx` | 17 MB |
| Sapiens2 0.8B FP4 (regions + person finder) | Trauma gallery (old order, trauma-only modes) | `weights/sapiens2_regions_0.8b_fp4/` | 0.5 GB |
| YOLOE-11L-seg "person" | Trauma gallery (`--yoloe`, `--manual`) | `weights/yoloe-11l-seg-person.pt` | 68 MB |
| RTMW (hands) | Cross-arms prompt only | downloaded by rtmlib to `~/.cache/rtmlib` | – |

`utils-audio_thread.check_weights()` lists every missing verbal / pose file and stops (exit 2). The verbal chain's
weights folder follows `triage/config.yaml` `verbal.dir`.

---

## 6. Hardware

| Device | How it is found | Setup |
|---|---|---|
| **FCB camera** on the **Oppila LVDS-USB3** board | USB `04b4:0040` ("FX3 CAMERA"), UYVY 1920×1080 at 60 fps (reports 30; every 4th frame is a repeat, dropped). The Twiga USB3 NeoHD board (`04b4:00f9`) also works | VISCA control on the board's ACM interface 0. **Only one program can hold the camera.** |
| **Pico 8-mic array** | USB VID `2e8a`, CDC serial | `mic8.py` (in `triage/verbal/`) must be on the board; nothing else may use its serial port. Mic 7 (index 6) is not fitted on purpose (`verbal.ignore: [6]`). A hung Pico needs unplug + replug |
| **Speaker** | The first USB sound card that can play | Or set `ALSA_CARD=<card id>` |
| **Flight controller** | CubeOrange+ (USB `2dae`) on `ttyACM*`, through MAVROS in `rover_humble` | The camera code never touches its ports |
| **LiDAR** (optional) | Blickfeld, `/bf_lidar/*` from `rover_humble` | Only with `--lidar` |

### The camera: power and who holds it

- **The Oppila board stops sending video when its stream is closed.** Opening it again gives 0 fps until its
  **12 V supply is switched off and on**. Restarting software, replugging USB or rebooting the NX does not help.
- **Two ways to run:**
  - **Through `fcb_jazzy`** (`--fcbros`): power-cycle once, start `fcb_jazzy` and leave it running; the pipeline
    reads its JPEG stream (15 fps) and can start and stop as often as needed.
  - **Direct** (the default): `./rover.sh down fcb`, power-cycle the camera, then start the pipeline. The pipeline
    holds the camera (raw frames, up to 60 fps). Every quit closes the stream, so **every new start needs another
    power cycle**.
- Check the camera: `lsusb | grep FX3`; `sudo podman logs --tail 2 fcb_jazzy` shows ~60 fps when `fcb_jazzy` has it.
- Power the board after the NX has booted (it does not survive the NX booting while powered).

---

## 7. Code that lives elsewhere

| What | Where | Role |
|---|---|---|
| `~/fcbbbb` | NX (mounted at `/opt/fcbbbb`) | The **default** FCB camera driver (`fcb_base_driver`, non-ROS), used by `frame_sources.py` with `--fcb-driver fcbbbb` |
| `~/fcb_orin_ros` | NX, run by `fcb_jazzy` | The ROS FCB driver (`--fcbros`) |
| `~/receive/dgx_trauma_live.py` + a copy of `gate3_submission.py` | DGX | The receiver: pulls the trauma frames from port 9843, runs the injury model (Qwen engine), posts `/verdict`, writes its FINAL REPORT. Start: `python dgx_trauma_live.py --ip <NX-IP>` |
| `show_streamed_image.py` | DGX (`~/NX_rover1_pipeline`) | A viewer of every image the NX serves |
| `~/NX_rover1_pipeline` | DGX | The full backup of `~/teleops` (code, no weights or data) |

---

## 8. Fresh install outside the container (for development)

Not how the rover runs, but enough to import and run the bench modes on another Ubuntu 22.04 / Python 3.10 machine:

```bash
python3.10 -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 torchcodec==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu130        # or the CPU / your CUDA index
python3.10 -m pip install -r requirements.txt
python3.10 -m pip install openai-whisper==20250625            # needs pip >= 24
sudo apt install ffmpeg v4l-utils alsa-utils libgl1           # + ROS 2 Humble with mavros_msgs for the ROS parts
```

Then copy the weights (section 5) next to the code and set `TELEOPS_HOME` to a data folder. The bench mode with
no hardware is in README Part 2 §4.2; the ROS parts (rover mode, `--fcbros`, `--lidar`, `--steer`, the bridge) need
ROS 2 Humble.
