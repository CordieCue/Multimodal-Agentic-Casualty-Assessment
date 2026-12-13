"""Start-up checks and run-time watchdogs with readable errors, shared by the threads.

A SetupError is something the program cannot run without (bad path, no ROS, port taken,
no camera in --test). main() prints it as one ERROR block with the fix and exits with code 2.
Things that may come back on their own (camera topic not up yet, camera stalls, mavros not
connected) are WARNINGS, repeated by the watchdogs, and clear themselves when they recover.
"""
from __future__ import annotations

import os
import sys
import warnings

# PyTorch's cu130 wheel warns "Found GPU0 Orin which is of compute capability (CC) 8.7 ... not supported":
# the sm_80 kernels run on CC 8.7 (ABOUT.md 10.1) - the warning is noise
warnings.filterwarnings("ignore", message=r"Found GPU\d+ .*compute capability", category=UserWarning)
import threading
import time


class SetupError(Exception):
    def __init__(self, what, fix=""):
        super().__init__(what)
        self.what, self.fix = what, fix


def own_ips():
    """This machine's IPv4 addresses: every interface's (ip -4 addr; the container shares the host's network)."""
    import subprocess
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=5).stdout
        return {f.split("/")[0] for line in out.splitlines() for f in line.split()[3:4]}
    except (OSError, subprocess.SubprocessError):
        return set()


def check_ip(ip, why=""):
    """--ip <IPv4>: the DGX's address (each side names the OTHER - the rover gets the DGX's, the DGX's programs the
    NX's; nothing is ever guessed, there is no default). Optional (2026-10-23, the user): not given = no DGX is there
    -> None; the run goes on without it (no trauma verdict is waited for, no proof images are kept for IRIS). Given:
    not IPv4, loopback or one of this NX's own addresses -> SetupError before anything starts. -> the address / None."""
    import ipaddress
    import socket
    fix = "--ip <the DGX's IPv4> (or no --ip: no DGX); on the DGX: run_vlm --ip <this NX's IPv4>"
    if not ip:
        return None
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        raise SetupError(f"--ip {ip}: not an IPv4 address", fix)
    if addr.is_loopback or addr.is_unspecified:
        raise SetupError(f"--ip {ip}: that is this machine, not the DGX", fix)
    own = str(addr) in own_ips()
    if not own:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.bind((str(addr), 0))               # only an address of this machine binds
                own = True
            except OSError:
                pass
    if own:
        raise SetupError(f"--ip {ip} is this NX's own address - the DGX's is needed", fix)
    return str(addr)


def report(tag, err):
    """One clear block for a SetupError (or any start-up exception); returns exit code 2."""
    what = getattr(err, "what", f"{type(err).__name__}: {err}")
    fix = getattr(err, "fix", "")
    print(f"\n[{tag}] ERROR: {what}", flush=True)
    if fix:
        print(f"[{tag}]   fix: {fix}", flush=True)
    return 2


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def check_python(tag):
    """ROS 2 Humble's rclpy is built for Python 3.10; another Python cannot import it."""
    import sys
    if sys.version_info[:2] != (3, 10):
        print(f"[{tag}] !! WARNING: running on Python {sys.version.split()[0]}; ROS 2 Humble needs "
              f"3.10 (start with python3.10, ./start_teleops.sh or the docker image)", flush=True)


def require_ros():
    try:
        import rclpy  # noqa: F401
    except ImportError:
        raise SetupError("ROS 2 Python (rclpy) not found",
                         "source /opt/ros/humble/setup.bash (or jazzy) in this terminal, "
                         "or run in the Humble image: ./humble.sh run <file.py>")


def require_mavros_msgs():
    require_ros()
    try:
        import mavros_msgs.msg  # noqa: F401
        import mavros_msgs.srv  # noqa: F401
    except ImportError:
        raise SetupError("mavros_msgs not found (needed for /mavros/state and /mavros/set_mode)",
                         "sudo apt install ros-$ROS_DISTRO-mavros-msgs, then source ROS again")


def check_port(host, port):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
    except OSError as e:
        raise SetupError(f"cannot serve on {host}:{port} ({e.strerror})",
                         f"another Trauma_Thread / frame_extractor is running (ss -ltnp | grep {port}) "
                         f"or use --port")
    finally:
        s.close()


def check_models(cfg):
    """Weights present, CUDA there when asked for, Sapiens2 code importable. Never lets
    ultralytics / transformers try to DOWNLOAD a missing model."""
    if getattr(cfg, "person", "yoloe") == "yoloe" and not os.path.isfile(cfg.yoloe_weights):
        raise SetupError(f"YOLOE weights not found: {cfg.yoloe_weights}",
                         "copy weights/yoloe-11l-seg-person.pt next to the code, or --yoloe-weights")
    if cfg.sapiens and not os.path.isdir(cfg.sapiens_model):
        raise SetupError(f"Sapiens2 model folder not found: {cfg.sapiens_model}",
                         "copy weights/sapiens2_regions_0.8b_fp4/ (or the bf16 one, --sapiens-model "
                         "weights/sapiens2_regions_all_bf16), or --yoloe --no-sapiens")
    try:
        import torch
    except ImportError:
        raise SetupError("PyTorch not found", "run in the teleops image: ./humble.sh run / ./humble.sh test (see ABOUT.md)")
    if str(cfg.yolo_device).startswith("cuda") or cfg.sapiens:
        if not torch.cuda.is_available():
            raise SetupError("CUDA GPU not available to PyTorch",
                             "the container needs the GPU: docker run --runtime nvidia (humble.sh does); "
                             "check: python3 -c 'import torch; print(torch.cuda.is_available())'. "
                             "YOLOE alone can run with --yolo-device cpu --no-sapiens")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        raise SetupError("ultralytics not found", "run in the teleops image: ./humble.sh run / ./humble.sh test (see ABOUT.md)")
    if cfg.sapiens:
        try:
            from transformers import Sapiens2ForSemanticSegmentation  # noqa: F401
        except ImportError:
            raise SetupError("this transformers has no Sapiens2",
                             "needs transformers >= 5.13 (the image has 5.18): run in the teleops image "
                             "(./humble.sh run / test), or --no-sapiens")


# --------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# media: everything a run records goes into ITS folder, data/recordings/<date_time>/ (run_store.py,
# never overwritten; run.json describes it):
#   NN_camera_feed.mp4         the whole camera feed (MEDIA_CODEC, MEDIA_FPS)
#   images/<who>/              the raw frames the pipeline used (audio_feed, trauma_orbit, camfeed)
#   images/sent_to_dgx/        every image sent to the DGX (Trauma_Thread.py SAVED_STREAM_DIR)
# --------------------------------------------------------------------------
RECORD_FEED = True                                # the whole-run camera video, NN_camera_feed*.mp4: ON again 2026-11-06
                                                  # (the user, after a comp run with no full recording; it was OFF
                                                  # 2026-10-21 - 11-06, "don't record the whole time"). ~65 MB a minute
FEED_PART_S = 300.0                               # a new file every 5 min: a killed run loses at most the open part
                                                  # (an .mp4 cut off before release() does not play)
MEDIA_FPS = 10.0                                  # video: frames per second written (the playback rate)
MEDIA_CODEC = "mp4v"                              # video: MPEG-4 in .mp4 (the container's OpenCV has no H.264;
                                                  # MJPG is about twice the size and slower to encode)
_media = {"rec": None}


class MediaRecorder(threading.Thread):
    """The camera feed -> <run>/NN_camera_feed.mp4, MEDIA_FPS frames a second, never blocking the camera; a new
    file (NN_camera_feed_partK.mp4) every FEED_PART_S. path: the first file's path, or a function -> the next path."""

    def __init__(self, src, path):
        super().__init__(daemon=True)
        self._next = path if callable(path) else None
        self.src, self.path, self.writer, self.n = src, (path() if callable(path) else path), None, 0
        self.part, self.part_t = 1, None
        self._stop, self._lock = threading.Event(), threading.Lock()
        self._q = src.subscribe(qsize=2)
        self.start()

    def run(self):
        import queue
        import cv2
        nxt = 0.0
        while not self._stop.is_set():
            try:
                bgr = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            now = time.time()
            if now < nxt:
                continue
            nxt = now + 1.0 / MEDIA_FPS
            with self._lock:
                if self._stop.is_set():
                    break
                if self.writer is not None and self._next and now - self.part_t >= FEED_PART_S:
                    self.writer.release()             # this part is complete and playable
                    self.writer, self.part = None, self.part + 1
                    try:
                        self.path = self._next(self.part)
                    except Exception as e:
                        print(f"[camera] !! video recording stopped: {e}", flush=True)
                        break
                if self.writer is None:
                    self.part_t = now
                    os.makedirs(os.path.dirname(self.path), exist_ok=True)
                    h, w = bgr.shape[:2]
                    self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*MEDIA_CODEC), MEDIA_FPS, (w, h))
                self.writer.write(bgr)
                self.n += 1

    def close(self):
        self._stop.set()
        with self._lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
        try:
            self.src.unsubscribe(self._q)
        except Exception:
            pass


def start_media(src):
    """Record the camera into the run folder, NN_camera_feed.mp4 (once per process) - only with RECORD_FEED."""
    if RECORD_FEED and _media["rec"] is None and src is not None:
        try:
            import run_store
            def path(part=1):
                return run_store.reserve("mp4", "camera_feed" if part == 1 else f"camera_feed_part{part}",
                                         "camera (all models)")
            _media["rec"] = MediaRecorder(src, path)
        except Exception as e:                    # the recording never stops the pipeline
            print(f"[camera] !! video recording off: {e}", flush=True)


def close_media():
    """Finalise the video and the recordings still being converted (call before os._exit)."""
    rec, _media["rec"] = _media["rec"], None
    if rec is not None:
        rec.close()
    try:
        import run_store
        run_store.finish()
    except ImportError:
        pass


def save_frames(frames, who, prefix, quality=90):
    """Raw frames (BGR arrays, or (index, t, bgr) tuples) -> <run>/images/<who>/<prefix>_NNNN.jpg."""
    import cv2
    d = "images/" + who
    try:
        import run_store
        d = str(run_store.images(who))
        for i, f in enumerate(frames):
            bgr = f[2] if isinstance(f, tuple) else f
            cv2.imwrite(os.path.join(d, f"{prefix}_{i:04d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    except Exception as e:
        print(f"[camera] !! could not save frames to {d}: {e}", flush=True)


WARM_END_WHY = None   # set during a run in the warm process: the process ends after this run (warm.py; 2026-11-06)


def end_warm_after_run(why):
    """A run stopped while a casualty was still being assessed (2026-11-06, the user: "with --load don't run the
    pipeline directly"): its threads would go on in the warm process into the NEXT run (its takes, its report, its
    mode change - with no H / RC). The warm process ends after this run instead (= ./rover.sh unload); the next run
    loads the models again. Outside the warm process: nothing (the process ends anyway)."""
    global WARM_END_WHY
    if os.environ.get("TELEOPS_WARM_DAEMON") == "1":
        WARM_END_WHY = why


class WarmExit(BaseException):
    """hard_exit() inside the warm process: ends the RUN, not the process (the models stay)."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def hard_exit(code):
    """The end of a run that may have native (GPU) threads still running: no interpreter teardown
    (it aborts on them). In the warm process (./rover.sh load) only the run ends."""
    close_media()
    if os.environ.get("TELEOPS_WARM_DAEMON") == "1":
        raise WarmExit(code)
    sys.stdout.flush()
    os._exit(code)


def open_camera(cfg, wait_s=15.0, required=False, tag="camera"):
    """The camera (see _open_camera); with RECORD_FEED also recorded into the run folder (NN_camera_feed.mp4)."""
    import warm_cache
    src = _open_camera(cfg, wait_s, required, tag)
    if getattr(cfg, "flip", False):
        print(f"[{tag}] --flip: every camera frame is turned 180 deg (the camera is upside down)", flush=True)
    os.environ.pop("TELEOPS_UPRIGHT", None)        # (the model server lives on between runs: this run's own)
    from frame_sources import FileSource, turn_of
    if not isinstance(src, FileSource):
        os.environ["TELEOPS_UPRIGHT"] = turn_of(src)   # the audio's face steering: the camera's actual turn (+ --flip)
    if getattr(cfg, "cw90", False) and isinstance(src, FileSource):
        print(f"[{tag}] --cw90: a recorded clip is not turned (it is upright)", flush=True)
    start_media(src)
    warm_cache.track(src, lambda s: (s.close(), setattr(s, "closed", True)))   # warm: closed after the run
    _start_live_view(src)                         # tracked after the camera: stopped before it closes
    return src


def _start_live_view(src):
    """Live view (rtsp_tap.py, 2026-11-05): the camera -> the host's RTSP server (~/fcb_rtsp on the Jetson), when
    one is running. Off for a run: TELEOPS_RTSP=0. Never stops the pipeline."""
    try:
        import rtsp_tap
        import warm_cache
        tap = rtsp_tap.attach(src, log=lambda m: print(m, flush=True))
        if tap is not None:
            warm_cache.track(tap, lambda t: t.stop())
    except Exception as e:
        print(f"[camera] !! live view off: {e}", flush=True)


def _open_camera(cfg, wait_s=15.0, required=False, tag="camera"):
    """The camera source with readable errors.
    cfg.source fails to open, or sends no frame within wait_s -> cfg.fallback_source is tried
    (if set). Nothing works: SetupError when required (--test), else a warning and the
    watchdog keeps reporting."""
    kinds = [cfg.source]
    fb = getattr(cfg, "fallback_source", "")
    if fb and fb != cfg.source:
        kinds.append(fb)
    errors = []
    for i, kind in enumerate(kinds):
        device = cfg.device if i == 0 else ""
        last = i == len(kinds) - 1
        try:
            src = _open_one(cfg, kind, device)
        except SetupError as e:
            errors.append(e)
            if not last:
                print(f"[{tag}] !! WARNING: {e.what} -> trying the fallback camera source "
                      f"'{kinds[i + 1]}'", flush=True)
                continue
            break
        name = _camera_name(cfg, kind, device)
        src.kind, src.name = kind, name           # what is really in use (maybe the fallback)
        if _wait_first(src, wait_s):
            if i:
                print(f"[{tag}] camera: using the FALLBACK source {kind} {name}", flush=True)
            return src
        msg = f"no camera frames from {kind} {name} within {wait_s:g}s"
        fix = _no_frames_fix(cfg, kind)
        if not last:
            print(f"[{tag}] !! WARNING: {msg} -> trying the fallback camera source "
                  f"'{kinds[i + 1]}'", flush=True)
            src.close()
            errors.append(SetupError(msg, fix))
            continue
        if required:
            src.close()
            errors.append(SetupError(msg, fix))
            break
        print(f"[{tag}] !! WARNING: {msg} - waiting for it.\n[{tag}]    {fix}", flush=True)
        return src
    if len(errors) == 1:
        raise errors[0]
    raise SetupError(" | ".join(f"{k}: {e.what}" for k, e in zip(kinds, errors)),
                     " | ".join(f"{k}: {e.fix}" for k, e in zip(kinds, errors) if e.fix))


def _camera_name(cfg, kind, device):
    if kind == "ros":
        return cfg.image_topic
    if kind == "fcb":
        return f"{device or '(autodetect)'} via {getattr(cfg, 'fcb_driver', 'fcbbbb')}"
    return device or "/dev/video0"


def _no_frames_fix(cfg, kind):
    if kind == "ros":
        return ("start the ROS camera driver first: ~/podman_rover/rover.sh up fcb (the fcb_jazzy "
                f"container); check: ros2 topic hz {cfg.image_topic}")
    if kind == "fcb":
        return ("the board opened but sends no video: USB 3 port/cable? FCB powered? "
                "It may need a 12 V power cycle")
    return "is the camera connected / powered (FCB may need a 12 V power cycle)?"


def _open_one(cfg, kind, device):
    from frame_sources import FcbSourceError, open_source
    if kind == "ros":
        require_ros()
    if kind == "file" and not device:
        raise SetupError("--source file needs --device <video file>")
    if kind == "file" and not os.path.isfile(device):
        raise SetupError(f"video file not found: {device}")
    if kind in ("v4l2", "fcb") and device and not device.isdigit() and not os.path.exists(device):
        raise SetupError(f"camera device {device} does not exist",
                         "is the camera plugged in / powered? (ls /dev/video*)")
    if kind == "v4l2" and not device and not os.path.exists("/dev/video0"):
        raise SetupError("camera device /dev/video0 does not exist",
                         "is the camera plugged in / powered? (ls /dev/video*)")
    try:
        return open_source(kind, device, cfg.image_topic, cfg.width, cfg.height, cfg.fps,
                           fcb_driver=getattr(cfg, "fcb_driver", "fcbbbb"), flip=getattr(cfg, "flip", False),
                           cw90=getattr(cfg, "cw90", False))
    except FcbSourceError as e:
        raise SetupError(f"FCB camera: {e.what}", e.fix)
    except RuntimeError as e:
        fix = ("only ONE program may open the camera: stop the ROS driver (fcb_jazzy: "
               "~/podman_rover/rover.sh down fcb), start_camera.sh / fcb_ros.sh "
               "(fuser -v /dev/video0), or use --source ros") if kind == "v4l2" else ""
        raise SetupError(f"camera: {e}", fix)


def _wait_first(src, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if src.last_ok or src.n_frames:
            return True
        time.sleep(0.1)
    return False


def _vram():
    """bytes PyTorch holds on the GPU in this process (the models + its cache), or None (no CUDA yet: not
    started from here)"""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            return int(torch.cuda.memory_reserved())
    except Exception:
        pass
    return None


STAT_EVERY_S = 0.1          # the status box's values: looked at this often, sent when they change (else every 1 s)


class CameraWatchdog(threading.Thread):
    """Warns when the camera stops delivering (no frame for stall_s), every repeat_s while it
    lasts, and once when it is back (checked every second). When colorize.py reads this program's output
    (TELEOPS_COLORIZE=1, set by humble.sh / warm_client.py): '@@STAT fps=<camera fps> vram=<bytes>' for its
    status box (2026-10-22), looked at every STAT_EVERY_S, sent when a value changes and at least every second;
    colorize.py never shows or logs that line."""

    def __init__(self, src, name, stall_s=3.0, repeat_s=10.0, tag="camera"):
        super().__init__(daemon=True)
        self.src, self.name, self.stall_s, self.repeat_s, self.tag = src, name, stall_s, repeat_s, tag
        self.ok = True
        self.stat = os.environ.get("TELEOPS_COLORIZE") == "1"
        self.start()

    def fps(self, now, counts):
        """the camera's rate: the source's own (ROS stamps / the FCB grabber), else its frames over the last
        second here (counts: (time, n_frames)); 0 once nothing came for 2 s"""
        if now - (self.src.last_ok or 0.0) > 2.0:
            return 0.0
        f = getattr(self.src, "fps", None)
        if f:
            return float(f)
        (t0, n0), (t1, n1) = counts[0], counts[-1]
        return (n1 - n0) / (t1 - t0) if t1 > t0 else 0.0

    def send_stat(self, now, counts, sent):
        """'@@STAT ...' when the fps (0.1) or the VRAM (0.1 GB) changed, or 1 s after the last one"""
        counts.append((now, getattr(self.src, "n_frames", 0)))
        while len(counts) > 2 and now - counts[1][0] >= 1.0:
            counts.pop(0)
        fps, vram = round(self.fps(now, counts), 1), _vram()
        key = (fps, None if vram is None else round(vram / 1e8))
        if key != sent["key"] or now - sent["t"] >= 1.0:
            print(f"@@STAT fps={fps:.1f}" + (f" vram={vram}" if vram is not None else ""), flush=True)
            sent.update(key=key, t=now)

    def run(self):
        last_warn, t_start = 0.0, time.time()
        counts, sent, t_check = [], {"key": None, "t": 0.0}, t_start + 1.0
        while True:
            time.sleep(STAT_EVERY_S if self.stat else 1.0)
            if getattr(self.src, "stopped", False) or getattr(self.src, "closed", False):
                return                                # ROS after Ctrl-C / closed after a warm run: on purpose
            now = time.time()
            if self.stat:
                self.send_stat(now, counts, sent)
                if now < t_check:                     # the camera checks below: every second, as before
                    continue
                t_check = now + 1.0
            ref = self.src.last_ok or t_start
            age = now - ref
            if age > self.stall_s:
                if self.ok or now - last_warn > self.repeat_s:
                    what = "never received a frame" if not self.src.last_ok else f"no frame for {age:.0f}s"
                    print(f"[{self.tag}] !! WARNING: camera {self.name}: {what} - is the driver "
                          f"running / camera connected? Segments and feeds will be empty.", flush=True)
                    last_warn = now
                self.ok = False
            elif not self.ok:
                print(f"[{self.tag}] camera {self.name}: frames are back", flush=True)
                self.ok = True


_WATCHDOGS = {}                                  # topic -> its StateWatchdog (mavros_up)


def mavros_up(topic):
    """Is mavros_msgs/State arriving on `topic` (a message within the watchdog's stall_s)? False before the
    first one, and without a subscription. Audio_Thread: False = no MAVROS = DUMMY flags."""
    dog = _WATCHDOGS.get(topic)
    return bool(dog is not None and dog.last_t and time.time() - dog.last_t <= dog.stall_s)


class StateWatchdog(threading.Thread):
    """Warns when mavros_msgs/State stops arriving or says the autopilot is not connected - ONCE per outage
    (2026-10-21: no longer repeated every 15 s). note: what the program does meanwhile (Audio_Thread: the
    dummy flags); back: said when it arrives again. feed(msg) from the State callback."""

    def __init__(self, topic, stall_s=5.0, tag="mode", note="", back=""):
        super().__init__(daemon=True)
        self.topic, self.stall_s, self.tag, self.note, self.back = topic, stall_s, tag, note, back
        self.last_t, self.connected, self.ok = 0.0, None, True
        self.start()

    def feed(self, msg):
        self.last_t = time.time()
        c = bool(getattr(msg, "connected", True))
        if c != self.connected:
            if not c:
                print(f"[{self.tag}] !! WARNING: mavros is up but NOT connected to the autopilot "
                      f"(check the FCU cable / fcu_url)", flush=True)
            elif self.connected is False:
                print(f"[{self.tag}] autopilot connected", flush=True)
            self.connected = c

    def run(self):
        t_start = time.time()
        while True:
            time.sleep(1.0)
            try:
                import rclpy
                if not rclpy.ok():
                    return                          # ROS shut down (Ctrl-C): nothing to watch any more
            except ImportError:
                pass
            now = time.time()
            age = now - (self.last_t or t_start)
            if age > self.stall_s:
                if self.ok:                         # once per outage, not repeated
                    what = "nothing received" if not self.last_t else f"silent for {age:.0f}s"
                    print(f"[{self.tag}] !! WARNING: {self.topic}: {what} - no MAVROS? (ros2 topic echo "
                          f"{self.topic}). " + (self.note or "Mode changes are NOT seen.") + " (said once)",
                          flush=True)
                self.ok = False
            elif not self.ok:
                print(f"[{self.tag}] {self.topic}: receiving" + (f" - {self.back}" if self.back else " again"),
                      flush=True)
                self.ok = True


# --------------------------------------------------------------------------
# speaker / microphone
# --------------------------------------------------------------------------
def pico_present():
    """The 8-mic Pico array (Raspberry Pi RP2040/RP2350, USB vendor 2e8a) on USB?"""
    import glob
    for f in glob.glob("/sys/bus/usb/devices/*/idVendor"):
        try:
            if open(f).read().strip().lower() == "2e8a":
                return True
        except OSError:
            pass
    return False


def rode_present():
    """The RØDE VideoMic (the verbal fallback mic, 2026-10-24) among the ALSA sound cards? -> its card line or None."""
    try:
        cards = open("/proc/asound/cards").read()
    except OSError:
        return None
    for line in cards.splitlines():
        if "videomic" in line.lower() or "rode" in line.lower():
            return line.split(":", 1)[-1].strip().split(" - ")[-1]
    return None


def check_audio(tag="audio", speaker=True, pico=True, required=False):
    """Speaker = an ALSA playback device (/proc/asound/pcm); microphones = the Pico 8-mic array on
    USB (a serial device, not a sound card), else the RØDE VideoMic fallback (a USB sound card; teleops 2026-10-24:
    verbal_nulling's rode.py, chosen again before every take). Warnings unless required=True - but NO microphone at
    all is a SERIOUS ERROR: always raised (the casualty's answer could not be recorded)."""
    try:
        pcm = open("/proc/asound/pcm").read().lower()
    except OSError:
        pcm = ""
    missing = []
    try:                         # teleops 2026-11-03: the USB speaker, not just any playback device (HDMI has one)
        import speaker as _spk
        no_speaker = _spk.refresh() is None      # (2026-11-04: also its volume -> 100%)
    except ImportError:
        no_speaker = "playback" not in pcm
    if speaker and no_speaker:
        missing.append(("no speaker (USB playback card) found",
                        "plug in / power the USB speaker, then check: aplay -l"))
    if pico and not pico_present():
        rode = rode_present()
        if rode is None:
            raise SetupError("SERIOUS ERROR: no microphone - neither the Pico 8-mic array (USB 2e8a) nor the RØDE "
                             "VideoMic is plugged in",
                             "plug in the Pico array (lsusb | grep -i 2e8a) or the RØDE (arecord -l); --skip-audio "
                             "runs without the verbal task")
        if os.environ.get("TELEOPS_MIC_SAID") != "1":           # (the launcher said it already)
            print(f"[{tag}] !! Microphone: the RØDE ({rode}) - the FALLBACK, the Pico 8-mic array is not on USB "
                  "(one mic: no beamforming, no direction gate)", flush=True)
    for msg, fix in missing:
        if required:
            raise SetupError(msg, fix)
        print(f"[{tag}] !! WARNING: {msg}.\n[{tag}]    {fix}", flush=True)
    return not missing


# --------------------------------------------------------------------------
# the rover's flight mode
# --------------------------------------------------------------------------
def subscribe_mode(node, topic, on_mode, note="", back="", on_start=None):
    """mavros_msgs/State on `topic` -> on_mode(new, old) only when the mode CHANGES
    (mavros repeats the state ~1 Hz). The first message only sets the starting mode (on_start(mode), if given).
    note / back: the watchdog's words for "no MAVROS" / "it is back" (StateWatchdog); mavros_up(topic).
    Under colorize.py (TELEOPS_COLORIZE=1) each message also sends '@@STAT mode=<mode>': the status box's Mode row."""
    require_mavros_msgs()
    from mavros_msgs.msg import State
    from rclpy.qos import qos_profile_sensor_data       # best effort: matches any publisher
    last = {"mode": None}
    dog = StateWatchdog(topic, note=note, back=back)    # warns ONCE: no mavros / autopilot not connected
    _WATCHDOGS[topic] = dog

    stat = {"on": os.environ.get("TELEOPS_COLORIZE") == "1", "mode": None, "t": 0.0}

    def cb(msg):
        dog.feed(msg)
        now = time.monotonic()
        if stat["on"] and (msg.mode != stat["mode"] or now - stat["t"] >= 1.0):   # the status box's Mode row: on a
            print(f"@@STAT mode={msg.mode or '-'}", flush=True)                    # change, else at most 1 Hz
            stat.update(mode=msg.mode, t=now)
        old, new = last["mode"], msg.mode
        last["mode"] = new
        if old is not None and new != old:
            on_mode(new, old)
        elif old is None:
            print(f"[mode] starting mode {new}", flush=True)
            if on_start is not None:
                on_start(new)
    return node.create_subscription(State, topic, cb, qos_profile_sensor_data)
