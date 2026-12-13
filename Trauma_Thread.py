"""Trauma thread: rover-triggered frame extraction + trauma mini-gallery SERVER.
Same algorithm as frame_extractor.py (gallery code copied from finalised_pipeline):

    camera (frame_sources.py: ROS topic / V4L2 / file; swap the driver there)
      -> REGION segment buffer (1 frame/s, near-duplicates dropped)
      -> on REGION STOP: every buffered frame handed to the frame listeners (e.g. Occular)
                         and, with SAVE_FEED, saved to <segment>/feed/
      -> person crop (Sapiens2 0.8B FP4 on the whole frame; --yoloe: YOLOE) -> Sapiens2
         regions -> pick K crops
      -> publish the segment as a mini-gallery; the DGX pulls it (obc_receiver.py)

One casualty = one run of GLOBAL START ... GLOBAL STOP; REGION START/STOP cut it into
segments. Lenient: REGION START with no run opens one; a START while open closes the open
one first; GLOBAL STOP closes the open region first. Frames outside a region are never sent.

Wire format (unchanged, what obc_receiver.py pulls):
  GET /runs                                  {"runs": [RUN...], "status": {...}}
  GET /<run_id>_sNN/gallery_manifest.jsonl   one JSON line per crop
  GET /<run_id>_sNN/<run_id>/<crop>.jpg
  GET /status                                extractor + camera status
  POST /trigger {"kind": "global"|"region", "state": "start"|"stop"}   (TRIGGER = "http")

CASUALTY ANGLES (teleops 2026-10-20; the orbit is gone): at the casualty (HOLD = Stand-By; the vehicle's
modes since 2026-10-23: GUIDED the autonomy drives, HOLD the teleoperator's trigger (CH5 middle; LOITER until
16:55, TELEOPS_HOLD_SPEC.md), MANUAL the teleoperator drives) a CLIP_SEC clip is recorded = one segment -> the gallery above -> served. The rover is driven to the
next angle (MANUAL = Change) and the next HOLD records the next clip; after TRAUMA_ANGLES the run
closes -> the DGX runs the trauma inference. The terminal is an RC too (rc.py: H / G / M / Q, no Enter).

Standalone:   python3 Trauma_Thread.py [same flags as frame_extractor.py]  (or ./launch.sh)
              --trigger mavros: every HOLD (the RC, or H) records one angle (AngleDriver)
Unified file: t = TraumaThread(cfg, src=shared_source).start()   (Audio_Thread.py does this)
              rec = t.clip_start(); ... t.add_clip(rec); t.close_casualty()
              (angle 1 starts beside the audio + motor tasks; add_clip only with a TRAUMA verdict)
              CASUALTY FRAMES (teleops 2026-10-21, Audio_Thread's casualty flow, CASUALTY_FLOW_PLAN.md; the
              angle clips above are its --verbal-first order): no clips, no Change. The motor task hands its
              trauma frames over as they are known - t.add_frames("posture", frames) (2 posture frames), then
              t.add_frames("obeyed", ...) (2 of the held arm, when a motor prompt was obeyed) - each a segment of
              the casualty's run, cropped with the pose model's person box (no gallery models); t.close_casualty()
              once the motor verdict is in. The eyes: t.ocular_window(label, until) (motor prompt 1 + its response,
              or verbal prompt 1 for a casualty with no motor prompt).
              --test: every angle back to back (TRAUMA_ANGLES x CLIP_SEC), then keep serving
              --bypass: angle 1 NOW, then H for each next angle; Q / Ctrl-C closes the casualty
                        (run closed -> DGX inference) and keeps serving
              --smoke: no camera, no models, no ROS: publishes ONCE a closed run with one
                       segment of magenta crops in the real wire format (/runs, manifest, crops)
                       + a MAGENTA image, then only serves, so the DGX pull can be tested
              --camfeed: open the camera, take ONE frame, close the camera, serve that frame
                         as http://<ip>:PORT/camfeed.jpg AND in the real wire format (a closed
                         run, 1 segment, 1 crop = the whole frame) (no models; ROS only with --source ros)
              --smoke_ros: no camera, no models, but the REAL /mavros/state (and the terminal H):
                           every HOLD = one angle of magenta crops; after TRAUMA_ANGLES the run
                           closes (-> the DGX pulls it like a real casualty). Never commands the rover.
              --manual: frames captured BY HAND. Enter in the terminal (or the Capture button on
                        http://<ip>:PORT/manual, or POST /capture, or ANY flight-mode change on
                        /mavros/state = the RC mode switch) takes MANUAL_FRAMES camera frames over
                        MANUAL_SPAN s (2 over 2 s) -> YOLOE person box on each -> the crops are
                        published as one segment; the DGX segments them (Sapiens2) and runs the
                        injury model. n + Enter (Next casualty, POST /next) closes the casualty ->
                        the DGX's final verdict; the next capture opens a new one. No Sapiens2 here.
The HTTP server runs for the whole life of the process, not of a casualty or a run: after
close_casualty() and after the first Ctrl-C the crops stay available.
Ctrl-C once: stop capturing, close the open run, finish the queued segments, keep SERVING.
Ctrl-C again: exit.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import numpy as np

from checks import (CameraWatchdog, SetupError, check_ip, check_models, check_port, open_camera,  # noqa: F401
                    report, require_mavros_msgs, require_ros, subscribe_mode, save_frames, close_media,
                    hard_exit)
from frame_sources import open_source  # noqa: F401  (kept for unified files importing it from here)
import run_store                          # noqa: E402  (the run folder: data/recordings/<date_time>/)
import timings                            # noqa: E402  (each step's / model's time -> the run's TIMINGS)
from gallery import SIDES, _gallery_thumb, _sharpness, _sim, body_side, select_gallery
from person_detector import _focus_box_idx, finish_crop, person_box
from region_view import poly_area

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# hyperparameters (defaults = frame_extractor.py / the Spark galleries)
# --------------------------------------------------------------------------
# camera
# The two FCB drivers: fcbbbb (~/fcbbbb, opened in this process, no ROS) = DEFAULT;
# fcb_orin_ros (~/fcb_orin_ros, the ROS driver; fcb_jazzy container / fcb_ros.sh) = --fcbros,
# which reads its JPEG stream IMAGE_TOPIC (= --source ros --fallback-source "").
SOURCE = "fcb"                          # fcb (FCB opened directly, no ROS) | ros (fcb_orin_ros topic) | v4l2 | file
FALLBACK_SOURCE = "ros"                 # tried when SOURCE fails or sends nothing ("" = none)
FCB_DRIVER = "fcbbbb"                   # source fcb: fcbbbb (~/fcbbbb) | manipulator (fcb_manipulator/)
# source ros: fcb_orin_ros's JPEG stream (raw ~/image_raw is 1080p60 = too much for DDS)
IMAGE_TOPIC = "/fcb_driver/image_raw/compressed"
DEVICE = ""                             # v4l2: /dev/video0; file: a video path
WIDTH, HEIGHT, FPS = 1920, 1080, 30.0
FLIP = False                            # --flip: turn every camera frame 180 deg (the camera mounted upside down)
# triggers (standalone only; in the unified file the flag manager calls emit())
TRIGGER = "http"                        # http | ros | timer | mavros
TRIGGER_TOPIC = "/frame_extraction/trigger"
# casualty ANGLES (teleops 2026-10-20; the orbit is gone). Stand-By (HOLD) at the casualty records a
# CLIP_SEC clip = one segment of the casualty's run -> the gallery (person finder + Sapiens2 regions ->
# the K best crops) -> served to the DGX. In Audio_Thread.py angle 1 records beside the audio + motor
# tasks and goes on only with a TRAUMA verdict; the rover is then driven to the next angle (Change =
# MANUAL) and the next HOLD records the next angle. After TRAUMA_ANGLES the run closes -> the DGX runs
# the trauma inference. The terminal (rc.py: H / G / M / Q) works like the RC switch.
MAVROS_STATE_TOPIC = "/mavros/state"    # mavros_msgs/State, field .mode
ASSESS_MODE = "HOLD"                    # Stand-By: an angle's clip is recorded (the teleoperator's trigger, rc.ASSESS)
MANUAL_MODE = "MANUAL"                  # Change (the teleoperator drives; GUIDED = the autonomy drives)
CLIP_SEC = 10.0                         # seconds of camera per angle (one frame every CLIP_EVERY s kept)
CLIP_EVERY = 2.5                        # an angle's clip keeps one camera frame every this many s (10 s -> 4 frames,
                                        # at 0 / 2.5 / 5 / 7.5 s; was 1 a second, 2026-10-21); the ocular task reads
                                        # the camera itself (ocular/config.yaml fps / target_frames), not this
TRAUMA_ANGLES = 2                       # angles per casualty; after the last one the run closes (DGX inference)
WINDOW_SEC = 5.0                        # timer: seconds per segment
TIMER_SEGMENTS = 4                      # timer: segments per run
TIMER_RUNS = 0                          # timer: stop after N runs (0 = never)
TIMER_GAP = 0.0
# selection
FRAMES_PER_SEGMENT = 2                  # K crops sent per segment
PER_SIDE = 1                            # max crops per side within a segment
SEG_SCAN = 4                            # candidate frames per segment through the person finder + Sapiens2
BUFFER_FPS = 1.0
BUFFER_DEDUP = 0.95
BUFFER_MAX = 32
RUN_DEDUP = 0.95                        # skip candidates like a crop already sent this run (0 = off)
GALLERY_DEDUP = 0.95
QUOTA_REL = 0.3
BLUR_REL = 0.2
MIN_SHARPNESS = 0.0
SHADOW_MIN = 0.2                        # segmented body must span this share of the crop
# models
# Who finds the casualty in a frame (the person crop):
#   sapiens (default): the Sapiens2 region model itself, one pass on the whole frame (its
#                      foreground = the body); no YOLOE loaded
#   yoloe   (--yoloe): YOLOE's person box, then Sapiens2 regions on the crop (the old way)
PERSON = "sapiens"
SAPIENS_PERSON_CONF = 0.3               # sapiens: a pixel counts as body at this confidence
SAPIENS_PERSON_MIN_AREA = 0.002         # sapiens: smallest body, as a share of the frame
SAPIENS_PERSON_SCALE = 0.75             # sapiens: person pass on a 768x576 canvas (~2x faster than
                                        # the 1024x768 region pass; 1.0 = full size)
YOLOE_WEIGHTS = str(HERE / "weights" / "yoloe-11l-seg-person.pt")
PERSON_CONF = 0.25
YOLO_DEVICE = "cuda:0"
SAPIENS = True
# Sapiens2 0.8B (fine-tuned 7 regions) with FP4 weights (sapiens_fp4.py; 538 MB instead of
# 1.66 GB). The bf16 original stays in weights/sapiens2_regions_all_bf16 (--sapiens-model).
SAPIENS_MODEL = str(HERE / "weights" / "sapiens2_regions_0.8b_fp4")
SAPIENS_ROTATE = "none"                 # none: 1 pass per crop; auto: landscape tried at +/-90
SAPIENS_MIN_CONF = 0.85
SAPIENS_MIN_REGION = 0.005
# storage + serving
SAVE_FEED = True                        # every buffered frame -> <segment>/feed/*.jpg
FEED_QUALITY = 90
DATA_HOME = os.environ.get("TELEOPS_HOME") or os.path.expanduser("~")   # docker: /data (a volume)
OUT_ROOT = os.path.join(DATA_HOME, "frame_extraction_sessions")
ARCHIVE_ROOT = os.path.join(DATA_HOME, "frame_extraction_archive")   # "" = off
SMOKE_ROOT = os.path.join(DATA_HOME, "frame_extraction_smoke")      # --smoke: kept apart from real runs
# printed with every server URL: the DGX side (show_streamed_image.py takes the address as argument)
VIEWER_CMD = "python3 ~/NX_rover1_pipeline/show_streamed_image.py http://{ip}:{port}"
# every image the server publishes (crops, --camfeed frame, --smoke magenta) is ALSO copied into the run
# folder (run_store.py), flat, as images/<this>/<segment>_f<frame>.jpg ("" = off)
SAVED_STREAM_DIR = "sent_to_dgx"
OCULAR = True                           # the ocular task (eyes open / closed, ocular/): every angle's clip window is
                                        # also read by the eye classifier; the casualty's vote over its angles.
                                        # False = --skip-ocular (no eye models). Off in --manual
SKIP_GALLERY = False                    # --skip-gallery: no person / region models; each segment publishes
                                        # its LATEST raw camera frame (a frame every segment, ~4 s)
MANUAL_CAPTURE = False                  # --manual: a key / the web button / an RC mode change captures frames
                                        # -> YOLOE person crops -> one segment for the DGX (Sapiens2 + the
                                        # injury model run there)
MANUAL_FRAMES = 2                       # --manual: frames per capture (1 = the press only)
MANUAL_SPAN = 2.0                       # --manual: seconds from a capture's first frame to its last
MANUAL_RC = True                        # --manual: every flight-mode change on MAVROS_STATE_TOPIC (the RC
                                        # mode switch, whichever mode) is a capture too
MANUAL_MAX_AGE = 2.0                    # --manual: newest camera frame older than this (s) -> a warning
CASUALTY_FRAMES = False                 # Audio_Thread's casualty flow sets it (teleops 2026-10-21): the trauma frames
                                        # come from the motor task (add_frames: the pose model's person box), no angle
                                        # clips and no gallery models (Sapiens2 / YOLOE are not loaded)
OCULAR_MAX_S = 20.0                     # casualty flow: an ocular window is never open longer than this
HOST, PORT = "0.0.0.0", 9843           # the DGX pulls the casualty frames here (2026-10-22, was 8090)
VLM_PORT = 9821                         # the DGX's VLM sends its JSON here (2026-10-22): its trauma verdict ({run_id,
                                        # ...}, as POST /verdict) or ICD bodies ({casualty_id, type, value}, one or a list)


def default_config(**overrides):
    """The hyperparameters above as one namespace (lower-case names); overrides win."""
    cfg = {k.lower(): v for k, v in globals().items() if k.isupper() and k != "HERE"}
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
class PersonDetector:
    """YOLOE, text-prompted "person". A model saved with the class baked in
    (yoloe-11l-seg-person.pt) loads without the 600 MB MobileCLIP text encoder."""

    def __init__(self, weights, device="cuda:0", conf=0.25):
        from ultralytics import YOLOE
        cwd = os.getcwd()
        try:                       # the text encoder is looked up next to the weights
            os.chdir(os.path.dirname(os.path.abspath(weights)))
            self.model = YOLOE(weights)
            if list(self.model.names.values()) != ["person"]:
                self.model.set_classes(["person"], self.model.get_text_pe(["person"]))
        finally:
            os.chdir(cwd)
        self.device, self.conf = device, conf

    def box(self, rgb):
        res = self.model.predict(rgb[:, :, ::-1], conf=self.conf, device=self.device,
                                 verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        return xyxy[_focus_box_idx(xyxy, rgb.shape[:2])].tolist()


class SapiensPerson:
    """The person finder without YOLOE: the Sapiens2 region model on the whole frame."""

    def __init__(self, seg, conf=SAPIENS_PERSON_CONF, min_area=SAPIENS_PERSON_MIN_AREA,
                 scale=SAPIENS_PERSON_SCALE):
        self.seg, self.conf, self.min_area, self.scale = seg, conf, min_area, scale

    def box(self, rgb):
        return self.seg.person_box(rgb, min_conf=self.conf, min_area_frac=self.min_area,
                                   scale=self.scale)


# --------------------------------------------------------------------------
# run state, written atomically (the Spark polls GET /runs)
# --------------------------------------------------------------------------
class RunStore:
    def __init__(self, out_root: Path):
        self.dir = out_root / "runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._runs = {}

    def _write(self, run):
        p = self.dir / f"{run['run_id']}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def open_run(self, run_id, trigger, **meta):
        """meta: the casualty's (casualty, casualty_id - its ICD id, Audio_Thread) -> the run record on /runs"""
        with self._lock:
            run = {"run_id": run_id, "state": "open", "trigger": trigger,
                   "t_start": time.time(), "t_stop": None,
                   "ts_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "host": socket.gethostname(), "segments": [], **meta}
            self._runs[run_id] = run
            self._write(run)

    def add_segment(self, run_id, seg):
        with self._lock:
            self._runs[run_id]["segments"].append(seg)
            self._write(self._runs[run_id])

    def update_segment(self, run_id, seg_id, **kw):
        with self._lock:
            for s in self._runs[run_id]["segments"]:
                if s["id"] == seg_id:
                    s.update(kw)
            self._write(self._runs[run_id])

    def set_state(self, run_id, state):
        with self._lock:
            run = self._runs[run_id]
            run["state"] = state
            if state == "closing":
                run["t_stop"] = time.time()
            self._write(run)

    def _load(self, run_id):
        run = self._runs.get(run_id)
        if run is None:
            p = self.dir / f"{run_id}.json"
            if p.is_file():
                run = self._runs[run_id] = json.loads(p.read_text(encoding="utf-8"))
        return run

    def get(self, run_id):
        """A run's record (this session's, or its file), or None."""
        with self._lock:
            return self._load(run_id)

    def update_run(self, run_id, **kw):
        """Fields added to a run's record, open or closed (the FINAL REPORT's halves: nx_report, dgx_verdict)."""
        with self._lock:
            run = self._load(run_id)
            if run is None:
                return False
            run.update(kw)
            self._write(run)
            return True

    def find(self, **kw):
        """The newest run of this session whose fields match kw (e.g. casualty=<cid>), or None."""
        with self._lock:
            hits = [r for r in self._runs.values() if all(r.get(k) == v for k, v in kw.items())]
        return max(hits, key=lambda r: r.get("t_start") or 0)["run_id"] if hits else None


# --------------------------------------------------------------------------
# one REGION segment: frames sampled from the camera between START and STOP
# --------------------------------------------------------------------------
class SegmentBuffer(threading.Thread):
    """One frame every 1/--buffer-fps s (wall clock); a frame whose 96x96 thumbnail
    correlates > --buffer-dedup with one already kept is dropped (a stopped rover does not
    fill the segment with one view); past --buffer-max frames every other one is dropped
    and the sampling interval doubles (bounded memory, still spans the segment)."""

    def __init__(self, src, seg_id, idx, run_t0, buffer_fps, max_frames, dedup_thr):
        super().__init__(daemon=True)
        self.src, self.seg_id, self.idx, self.run_t0 = src, seg_id, idx, run_t0
        self.interval = 1.0 / max(buffer_fps, 0.01)
        self._next_t = 0.0
        self.max_frames, self.dedup_thr = max(4, max_frames), dedup_thr
        self.frames, self._thumbs = [], []          # [(frame_index, t_rel, bgr)]
        self.n_sampled = self.n_dup = 0
        self.t_start, self.t_stop = time.time(), None
        self._halt = threading.Event()
        self._q = src.subscribe(qsize=4)
        self.start()

    def run(self):
        import cv2
        while not self._halt.is_set():
            try:
                bgr = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t = time.time()
            if t < self._next_t:
                continue
            self._next_t = t + self.interval
            self.n_sampled += 1
            if self.dedup_thr > 0:
                g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (96, 96),
                               interpolation=cv2.INTER_AREA).astype(np.float32)
                if any(_sim(g, k) > self.dedup_thr for k in self._thumbs):
                    self.n_dup += 1
                    continue
                self._thumbs.append(g)
            fps = self.src.fps or 30.0
            self.frames.append((int(round((t - self.run_t0) * fps)), t - self.run_t0, bgr))
            if len(self.frames) > self.max_frames:
                self.frames, self._thumbs = self.frames[::2], self._thumbs[::2]
                self.interval *= 2

    def close(self):
        self.t_stop = time.time()
        self._halt.set()
        self.join(timeout=2)
        self.src.unsubscribe(self._q)
        return self


class ClipRecorder:
    """One casualty angle: the camera from NOW for `seconds` into a SegmentBuffer (one frame every CLIP_EVERY s,
    the first at once - the buffer an orbit segment used). It closes ITSELF when the time is up (a timer), so the
    clip is `seconds` long whoever waits for it and when (angle 1 in rover mode used to run until the casualty's
    verdict, 139 s); wait() returns it then."""

    def __init__(self, src, cfg, seconds):
        self.t0, self.seconds = time.time(), float(seconds)
        # no near-duplicate drop in a clip: a still casualty filmed for 10 s kept ONE frame of 10 (the drop is for
        # long drives); the clip is bounded anyway (seconds / CLIP_EVERY frames) and the gallery scans SEG_SCAN of
        # them evenly spaced and drops its own duplicates (GALLERY_DEDUP / RUN_DEDUP)
        self.buf = SegmentBuffer(src, "clip", 0, self.t0, 1.0 / max(cfg.clip_every, 0.01), cfg.buffer_max, 0.0)
        self._lock = threading.Lock()
        self._timer = threading.Timer(self.seconds, self._close)
        self._timer.daemon = True
        self._timer.start()

    def _close(self):
        with self._lock:
            if self.buf.t_stop is None:
                self.buf.close()

    def wait(self):
        left = self.t0 + self.seconds - time.time()
        if left > 0:
            time.sleep(left)
        self._close()
        return self.buf

    def discard(self):
        """No trauma: the clip is not needed (its frames go)."""
        buf = self.wait()
        frames, buf.frames = buf.frames, []
        return frames


class AngleDriver:
    """Standalone Trauma_Thread (rover / --bypass / --test): each HOLD (the RC, or H in the terminal)
    records one angle; after TRAUMA_ANGLES the run closes (-> the DGX inference) and the next HOLD
    starts a new casualty. (In Audio_Thread.py its controller does this, after the audio + motor tasks.)"""

    def __init__(self, trauma):
        self.trauma, self.n = trauma, 0
        self._busy = threading.Lock()

    def on_mode(self, new, old, source):
        print(f"[mode] {old} -> {new} ({source})", flush=True)
        if new == self.trauma.cfg.assess_mode:
            self.angle(source)

    def angle(self, source, wait=False):
        if not self._busy.acquire(blocking=False):
            print(f"[extract] {self.trauma.cfg.assess_mode} ({source}) while angle {self.n} records - ignored",
                  flush=True)
            return
        t = threading.Thread(target=self._angle, args=(source,), daemon=True)
        t.start()
        if wait:
            t.join()

    def _angle(self, source):
        import countdown
        cfg = self.trauma.cfg
        try:
            self.n += 1
            if self.n == 1:                      # a new casualty for the ocular task too
                self.trauma.ocular_casualty()
            rec = self.trauma.clip_start()
            countdown.countdown(cfg.clip_sec, "Recording", tag="trauma",
                                end_text=f"Angle {self.n} recorded")
            self.trauma.add_clip(rec, f"angle {self.n}, {source}")
            if self.n >= cfg.trauma_angles:
                self.trauma.close_casualty(f"{self.n} angle(s)")
                self.trauma.ocular_result(final=True)    # the eyes over all the angles
                print(f"[extract] casualty done: {self.n} angle(s) -> the DGX runs the trauma inference; "
                      f"the next {cfg.assess_mode} starts a new casualty", flush=True)
                self.n = 0
            else:
                print(f"[extract] move to angle {self.n + 1}, then {cfg.assess_mode} (H)", flush=True)
        finally:
            self._busy.release()


# --------------------------------------------------------------------------
# selection: the Spark gallery picker, on one segment
# --------------------------------------------------------------------------
def _finder_name(yolo):
    """The person finder's model, as the TIMINGS name it."""
    return {"PersonDetector": "YOLOE-11L (person)",
            "SapiensPerson": "Sapiens2 0.8B (person pass)"}.get(type(yolo).__name__, type(yolo).__name__)


def select_segment(args, yolo, seg, buf, run_thumbs):
    """-> (stats, chosen [(frame_index, t_rel, box, crop, region_area, side)])."""
    import cv2
    t_box, t_seg = [], []                        # each model's inference times -> the run's TIMINGS
    frames = buf.frames
    if len(frames) > args.seg_scan:              # evenly spaced over the segment
        pick = np.linspace(0, len(frames) - 1, args.seg_scan).round().astype(int)
        frames = [frames[i] for i in sorted(set(pick.tolist()))]
    cands, n_person, n_run_dup = [], 0, 0
    for fidx, t_rel, bgr in frames:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        bbox = yolo.box(rgb)
        t_box.append(time.perf_counter() - t)
        if bbox is None:
            continue
        box = person_box(rgb, bbox)
        crop = finish_crop(rgb, box)
        if crop is None:
            continue
        n_person += 1
        th = _gallery_thumb(crop)
        if args.run_dedup > 0 and any(_sim(th, k) > args.run_dedup for k in run_thumbs):
            n_run_dup += 1
            continue
        cands.append((fidx, t_rel, box, crop, th))
    info, n_shadow, n_empty = {}, 0, 0
    for k, (fidx, t_rel, box, crop, th) in enumerate(cands):
        area, side = {}, None
        if seg is not None:
            t = time.perf_counter()
            polys = {r: p for r, p in seg.predict(crop.convert("RGB")).items() if p and len(p) >= 3}
            t_seg.append(time.perf_counter() - t)
            area = {r: poly_area(p) for r, p in polys.items()}
            if not area:
                n_empty += 1
                continue
            xs = [x for p in polys.values() for x, _ in p]
            ys = [y for p in polys.values() for _, y in p]
            if (max(xs) - min(xs)) * (max(ys) - min(ys)) < args.shadow_min:   # off-body / shadow
                n_shadow += 1
                continue
            side, _ = body_side(polys, *crop.size)
        info[k] = {"area": area, "side": side, "t": fidx, "thumb": th,
                   "sharp": _sharpness(np.asarray(crop.convert("RGB")))}
    if info:                                     # blur gate, only if it leaves something
        vals = sorted(v["sharp"] for v in info.values())
        floor = max(args.min_sharpness, args.blur_rel * vals[len(vals) // 2])
        info = {k: v for k, v in info.items() if v["sharp"] >= floor} or info
    chosen = []
    if info:
        ids, _ = select_gallery(info, args.frames_per_segment, args.per_side,
                                args.quota_rel, args.gallery_dedup, (0.97, 0.99))
        chosen = [(cands[k][0], cands[k][1], cands[k][2], cands[k][3],
                   {r: round(a, 4) for r, a in info[k]["area"].items()},
                   SIDES[info[k]["side"]] if info[k]["side"] is not None else None,
                   cands[k][4]) for k in ids]
    stats = {"n_scanned": len(frames), "n_person": n_person, "n_run_dup": n_run_dup,
             "n_offbody": n_shadow, "n_nobody": n_empty}
    timings.add_many("trauma", "segment: gallery selection", t_box, model=_finder_name(yolo))
    timings.add_many("trauma", "segment: gallery selection", t_seg, model="Sapiens2 0.8B (regions)")
    return stats, chosen


def select_manual(yolo, buf):
    """--manual: each captured frame -> YOLOE person box -> the padded crop (the same person_box /
    finish_crop as the DGX galleries). No Sapiens2, no picking: the DGX segments the crops.
    -> (stats, chosen); a frame with no person adds no crop."""
    import cv2
    chosen, n_person, t_box = [], 0, []
    for fidx, t_rel, bgr in buf.frames:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        bbox = yolo.box(rgb)
        t_box.append(time.perf_counter() - t)
        if bbox is None:
            continue
        n_person += 1
        box = person_box(rgb, bbox)
        crop = finish_crop(rgb, box)
        if crop is not None:
            chosen.append((fidx, t_rel, box, crop, None, None, None))
    stats = {"n_scanned": len(buf.frames), "n_person": n_person, "n_run_dup": 0, "n_offbody": 0,
             "n_nobody": 0, "manual": True}
    timings.add_many("trauma", "segment: manual crops", t_box, model=_finder_name(yolo))
    return stats, chosen


def select_boxed(buf):
    """Casualty flow: each frame with the pose model's person box (camera px, buf.boxes) -> the padded crop (the same
    person_box / finish_crop as the gallery); no box -> the whole frame. Nothing picked: every frame is sent.
    -> (stats, chosen)."""
    import cv2
    from PIL import Image
    chosen, n_box = [], 0
    for (fidx, t_rel, bgr), box in zip(buf.frames, buf.boxes):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        crop, pbox = None, [0.0, 0.0, float(w), float(h)]
        if box is not None:
            pbox = list(person_box(rgb, box))
            crop = finish_crop(rgb, pbox)
            n_box += crop is not None
        if crop is None:                                  # no person box: the whole frame
            crop, pbox = Image.fromarray(rgb), [0.0, 0.0, float(w), float(h)]
        chosen.append((fidx, t_rel, pbox, crop, None, None, None))
    stats = {"n_scanned": len(buf.frames), "n_person": n_box, "n_run_dup": 0, "n_offbody": 0, "n_nobody": 0,
             "boxed": True}
    return stats, chosen


def publish_segment(out_root: Path, run_id, buf, chosen, stats):
    """<out_root>/<seg_id>/{<run_id>/<crops>.jpg, gallery_manifest.jsonl, session.json};
    crops first, manifest last via rename, so the Spark never sees half a gallery."""
    sdir = out_root / buf.seg_id
    vdir = sdir / run_id
    vdir.mkdir(parents=True, exist_ok=True)
    wire, local = [], []
    for fidx, t_rel, box, crop, region_area, side, _ in chosen:
        name = f"{buf.seg_id}_f{fidx:06d}.jpg"
        crop.save(vdir / name, quality=95)
        if SAVED_STREAM_DIR:                   # a copy of what is streamed; never stops the publish
            try:
                shutil.copy2(vdir / name, run_store.images(SAVED_STREAM_DIR) / name)
            except OSError as ex:
                print(f"[extract] !! could not copy {name} to {SAVED_STREAM_DIR}: {ex}", flush=True)
        e = {"video": run_id, "video_id": run_id, "run_id": run_id,
             "segment_id": buf.seg_id, "segment_idx": buf.idx,
             "frame_index": fidx, "timestamp_s": round(t_rel, 2),
             "person_box_px": [round(v, 1) for v in box], "crop_size": list(crop.size),
             "image": f"{run_id}/{name}", "region_area": region_area or None, "side": side,
             "gallery_select": (getattr(buf, "select", None) or
                                ("orin-manual" if getattr(buf, "manual", False) else
                                 "orin-sapiens" if region_area else "orin-yoloe"))}
        wire.append(json.dumps(e))
        local.append(str(vdir / name))
    (sdir / "session.json").write_text(json.dumps(
        {"segment_id": buf.seg_id, "run_id": run_id, "segment_idx": buf.idx, "label": getattr(buf, "label", None),
         "ts_local": time.strftime("%Y-%m-%d %H:%M:%S"), "n_crops": len(wire),
         "host": socket.gethostname(), **stats}, indent=1), encoding="utf-8")
    tmp = sdir / "gallery_manifest.jsonl.tmp"
    tmp.write_text("\n".join(wire) + "\n" if wire else "", encoding="utf-8")
    os.replace(tmp, sdir / "gallery_manifest.jsonl")
    return local


def save_feed(out_root: Path, frames, seg_id, quality=90):
    """Every buffered frame of the segment -> <out_root>/<seg_id>/feed/<seg_id>_fNNNNNN.jpg."""
    import cv2
    fdir = out_root / seg_id / "feed"
    fdir.mkdir(parents=True, exist_ok=True)
    for fidx, _, bgr in frames:
        cv2.imwrite(str(fdir / f"{seg_id}_f{fidx:06d}.jpg"), bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
    return len(frames)


# --------------------------------------------------------------------------
# controller: triggers -> runs/segments; one worker thread does the GPU selection
# --------------------------------------------------------------------------
def load_gallery_models(cfg):
    """-> (person finder, Sapiens2 regions) for this config - none with --skip-gallery. Through
    warm_cache: loaded once and kept in the warm process (./rover.sh load)."""
    import warm_cache
    if getattr(cfg, "casualty_frames", False):       # the motor task's frames, cropped with its person box
        print("[extract] trauma frames: the motor task's (posture + obeyed), cropped with the pose model's person "
              "box - no gallery models", flush=True)
        return None, None
    if getattr(cfg, "skip_gallery", False):          # raw frames: no person / region models at all
        print("[extract] --skip-gallery: no gallery models - every segment publishes its latest RAW "
              "frame", flush=True)
        return None, None
    key = ("trauma", cfg.person, cfg.sapiens, str(cfg.sapiens_model), str(cfg.yoloe_weights))
    return warm_cache.get(key, "trauma", lambda: _load_gallery_models(cfg))


def load_ocular(cfg):
    """-> (the eye classifier in its own process (ocular/watch.py RemoteEyes), ocular/config.yaml) or (None, ...):
    --skip-ocular, --manual, `enabled: false`, or it failed to start (logged - the angles go on without it).
    Through warm_cache: loaded once and kept in the warm process (./rover.sh load)."""
    if not getattr(cfg, "ocular", True) or getattr(cfg, "manual_capture", False):
        return None, None
    try:
        import loader
        import warm_cache
        from ocular.watch import RemoteEyes, load_cfg
        ocfg = load_cfg()
        if not ocfg.get("enabled", True):
            print("[ocular] off (ocular/config.yaml enabled: false)", flush=True)
            return None, ocfg

        def eyes():
            with loader.step("ocular (eye classifier)"):
                return RemoteEyes(ocfg)
        eng = warm_cache.get(("ocular",), "ocular", eyes)
        print(f"[ocular] eye classifier on {eng.device} (face detector: {', '.join(eng.det_providers)}) - "
              + ("reads the eyes while the casualty is prompted" if getattr(cfg, "casualty_frames", False) else
                 "reads every angle's clip"), flush=True)
        return eng, ocfg
    except Exception as e:
        print(f"[ocular] !! eye classifier unavailable - no ocular task: {e}", flush=True)
        return None, None


def _load_gallery_models(cfg):
    t0 = time.perf_counter()
    yolo = seg = None
    import loader
    with loader.step("trauma (" + " + ".join((["YOLOE"] if cfg.person == "yoloe" else [])
                                            + (["Sapiens2"] if cfg.sapiens else [])) + ")"):
        if cfg.person == "sapiens" and not cfg.sapiens:
            raise SetupError("--no-sapiens leaves no person finder (the default finds the person "
                             "with Sapiens2)", "add --yoloe (YOLOE boxes, no regions) or drop --no-sapiens")
        if cfg.sapiens:
            from segmenter import SapiensRegions
            seg = SapiensRegions(cfg.sapiens_model, rotate=cfg.sapiens_rotate,
                                 min_conf=cfg.sapiens_min_conf, min_region_frac=cfg.sapiens_min_region)
        if cfg.person == "yoloe":
            yolo = PersonDetector(cfg.yoloe_weights, cfg.yolo_device, cfg.person_conf)
        else:
            yolo = SapiensPerson(seg, cfg.sapiens_person_conf, cfg.sapiens_person_min_area,
                                 cfg.sapiens_person_scale)
        sap = "" if seg is None else (f"Sapiens2 0.8B {'FP4' if seg.fp4 else 'bf16'} "
                                      f"({os.path.basename(cfg.sapiens_model)})")
        print(f"[extract] person: {'YOLOE' if cfg.person == 'yoloe' else 'Sapiens2'} | regions: "
              f"{sap or 'off'} | loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    return yolo, seg


class RunController:
    def __init__(self, args, src, yolo, seg, out_root, store):
        self.args, self.src, self.yolo, self.seg = args, src, yolo, seg
        self.out_root, self.store = out_root, store
        self.events, self.jobs = queue.Queue(), queue.Queue()
        self.run_thumbs = {}
        self.run_id, self.run_t0, self.seg_n, self.region = None, 0.0, 0, None
        self.capturing = True
        self.last_segment = None
        self.frame_listeners = []           # fn(run_id, seg_id, frames) on every REGION STOP
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()
        self._ctl = threading.Thread(target=self._control, daemon=True)
        self._ctl.start()

    def emit(self, kind, state, source="?"):
        kind, state = str(kind).lower().strip(), str(state).lower().strip()
        if kind not in ("global", "region") or state not in ("start", "stop"):
            raise ValueError(f"bad trigger kind={kind!r} state={state!r}")
        self.events.put((kind, state, source))

    def capture(self, frames, source="?"):
        """--manual: the frames [(bgr, t), ...] of one capture -> its own segment (a crop per frame
        with a person). On the control thread like every trigger, so it never interleaves with a
        run being closed."""
        self.events.put(("manual", "capture", (frames, source)))

    def status(self):
        return {"run_id": self.run_id, "region_open": self.region.seg_id if self.region else None,
                "queued_segments": self.jobs.qsize(), "capturing": self.capturing,
                "last_segment": self.last_segment,
                "camera": {"frames": self.src.n_frames, "fps": round(self.src.fps or 0, 1),
                           "size": [self.src.w, self.src.h],
                           "age_s": round(time.time() - self.src.last_ok, 1) if self.src.last_ok else None}}

    def shutdown(self, timeout=None):
        self.emit("global", "stop", "shutdown")
        self.events.put(None)
        self._ctl.join(timeout=10)
        self.capturing = False
        self.jobs.put(None)
        self._worker.join(timeout=timeout)

    def _control(self):
        while True:
            ev = self.events.get()
            if ev is None:
                return
            kind, state, source = ev
            try:
                getattr(self, f"_{kind}_{state}")(source)
            except Exception as e:
                who = source[-1] if isinstance(source, tuple) else source     # capture: (frame, t, source)
                print(f"[extract] !! {kind} {state} from {who} failed: {e}", flush=True)

    def _global_start(self, source):
        if self.run_id:
            print(f"[extract] GLOBAL START while run {self.run_id} is open -> closing it", flush=True)
            self._global_stop(source)
        rid = time.strftime("run-%Y%m%d-%H%M%S")
        if (self.store.dir / f"{rid}.json").exists():
            rid += f"-{int(time.time() * 1000) % 1000:03d}"
        self.run_id, self.run_t0, self.seg_n = rid, time.time(), 0
        meta, self.casualty_meta = getattr(self, "casualty_meta", None) or {}, None   # this casualty's, once
        self.store.open_run(rid, self.args.trigger, **meta)
        print(f"\n[extract] ===== GLOBAL START  {rid}  ({source}) =====", flush=True)

    def _global_stop(self, source):
        if not self.run_id:
            print(f"[extract] GLOBAL STOP with no open run ({source}) - ignored", flush=True)
            return
        if self.region:
            self._region_stop(source)
        rid = self.run_id
        self.store.set_state(rid, "closing")
        self.jobs.put(("close", rid))            # FIFO: closes after its segments
        self.run_id = None
        print(f"[extract] ===== GLOBAL STOP   {rid}  ({source}, {self.seg_n} segments) =====",
              flush=True)
        try:                                     # run.json: the casualty runs of this run
            run_store.add("trauma_runs", dict(run=rid, stopped_by=source, segments=self.seg_n,
                                              stopped=time.strftime("%H:%M:%S")))
        except Exception:
            pass

    def add_clip(self, buf, source="?"):
        """A recorded angle (a closed SegmentBuffer) -> the next segment of the open run (one opens if
        none is). On the control thread like every trigger: never interleaves with a run closing."""
        self.events.put(("clip", "add", (buf, source)))

    def add_frames(self, label, frames, source="?"):
        """Casualty flow: the motor task's trauma frames [{bgr, box, wall}] -> the next segment of the open run (one
        opens if none is), cropped with their person boxes. On the control thread like every trigger."""
        self.events.put(("frames", "add", (label, frames, source)))

    def _frames_add(self, payload):
        label, frames, source = payload
        t0, t1 = min(f["wall"] for f in frames), max(f["wall"] for f in frames)
        if not self.run_id:
            self._global_start(source)
            self.run_t0 = min(self.run_t0, t0)            # the frames predate the run they open
        if self.region:                                   # never in the casualty flow; keeps the run consistent
            self._region_stop(source)
        self.seg_n += 1
        sid = f"{self.run_id}_s{self.seg_n:02d}"
        fps = self.src.fps or 30.0
        buf = SimpleNamespace(seg_id=sid, idx=self.seg_n, label=label, select="orin-yolo-pose", t_start=t0, t_stop=t1,
                              n_sampled=len(frames), n_dup=0, boxes=[f.get("box") for f in frames],
                              frames=[(int(round((f["wall"] - self.run_t0) * fps)), f["wall"] - self.run_t0, f["bgr"])
                                      for f in frames])
        self.store.add_segment(self.run_id, {"id": sid, "idx": self.seg_n, "status": "queued", "label": label,
                                             "t_start": t0, "t_stop": t1, "n_crops": 0, "n_buffered": len(frames)})
        for fn in self.frame_listeners:
            try:
                fn(self.run_id, sid, list(buf.frames))
            except Exception as e:
                print(f"[extract] !! frame listener {fn} failed on {sid}: {e}", flush=True)
        self.jobs.put(("segment", self.run_id, buf))
        print(f"[extract] -- FRAMES {label} -> {sid}  ({source})  {len(frames)} frame(s), "
              f"{sum(b is not None for b in buf.boxes)} with a person box, backlog {self.jobs.qsize()}", flush=True)

    def _clip_add(self, payload):
        buf, source = payload
        if not self.run_id:
            self._global_start(source)
            self.run_t0 = min(self.run_t0, buf.t_start)  # angle 1 predates the run it opens
        if self.region:                                  # never in the angle flow; keeps the run consistent
            self._region_stop(source)
        self.seg_n += 1
        buf.seg_id, buf.idx = f"{self.run_id}_s{self.seg_n:02d}", self.seg_n
        fps, off = self.src.fps or 30.0, buf.run_t0 - self.run_t0   # frame times -> this run's clock
        buf.frames = [(int(round((t + off) * fps)), t + off, bgr) for _, t, bgr in buf.frames]
        buf.run_t0 = self.run_t0
        self.store.add_segment(self.run_id, {"id": buf.seg_id, "idx": self.seg_n, "status": "queued",
                                             "t_start": buf.t_start, "t_stop": buf.t_stop, "n_crops": 0,
                                             "n_buffered": len(buf.frames), "n_sampled": buf.n_sampled,
                                             "n_dup": buf.n_dup})
        frames = list(buf.frames)
        for fn in self.frame_listeners:
            try:
                fn(self.run_id, buf.seg_id, frames)
            except Exception as e:
                print(f"[extract] !! frame listener {fn} failed on {buf.seg_id}: {e}", flush=True)
        self.jobs.put(("segment", self.run_id, buf))
        print(f"[extract] -- ANGLE {self.seg_n} -> {buf.seg_id}  ({source})  {len(frames)} frame(s) over "
              f"{(buf.t_stop or buf.t_start) - buf.t_start:.0f}s ({buf.n_dup} near-duplicates dropped), "
              f"backlog {self.jobs.qsize()}", flush=True)

    def _region_start(self, source):
        if not self.run_id:
            print("[extract] REGION START with no open run -> opening one", flush=True)
            self._global_start(source + "/implicit")
        if self.region:
            self._region_stop(source)
        self.seg_n += 1
        sid = f"{self.run_id}_s{self.seg_n:02d}"
        self.region = SegmentBuffer(self.src, sid, self.seg_n, self.run_t0, self.args.buffer_fps,
                                    self.args.buffer_max, self.args.buffer_dedup)
        self.store.add_segment(self.run_id, {"id": sid, "idx": self.seg_n, "status": "capturing",
                                             "t_start": self.region.t_start, "t_stop": None,
                                             "n_crops": 0})
        print(f"[extract] -- REGION START {sid}  ({source})", flush=True)

    def _region_stop(self, source):
        if not self.region:
            print(f"[extract] REGION STOP with no open region ({source}) - ignored", flush=True)
            return
        buf = self.region.close()
        self.region = None
        if not buf.frames:
            age = time.time() - self.src.last_ok if self.src.last_ok else None
            print(f"[extract] !! WARNING: {buf.seg_id} has NO frames - camera not delivering "
                  f"({'never received a frame' if age is None else f'last frame {age:.0f}s ago'}); "
                  f"it will publish 0 crops", flush=True)
        self.store.update_segment(self.run_id, buf.seg_id, status="queued", t_stop=buf.t_stop,
                                  n_buffered=len(buf.frames), n_sampled=buf.n_sampled,
                                  n_dup=buf.n_dup)
        frames = list(buf.frames)           # a snapshot; the arrays are shared, never modified
        for fn in self.frame_listeners:
            try:
                fn(self.run_id, buf.seg_id, frames)
            except Exception as e:
                print(f"[extract] !! frame listener {fn} failed on {buf.seg_id}: {e}", flush=True)
        self.jobs.put(("segment", self.run_id, buf))
        print(f"[extract] -- REGION STOP  {buf.seg_id}  ({source}) {buf.t_stop - buf.t_start:.1f}s, "
              f"{len(buf.frames)} frames kept ({buf.n_dup} duplicates dropped), "
              f"backlog {self.jobs.qsize()}", flush=True)

    def _manual_capture(self, payload):
        """--manual: the frames of one capture become segment N of the open run (one opens if none is)."""
        frames, source = payload
        if not self.run_id:
            self._global_start(source)
            self.run_t0 = min(self.run_t0, frames[0][1])    # the first frame predates the run it opens
        if self.region:                          # never with --manual; keeps the run consistent anyway
            self._region_stop(source)
        self.seg_n += 1
        sid = f"{self.run_id}_s{self.seg_n:02d}"
        fps = self.src.fps or 30.0
        t0, t1 = frames[0][1], frames[-1][1]
        buf = SimpleNamespace(seg_id=sid, idx=self.seg_n, manual=True, t_start=t0, t_stop=t1,
                              n_sampled=len(frames), n_dup=0,
                              frames=[(int(round((t - self.run_t0) * fps)), t - self.run_t0, bgr)
                                      for bgr, t in frames])
        self.store.add_segment(self.run_id, {"id": sid, "idx": self.seg_n, "status": "queued",
                                             "t_start": t0, "t_stop": t1, "n_crops": 0,
                                             "n_buffered": len(frames), "manual": True})
        for fn in self.frame_listeners:
            try:
                fn(self.run_id, sid, list(buf.frames))
            except Exception as e:
                print(f"[extract] !! frame listener {fn} failed on {sid}: {e}", flush=True)
        self.jobs.put(("segment", self.run_id, buf))
        print(f"[extract] -- CAPTURE {self.seg_n} -> {sid}  ({source})  {len(frames)} frame(s) "
              f"over {t1 - t0:.1f}s", flush=True)

    def _work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job[0] == "close":
                self.run_thumbs.pop(job[1], None)
                self.store.set_state(job[1], "closed")
                print(f"[extract] run {job[1]} CLOSED - every segment published", flush=True)
                continue
            _, rid, buf = job
            self.store.update_segment(rid, buf.seg_id, status="selecting")
            t0 = time.perf_counter()
            try:
                sent = self.run_thumbs.setdefault(rid, [])
                if getattr(buf, "boxes", None) is not None:      # casualty flow: the pose model's person boxes
                    stats, chosen = select_boxed(buf)
                elif getattr(self.args, "skip_gallery", False):   # raw: the segment's latest frame
                    from PIL import Image
                    chosen = []
                    if buf.frames:
                        fidx, t_rel, bgr = buf.frames[-1]
                        h, w = bgr.shape[:2]
                        chosen = [(fidx, t_rel, [0.0, 0.0, float(w), float(h)],
                                   Image.fromarray(bgr[:, :, ::-1]), None, None, None)]
                    stats = {"n_scanned": len(buf.frames), "n_person": 0, "n_run_dup": 0,
                             "n_offbody": 0, "n_nobody": 0, "raw": True}
                elif getattr(buf, "manual", False):              # --manual: the YOLOE crop of the frame
                    stats, chosen = select_manual(self.yolo, buf)
                else:
                    stats, chosen = select_segment(self.args, self.yolo, self.seg, buf, sent)
                    sent += [c[6] for c in chosen]
                stats["select_s"] = round(time.perf_counter() - t0, 2)
                timings.add("trauma", "segment: raw frame (--skip-gallery)" if stats.get("raw") else
                            "segment: manual crops" if stats.get("manual") else
                            "segment: casualty frames (person-box crops)" if stats.get("boxed") else
                            "segment: gallery selection", time.perf_counter() - t0, note=buf.seg_id)
                with timings.timer("trauma", "segment: publish + save images", note=buf.seg_id):
                    local = publish_segment(self.out_root, rid, buf, chosen, stats)
                    if self.args.save_feed:
                        stats["n_feed"] = save_feed(self.out_root, buf.frames, buf.seg_id,
                                                    self.args.feed_quality)
                    save_frames(buf.frames, "trauma", buf.seg_id, self.args.feed_quality)   # <run>/images/trauma_clips/
                self.store.update_segment(rid, buf.seg_id, status="done", n_crops=len(chosen), **stats)
                self.last_segment = {"id": buf.seg_id, "n_crops": len(chosen), **stats}
                print(f"[extract] >>> {buf.seg_id}: {len(chosen)} "
                      f"{'raw frame(s)' if stats.get('raw') else 'crop(s)'} published "
                      f"(person in {stats['n_person']}/{stats['n_scanned']}, "
                      f"{stats['n_run_dup']} already sent, {stats['n_offbody']} off-body) "
                      f"in {stats['select_s']:.1f}s", flush=True)
                if stats.get("manual") and not chosen:
                    print(f"[extract] !! {buf.seg_id}: no person in the captured frame - nothing sent "
                          f"to the DGX; aim at the casualty and capture again", flush=True)
                waiting = sum(1 for j in list(self.jobs.queue) if j and j[0] == "segment")
                if waiting:
                    print(f"[extract] !! selection is behind: {waiting} segment(s) waiting "
                          f"(lower --seg-scan)", flush=True)
                if self.args.archive_root and local:
                    dest = Path(self.args.archive_root) / buf.seg_id
                    dest.mkdir(parents=True, exist_ok=True)
                    for p in local:
                        shutil.copy2(p, dest / os.path.basename(p))
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.store.update_segment(rid, buf.seg_id, status="failed", error=str(e))
                print(f"[extract] !! {buf.seg_id} selection failed: {e}", flush=True)
            finally:
                buf.frames = []


# --------------------------------------------------------------------------
# trigger sources + HTTP
# --------------------------------------------------------------------------
def timer_source(ctl, args, stop_evt):
    runs = 0
    while not stop_evt.is_set():
        ctl.emit("global", "start", "timer")
        for _ in range(args.timer_segments):
            ctl.emit("region", "start", "timer")
            if stop_evt.wait(args.window_sec):
                return
            ctl.emit("region", "stop", "timer")
        ctl.emit("global", "stop", "timer")
        runs += 1
        if args.timer_runs and runs >= args.timer_runs:
            print(f"[extract] timer: {runs} run(s) done; idle, still serving", flush=True)
            return
        if stop_evt.wait(args.timer_gap):
            return


def ros_trigger_source(ctl, topic, node):
    """std_msgs/String "global start" | "global stop" | "region start" | "region stop"."""
    from std_msgs.msg import String

    def cb(msg):
        parts = msg.data.replace("_", " ").split()
        try:
            ctl.emit(parts[0], parts[1], f"ros:{topic}")
        except (ValueError, IndexError):
            node.get_logger().warn(f"bad trigger {msg.data!r} (want e.g. 'region start')")
    return node.create_subscription(String, topic, cb, 10)


class LatestFrame(threading.Thread):
    """--manual: keeps the newest camera frame, so a capture takes what the camera sees NOW."""

    def __init__(self, src):
        super().__init__(daemon=True)
        self.src, self.bgr, self.t = src, None, 0.0
        self._halt = threading.Event()
        self._q = src.subscribe(qsize=2)
        self.start()

    def run(self):
        while not self._halt.is_set():
            try:
                bgr = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            self.bgr, self.t = bgr, time.time()

    def close(self):
        self._halt.set()
        self.join(timeout=2)
        self.src.unsubscribe(self._q)


MANUAL_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Manual capture</title>
<style>body{font-family:sans-serif;margin:16px;background:#111;color:#eee}
button{font-size:26px;padding:22px 28px;margin:8px 8px 8px 0;border:0;border-radius:10px;cursor:pointer}
#cap{background:#2e8b57;color:#fff}#next{background:#b8860b;color:#fff}
#msg{font-size:18px;margin:12px 0}#st{color:#aaa;white-space:pre}#how{color:#aaa;margin:0 0 8px}</style></head><body>
<h2>Trauma - manual capture</h2>
<div id="how">@HOW@</div>
<button id="cap" onclick="go('capture')">Capture</button>
<button id="next" onclick="go('next')">Next casualty</button>
<div id="msg"></div><div id="st"></div>
<script>
async function go(a){const r=await fetch('/'+a,{method:'POST'});const j=await r.json();
document.getElementById('msg').textContent=(r.ok?'':'ERROR: ')+(j.message||JSON.stringify(j));st();}
async function st(){try{const j=await (await fetch('/status')).json();
document.getElementById('st').textContent='casualty: '+(j.run_id||'-')+'\\nlast: '+
(j.last_segment?j.last_segment.id+' -> '+j.last_segment.n_crops+' crop(s) sent':'-')+
'\\nwaiting: '+j.queued_segments+'   camera: '+(j.camera?j.camera.fps+' fps':'-');}catch(e){}}
document.addEventListener('keydown',e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();go('capture');}
else if(e.key==='n'){go('next');}});st();setInterval(st,2000);
</script></body></html>"""


class ManualCapture:
    """--manual: frames are captured BY HAND; one capture = `frames` frames over `span` s -> a YOLOE
    person crop each -> one segment. Buttons: the terminal (Enter = capture, n + Enter = next
    casualty, q + Enter = stop), the web page http://<ip>:PORT/manual (Capture / Next casualty;
    POST /capture, POST /next) and the RC mode switch (attach_rc: any flight-mode change = capture)."""

    def __init__(self, trauma, max_age=MANUAL_MAX_AGE, frames=MANUAL_FRAMES, span=MANUAL_SPAN):
        self.trauma, self.max_age = trauma, max_age
        self.frames, self.span = max(1, int(frames)), max(0.0, float(span))
        self.latest = LatestFrame(trauma.src)
        self.n, self.stopped, self.rc = 0, False, False
        self._burst = None                  # the thread taking the rest of a capture's frames
        self._lock = threading.Lock()

    def capture(self, source):
        """Frame 1 now, the rest over `span` s on a thread (the caller never waits) -> (http code, reply).
        A capture while one is still being taken is refused: a double press / a quick switch flip
        back and forth is one capture."""
        with self._lock:
            if self.stopped:
                print(f"[extract] !! capture ({source}): stopped (Ctrl-C) - nothing captured; "
                      f"q / Ctrl-C again exits", flush=True)
                return 409, {"ok": False, "message": "capture is stopped (Ctrl-C)"}
            if self._burst is not None and self._burst.is_alive():
                print(f"[extract] !! capture ({source}): capture {self.n} is still taking its frames - "
                      f"ignored", flush=True)
                return 409, {"ok": False, "message": f"capture {self.n} is still taking its frames"}
            bgr, t = self.latest.bgr, self.latest.t
            if bgr is None:
                print(f"[extract] !! capture ({source}): no camera frame yet - nothing captured", flush=True)
                return 503, {"ok": False, "message": "no camera frame yet"}
            age = time.time() - t
            if age > self.max_age:
                print(f"[extract] !! capture ({source}): the newest camera frame is {age:.0f}s old "
                      f"(camera stalled?) - captured anyway", flush=True)
            self.n += 1
            if self.frames == 1:
                self.trauma.ctl.capture([(bgr, t)], source)
                more = ""
            else:
                self._burst = threading.Thread(target=self._take_rest, args=(self.n, [(bgr, t)], source),
                                               daemon=True)
                self._burst.start()
                more = f", {self.frames - 1} more over {self.span:g}s"
            return 200, {"ok": True, "capture": self.n, "frame_age_s": round(age, 2),
                         "message": f"capture {self.n}: frame 1 taken ({age:.1f}s old){more} - the "
                                    f"person crops go to the DGX"}

    def _take_rest(self, n, frames, source):
        """Frames 2..N of capture n, evenly to `span` s after the press; then the whole capture
        goes to the controller as one segment."""
        t_press = time.time()
        for k in range(1, self.frames):
            time.sleep(max(0.0, t_press + k * self.span / (self.frames - 1) - time.time()))
            bgr, t = self.latest.bgr, self.latest.t
            if t == frames[-1][1]:
                print(f"[extract] !! capture {n}: no new camera frame for frame {k + 1}/{self.frames} "
                      f"(camera stalled?) - skipped", flush=True)
                continue
            frames.append((bgr, t))
        self.trauma.ctl.capture(frames, source)

    def wait_capture(self):
        """Block until a capture still taking its frames has handed them over."""
        b = self._burst
        if b is not None and b.is_alive():
            print(f"[extract] waiting for capture {self.n} to take its last frame ...", flush=True)
            b.join(timeout=self.span + 5)

    def attach_rc(self, cfg):
        """Every flight-mode change on cfg.mavros_state_topic (the RC mode switch, any mode -> any
        mode) = a capture. Without ROS / mavros_msgs only a warning: the keys and the web button
        still work. -> True when listening."""
        try:
            require_mavros_msgs()
        except SetupError as e:
            print(f"[extract] !! --manual: RC mode changes NOT used ({e.what}) - keys / web button only",
                  flush=True)
            return False

        def on_mode(new, old):
            print(f"[mode] {old} -> {new}", flush=True)
            self.capture(f"rc:{new}")
        subscribe_mode(_ros_node(self.trauma.src, cfg), cfg.mavros_state_topic, on_mode)
        self.rc = True
        return True

    def how(self):
        return (f"One capture = {self.frames} frame(s) over {self.span:g} s"
                + ("; any RC mode change captures too." if self.rc else "."))

    def next_casualty(self, source):
        """Close the open casualty (run) -> the DGX gives its final verdict. A capture still taking
        its frames finishes first: it belongs to this casualty."""
        self.wait_capture()
        with self._lock:
            if self.stopped:
                return 409, {"ok": False, "message": "capture is stopped (Ctrl-C)"}
            self.trauma.ctl.emit("global", "stop", source)
            return 200, {"ok": True, "message": "casualty closed - the DGX gives the final verdict; "
                                                "the next capture starts a new casualty"}

    def keys(self):
        """The terminal: one command per line (Enter alone = capture). EOF (no terminal) = web only."""
        import signal
        import sys

        import re
        esc = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|O.|.)?")   # arrows / F-keys / Alt+key: not commands

        def loop():
            for line in sys.stdin:
                k = esc.sub("", line).strip().lower()
                if not k and "\x1b" in line:
                    continue                                 # only a key sequence (+ Enter): nothing to do
                if k in ("", "c", "capture"):
                    self.capture("key")
                elif k in ("n", "next", "d", "done"):
                    self.next_casualty("key")
                elif k in ("q", "quit", "exit"):
                    os.kill(os.getpid(), signal.SIGINT)      # = Ctrl-C (once: close + keep serving)
                elif k.isprintable():
                    print("[extract] keys: Enter = capture  ·  n = next casualty  ·  q = stop", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        with self._lock:
            self.stopped = True
        self.wait_capture()                     # its frames still reach the open casualty
        self.latest.close()


class Handler(SimpleHTTPRequestHandler):
    root = "."
    ctl = None
    accept_triggers = False
    segment_fn = None           # (unused: the orbit's rover segment events are gone)
    manual = None               # set (--manual): POST /capture, POST /next, the page GET /manual

    def handle(self):
        """A client that hangs up mid-reply (the DGX stopped or restarted while polling /runs) is not an error: no
        BrokenPipeError traceback in the pipeline's console."""
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=self.root, **kw)

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _trigger(self, p):
        if self.segment_fn is not None:
            code, obj = self.segment_fn(p.get("kind"), p.get("state"), f"http:{self.client_address[0]}")
            return self._json(code, obj)
        if not self.accept_triggers:
            return self._json(409, {"error": "triggers not accepted here: casualties are cut into angles "
                                             "by the mode (HOLD) / not started with --trigger http"})
        try:
            self.ctl.emit(p.get("kind"), p.get("state"), f"http:{self.client_address[0]}")
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        self._json(200, {"ok": True, **p})

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path.rstrip("/")
        if p == "/runs":
            runs = []
            rdir = Path(self.root) / "runs"
            for f in sorted(rdir.glob("*.json")) if rdir.is_dir() else []:
                try:
                    runs.append(json.loads(f.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass                       # being replaced; next poll
            return self._json(200, {"runs": runs, "status": self.ctl.status() if self.ctl else None})
        if p == "/status":
            return self._json(200, self.ctl.status() if self.ctl else {"loading": True})
        if p == "/trigger":
            return self._trigger({k: v[0] for k, v in parse_qs(u.query).items()})
        if p == "/manual" and self.manual is not None:
            body = MANUAL_PAGE.replace("@HOW@", self.manual.how()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        super().do_GET()

    def do_POST(self):
        p = urlparse(self.path).path.rstrip("/")
        if p in ("/capture", "/next"):
            if self.manual is None:
                return self._json(409, {"error": "not in --manual mode"})
            fn = self.manual.capture if p == "/capture" else self.manual.next_casualty
            code, obj = fn(f"http:{self.client_address[0]}")
            return self._json(code, obj)
        if p != "/trigger":
            return self._json(404, {"error": "POST only on /trigger (and /capture, /next with --manual)"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json(400, {"error": "body must be JSON"})
        self._trigger(body)


class TraumaThread:
    """The whole trauma side as one object, so a unified file can own it:
    models + HTTP server + RunController on a camera source that may be shared."""

    def __init__(self, cfg=None, src=None):
        self.cfg = cfg or default_config()
        self.src = src
        self.ctl = None
        self._listeners = []
        self.eyes, self.eyes_cfg = None, None    # the ocular task's eye classifier (load_ocular, in start())
        self.verdict_listeners = []              # fn(run record, the DGX's verdict) on every POST /verdict
        self.icd_listeners = []                  # fn(ICD bodies, source): ICD bodies the DGX's VLM sent (port 9821)
        self._oc = None                          # the open ocular casualty: dir, name, angles [(k, watch)]
        self._oc_lock = threading.Lock()

    def add_frame_listener(self, fn):
        """fn(run_id, seg_id, frames) on every REGION STOP; frames = [(frame_index, t_rel, bgr)].
        Runs on the trigger thread: copy what you need and return quickly."""
        self._listeners.append(fn)
        if self.ctl is not None:
            self.ctl.frame_listeners.append(fn)

    def start(self):
        """Raises checks.SetupError (with the fix) when something needed is missing."""
        cfg = self.cfg
        if not (getattr(cfg, "skip_gallery", False) or getattr(cfg, "casualty_frames", False)):
            check_models(cfg)                           # raw frames / the motor task's crops need no weights
        check_port(cfg.host, cfg.port)
        out_root = Path(cfg.out_root).resolve()
        try:
            out_root.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise SetupError(f"cannot create {out_root} ({e.strerror})", "use --out-root")
        store = RunStore(out_root)
        Handler.root, Handler.accept_triggers = str(out_root), cfg.trigger == "http"
        Handler.segment_fn = None               # (the orbit's rover segment events are gone)
        Handler.manual = None                   # --manual sets it once the camera is up (_main)
        # (9843 is the stream only. 2026-11-01, the user: the DGX writes its own trauma reports on the DGX. 2026-11-03:
        #  port 9821 (_vlm_listen) is opened again with a DGX - its verdict decides the priority's legs, nothing else)
        httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
        import warm_cache
        warm_cache.track(httpd, lambda h: (h.shutdown(), h.server_close()))   # warm: port freed after the run
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.dgx_ip = check_ip(getattr(cfg, "ip", None), "Trauma_Thread serves it")   # --ip: the DGX's (no guess)
        print(f"[extract] DGX link  ·  {self.dgx_ip}" if self.dgx_ip else      # the only line with an address
              "[extract] No DGX (no --ip)  ·  the trauma frames are not judged, no trauma reports", flush=True)
        if self.dgx_ip:                         # 2026-11-03 (the user): port 9821 again - the DGX's trauma verdict,
            self._vlm_listen()                  # used ONLY for the priority's legs (Audio_Thread.on_dgx_legs)
        print(f"[extract] serving {out_root} on port {cfg.port}  (GET /runs /status"
              + (", POST /trigger" if cfg.trigger == "http" else "") + ")",
              flush=True)
        print(f"[extract] DGX viewer: {VIEWER_CMD.format(ip='<this NX>', port=cfg.port)}", flush=True)
        if getattr(cfg, "manual_capture", False):
            print("[extract] frames: captured BY HAND (--manual: keys / web button / RC mode change), a "
                  "YOLOE person crop per captured frame", flush=True)
        elif getattr(cfg, "casualty_frames", False):
            print("[extract] casualty frames: 2 posture + 2 obeyed per casualty (the motor task's), each sent as it "
                  "is known; the run closes with the motor verdict", flush=True)
        elif cfg.trigger in ("none", "mavros"):
            print(f"[extract] casualty angles: a {cfg.clip_sec:g}s clip per angle, {cfg.trauma_angles} "
                  f"angle(s) per casualty -> the gallery picks {cfg.frames_per_segment} crop(s) per angle",
                  flush=True)

        yolo, seg = load_gallery_models(cfg)
        self.eyes, self.eyes_cfg = load_ocular(cfg)

        if self.src is None:                    # own camera (standalone); shared: caller's
            self.src = open_camera(cfg, required=getattr(cfg, "test", False), tag="extract")
            CameraWatchdog(self.src, getattr(self.src, "name", cfg.device),
                           tag="extract")
        print(f"[extract] camera: {getattr(self.src, 'kind', cfg.source)} {getattr(self.src, 'name', cfg.device)} "
              f"{self.src.w}x{self.src.h} ~{self.src.fps:.0f} fps", flush=True)

        self.ctl = RunController(cfg, self.src, yolo, seg, out_root, store)
        self.ctl.frame_listeners.extend(self._listeners)
        Handler.ctl = self.ctl
        return self

    def emit(self, kind, state, source="api"):
        self.ctl.emit(kind, state, source)

    # ---- casualty angles: one CLIP_SEC clip per angle, each clip one segment of the casualty's run ----
    @property
    def casualty_open(self):
        return bool(self.ctl is not None and self.ctl.run_id)

    def clip_start(self, seconds=None):
        """Start recording one angle NOW -> a ClipRecorder (its wait() returns the frames). The ocular task reads
        the same window from the camera itself (the clip keeps only one frame every CLIP_EVERY s)."""
        sec = self.cfg.clip_sec if seconds is None else seconds
        rec = ClipRecorder(self.src, self.cfg, sec)
        self._ocular_angle(sec)
        return rec

    def add_clip(self, rec, source="angle"):
        """A recorded angle -> the next segment of the casualty's run (one opens if none is): the gallery
        picks its crops and serves them to the DGX, in the background. -> the clip's buffer."""
        buf = rec.wait() if isinstance(rec, ClipRecorder) else rec
        if getattr(buf, "t_stop", None) is not None:      # the run's TIMINGS: the clip's camera time
            timings.add("trauma", "angle clip (camera)", buf.t_stop - buf.t_start, note=source)
        self.ctl.add_clip(buf, source)
        return buf

    def add_frames(self, label, frames, source="motor task"):
        """Casualty flow: the motor task's trauma frames [{bgr, box (camera px or None), wall}] -> the next segment of
        the casualty's run (the first opens it), cropped with their person boxes and served to the DGX in the
        background."""
        if self.ctl is not None and frames:
            self.ctl.add_frames(label, frames, source)

    def casualty_report(self, cid, report):
        """The casualty's own results (Audio_Thread's verdict: report.nx_report) -> its run record ("nx_report"): the
        DGX reads them on /runs for its FINAL REPORT. -> the run id, or None (no run: no trauma frames were sent)."""
        if self.ctl is None:
            return None
        rid = self.ctl.store.find(casualty=cid)
        if rid is not None:
            self.ctl.store.update_run(rid, nx_report=report)
        return rid

    def casualty_crops(self, cid):
        """The images this casualty's run sent to the DGX, per segment: [{"label": posture | obeyed | angle k,
        "segment": id, "files": [paths]}] (the casualty folder shows them beside the step that took them)."""
        if self.ctl is None:
            return []
        rid = self.ctl.store.find(casualty=cid)
        run = self.ctl.store.get(rid) if rid else None
        out = []
        for k, seg in enumerate((run or {}).get("segments", []), 1):
            d = Path(self.ctl.out_root) / seg["id"] / rid
            out.append(dict(label=seg.get("label") or f"angle {k}", segment=seg["id"],
                            files=[str(f) for f in sorted(d.glob("*.jpg"))] if d.is_dir() else []))
        return out

    def _vlm_listen(self):
        """Port VLM_PORT: what the DGX's VLM sends (POST, any path, JSON) -> vlm_json. Taken: a warning (its verdicts
        can still come on POST /verdict)."""
        tt = self

        class VlmHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                except ValueError:
                    code, obj = 400, {"error": "body must be JSON"}
                else:
                    code, obj = tt.vlm_json(body, f"vlm:{self.client_address[0]}")
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        try:
            port = int(getattr(self.cfg, "vlm_port", VLM_PORT) or VLM_PORT)
            srv = ThreadingHTTPServer((self.cfg.host, port), VlmHandler)
        except OSError as e:
            print(f"[extract] !! port {port} (the DGX's JSON) is taken ({e.strerror}): its verdicts come on "
                  "POST /verdict only", flush=True)
            return
        import warm_cache
        warm_cache.track(srv, lambda h: (h.shutdown(), h.server_close()))   # warm: the port is freed after the run
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def vlm_json(self, body, source):
        """The DGX's VLM's JSON (port VLM_PORT): its trauma verdict of a run (has run_id) -> as POST /verdict; ICD bodies
        (one or a list, each with casualty_id, type, value) -> the icd_listeners (Audio_Thread: the reports).
        -> (HTTP code, answer)."""
        if isinstance(body, dict) and body.get("run_id"):
            return self._dgx_verdict(body, source)
        bodies = body if isinstance(body, list) else [body] if isinstance(body, dict) else []
        if bodies and all(isinstance(b, dict) and {"casualty_id", "type", "value"} <= set(b) for b in bodies):
            for fn in list(self.icd_listeners):
                try:
                    fn(bodies, source)
                except Exception as e:
                    print(f"[report] !! the DGX's ICD bodies were not taken: {e!r}", flush=True)
            return 200, {"ok": True, "bodies": len(bodies)}
        return 400, {"error": "expected the trauma verdict ({run_id, ...}) or ICD bodies ({casualty_id, type, value})"}

    def _dgx_verdict(self, payload, source):
        """POST /verdict from the DGX receiver: its trauma verdict of a run -> the run record ("dgx_verdict") and the
        listeners (Audio_Thread prints the FINAL REPORT). -> (HTTP code, answer)."""
        rid = (payload or {}).get("run_id")
        if not rid:
            return 400, {"error": "run_id missing"}
        run = self.ctl.store.get(rid) if self.ctl is not None else None
        if run is None:
            return 404, {"error": f"no run {rid} here"}
        self.ctl.store.update_run(rid, dgx_verdict=dict(payload, received=round(time.time(), 3), source=source))
        if not self.verdict_listeners:                # Trauma_Thread alone: its line, nothing to combine with
            for comp, text in payload.get("lines") or []:
                print(f"[{str(comp).lower()}] {text}", flush=True)
        for fn in list(self.verdict_listeners):
            try:
                fn(run, payload)
            except Exception as e:                    # the DGX gets its answer whatever the console does
                print(f"[report] !! the DGX's verdict of {rid} was not shown: {e!r}", flush=True)
        return 200, {"ok": True, "run_id": rid}

    def close_casualty(self, source="angles done"):
        """GLOBAL STOP: the run closes once its segments are published -> the DGX runs the trauma
        inference on it. Nothing open: nothing happens (logged)."""
        if self.ctl is not None:
            self.ctl.emit("global", "stop", source)

    # ---- the ocular task (eyes open / closed): every angle's clip window, read by ocular/watch.py ----
    def ocular_casualty(self, out_dir=None, name=None):
        """A new casualty for the ocular task (an open one is dropped): its angles and their vote go to out_dir
        (default <run folder>/ocular/<name>). No eye classifier: nothing."""
        self.ocular_close()
        if self.eyes is None:
            return
        name = name or time.strftime("casualty_%H%M%S")
        with self._oc_lock:
            self._oc = dict(dir=Path(out_dir) if out_dir else Path(run_store.folder()) / "ocular" / name,
                            name=name, angles=[], reported=set())

    def _ocular_angle(self, seconds):
        """clip_start(): this angle's OcularWatch, open for the clip's `seconds` from now -> <dir>/angle<k>/."""
        if self.eyes is None:
            return
        if self._oc is None:                     # angle 1 without ocular_casualty(): a new casualty
            self.ocular_casualty()
        try:
            from ocular.watch import OcularWatch, clip_window
            with self._oc_lock:
                oc = self._oc
                k = len(oc["angles"]) + 1
                w = OcularWatch(self.eyes, self.eyes_cfg, log=lambda m: print(m, flush=True))
                w.start(self.src, None, oc["dir"] / f"angle{k}", windows=[clip_window(f"angle {k}", seconds)],
                        t0=time.monotonic(), video_name="clip.mp4")
                oc["angles"].append((k, w, time.monotonic() + float(seconds)))
            threading.Thread(target=self._ocular_angle_done, args=(oc, k, w, seconds), daemon=True,
                             name=f"ocular-angle{k}").start()
        except Exception as e:                   # ocular never stops an angle
            print(f"[ocular] !! angle not read: {e!r}", flush=True)

    def ocular_window(self, label, until, min_s=0.0, max_s=OCULAR_MAX_S):
        """Casualty flow: the eyes from NOW until until() - the window's end as time.monotonic(), or None while it is not
        known yet - kept open at least min_s and at most max_s, or until its target frames with a face are in
        (ocular/config.yaml). Reported on its own line when it ends; ocular_result(final=True) at the verdict.
        <dir>/<label>/. No eye classifier: nothing."""
        if self.eyes is None:
            return
        if self._oc is None:
            self.ocular_casualty()
        try:
            from ocular.watch import OcularWatch
            t0 = time.monotonic()
            t_max = t0 + float(max_s)

            def phase():
                end = until()
                end = t_max if end is None else min(max(end, t0 + float(min_s)), t_max)
                return "open" if time.monotonic() < end else "over"
            with self._oc_lock:
                oc = self._oc
                k = len(oc["angles"]) + 1
                w = OcularWatch(self.eyes, self.eyes_cfg, log=lambda m: print(m, flush=True))
                w.start(self.src, None, oc["dir"] / label.replace(" ", "_"), windows=[(label, phase)], t0=t0,
                        video_name="window.mp4")
                oc["angles"].append((k, w, t_max))
                oc.setdefault("labels", {})[k] = label
            threading.Thread(target=self._ocular_angle_done, args=(oc, k, w, max_s), daemon=True,
                             name=f"ocular-window{k}").start()
        except Exception as e:                   # ocular never stops the casualty
            print(f"[ocular] !! {label}: not read: {e!r}", flush=True)

    def _ocular_angle_done(self, oc, k, w, seconds):
        """Angle k's eyes are reported AS SOON AS its window is over (or its target frames are in) - not at the
        casualty's verdict, which comes after the audio + motor tasks (the line was 2 min late)."""
        w.wait(float(seconds) + 2.0)
        if self._oc is oc:                       # still this casualty's
            self._ocular_angle_result(oc, k, w)

    def _ocular_angle_result(self, oc, k, w):
        """Angle k's own result (its watch's vote: <dir>/angle<k>/ocular.json), once: the first call also prints
        its line and records its model times (TIMINGS), at the time they are known."""
        with self._oc_lock:
            done = oc.setdefault("results", {})
            if k in done:
                return done[k]
            try:
                r = w.result()
            except Exception as e:
                r = dict(ocular_alertness="NOT_TESTABLE", decision="NON-TESTABLE", reason=f"ocular failed: {e!r}",
                         frames_classified=0, frames_with_face=0, ms_per_frame=0)
            done[k] = r
            oc["reported"].add(k)
        print(f"[ocular] {oc.get('labels', {}).get(k, f'angle {k}')}: "
              f"{str(r.get('decision') or '-').replace('NON-TESTABLE', 'NOT TESTABLE')}  ·  "
              f"{r.get('frames_classified', 0)} frame(s) read, {r.get('frames_with_face', 0)} with a face, "
              f"{r.get('ms_per_frame', 0)} ms each", flush=True)
        fr = list(getattr(w, "frames", []))
        timings.add_many("trauma", "ocular (per frame)", [f.get("ms", 0) / 1000 for f in fr],
                         note=oc.get("labels", {}).get(k, f"angle {k}"))
        timings.add_many("trauma", "ocular (per frame)",
                         [f["info"]["det_ms"] / 1000 for f in fr if f.get("info", {}).get("det_ms") is not None],
                         model="SCRFD det_10g (face, CPU)")
        timings.add_many("trauma", "ocular (per frame)",
                         [f["info"]["cls_ms"] / 1000 for f in fr if f.get("info", {}).get("cls_ms") is not None],
                         model="ResNet-18 + DeiT-Tiny (eyes)")
        return r

    def ocular_result(self, final=False):
        """The open casualty's eyes over EVERY angle read so far (waits for their windows to end) -> {"ocular_alertness":
        OPEN | CLOSED | NOT_TESTABLE, ...}, printed as "[ocular] Ocular: ..." and saved as <dir>/ocular.json;
        None without the ocular task. final=True: the last angle is in - the casualty is closed."""
        oc = self._oc
        if oc is None or not oc["angles"]:
            return None
        from ocular.eyes import LABELS, alertness, vote
        cfg = self.eyes_cfg
        angles = []
        for k, w, t_end in list(oc["angles"]):
            w.wait(max(0.0, t_end - time.monotonic()) + 2.0)   # the clip window first (the frame in flight)
            r = self._ocular_angle_result(oc, k, w)            # (reported already when its window ended)
            angles.append(dict(angle=k, window=oc.get("labels", {}).get(k),
                               **{x: r.get(x) for x in ("decision", "frames_classified", "frames_with_face",
                                                        "ms_per_frame", "reason", "video", "error", "window_s")}))
        preds = [f["label"] for _, w, _ in oc["angles"] for f in getattr(w, "frames", []) if f["label"] is not None]
        n_min = int(cfg["min_valid_frames"])
        span = ("angle 1" if len(angles) == 1 else f"angles 1-{len(angles)}") if not oc.get("labels") else \
            ", ".join(oc["labels"].get(a["angle"], f"angle {a['angle']}") for a in angles)
        if len(preds) < n_min:
            decision = "NON-TESTABLE"
            reason = f"only {len(preds)} frame(s) with a face over {span} (< min_valid_frames {n_min})"
        else:
            decision = vote(preds, cfg["threshold"])
            reason = f"eye_classifier vote over {len(preds)} frames with a face ({span})"
        n = max(len(preds), 1)
        pct = {f"{LABELS[i]}_pct": round(100 * preds.count(i) / n, 1) for i in range(3)}
        # what happened to the frames, for the console: no face / a face outside the eye model's size gate (it is
        # then not classified: non-testable) / classified by the eye model
        fr = [f for _, w, _ in oc["angles"] for f in getattr(w, "frames", [])]
        lo, hi = int(cfg["min_area"]), int(cfg["max_area"])
        gate = [(f.get("info") or {}).get("area") for f in fr
                if f["label"] is not None and (f.get("info") or {}).get("crop") == "area gate"]
        small = [a for a in gate if a is not None and a < lo]
        big = [a for a in gate if a is not None and a > hi]
        model = [f["label"] for f in fr if f["label"] is not None and (f.get("info") or {}).get("crop") != "area gate"]
        nm = max(len(model), 1)
        parts = [f"{len(fr)} frame(s) read"]
        if any(f["label"] is None for f in fr):
            parts.append(f"{sum(f['label'] is None for f in fr)} no face")
        if small:
            parts.append(f"{len(small)} face(s) too small for the eye model ({min(small)}-{max(small)} px2, needs {lo}+)")
        if big:
            parts.append(f"{len(big)} face(s) too big ({min(big)}-{max(big)} px2, max {hi})")
        parts.append(f"{len(model)} classified" + (f": {round(100 * model.count(1) / nm)}% open, "
                                                    f"{round(100 * model.count(0) / nm)}% closed, "
                                                    f"{round(100 * model.count(2) / nm)}% unsure" if model else ""))
        # when the eyes were seen (the ICD report's time_ago, 2026-10-22): the last frame with a face, else the last
        # frame read, else now - on the wall clock
        seen = [w.t0 + f["t"] for _, w, _ in oc["angles"] for f in getattr(w, "frames", []) if f["label"] is not None] \
            or [w.t0 + f["t"] for _, w, _ in oc["angles"] for f in getattr(w, "frames", [])]
        observed_at = round(time.time() - (time.monotonic() - max(seen)), 3) if seen else round(time.time(), 3)
        res = dict(ocular_alertness=alertness(decision), decision=decision, reason=reason, angles=angles,
                   frames_read=len(fr), frames_with_face=len(preds), faces_too_small=len(small), faces_too_big=len(big),
                   classified=len(model), final=final, observed_at=observed_at, **pct)
        try:
            (oc["dir"] / "ocular.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
        except OSError as e:
            print(f"[ocular] !! {oc['dir']}/ocular.json: {e}", flush=True)
        print(f"[ocular] Ocular: {res['ocular_alertness']}  ·  {len(preds)} of {len(fr)} frame(s) with a face",
              flush=True)
        print(f"[ocular] details: {span}: {', '.join(parts)}", flush=True)      # the debug log (not on the console)
        if final:
            self.ocular_close()
        return res

    def ocular_close(self):
        """The open ocular casualty ends (its watches stopped; nothing more is reported)."""
        with self._oc_lock:
            oc, self._oc = self._oc, None
        for _, w, _ in (oc or {}).get("angles", []):
            try:
                w.stop()
            except Exception:
                pass

    def status(self):
        return self.ctl.status() if self.ctl else {"loading": True}

    def shutdown(self, close_source=True):
        """Close the open run, finish the queued segments; the HTTP server keeps serving."""
        oc = self._oc
        if oc is not None and any(k not in oc["reported"] for k, _, _ in oc["angles"]):
            self.ocular_result(final=True)                    # a casualty cut short: its eyes, with the new angle
        else:
            self.ocular_close()                               # nothing new since the last "Ocular:" line
        self.close_casualty("shutdown")
        self.ctl.shutdown()
        if close_source:
            self.src.close()


def parse_args(argv=None):
    """The same command-line flags as frame_extractor.py (launch.sh works unchanged);
    every default is the hyperparameter at the top of this file."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("camera")
    g.add_argument("--source", choices=["fcb", "ros", "v4l2", "file"], default=SOURCE)
    g.add_argument("--fallback-source", choices=["", "fcb", "ros", "v4l2", "file"],
                   default=FALLBACK_SOURCE, help="used when --source fails ('' = none)")
    g.add_argument("--fcbros", action="store_true",
                   help="frames from the ROS driver ~/fcb_orin_ros (its topic --image-topic; the driver must be "
                        "running: fcb_jazzy / fcb_ros.sh) instead of fcbbbb; = --source ros --fallback-source ''")
    g.add_argument("--fcb-driver", choices=["fcbbbb", "manipulator", "non-ros"], default=FCB_DRIVER,
                   help="--source fcb: which non-ROS FCB driver package opens the camera")
    g.add_argument("--image-topic", default=IMAGE_TOPIC,
                   help="--source ros: .../compressed = sensor_msgs/CompressedImage, else sensor_msgs/Image")
    g.add_argument("--device", default=DEVICE,
                   help="fcb/v4l2: /dev/videoN (fcb: default autodetect); file: a video path")
    g.add_argument("--width", type=int, default=WIDTH)
    g.add_argument("--height", type=int, default=HEIGHT)
    g.add_argument("--fps", type=float, default=FPS)
    g.add_argument("--flip", action="store_true", default=FLIP,
                   help="turn every camera frame 180 deg (the camera is mounted upside down)")
    g = ap.add_argument_group("triggers")
    g.add_argument("--trigger", choices=["timer", "http", "ros", "mavros"], default=TRIGGER)
    g.add_argument("--trigger-topic", default=TRIGGER_TOPIC)
    g.add_argument("--window-sec", type=float, default=WINDOW_SEC, help="timer: seconds per segment")
    g.add_argument("--timer-segments", type=int, default=TIMER_SEGMENTS, help="timer: segments per run")
    g.add_argument("--timer-runs", type=int, default=TIMER_RUNS, help="timer: stop after N runs (0 = never)")
    g.add_argument("--timer-gap", type=float, default=TIMER_GAP)
    g.add_argument("--mavros-state-topic", default=MAVROS_STATE_TOPIC)
    g.add_argument("--assess-mode", "--guided-mode", dest="assess_mode", default=ASSESS_MODE,
                   help=f"the vehicle mode that records an angle (default {ASSESS_MODE}; --guided-mode = the old name)")
    g.add_argument("--manual-mode", default=MANUAL_MODE)
    g.add_argument("--clip-sec", type=float, default=CLIP_SEC,
                   help="seconds of camera recorded per angle (one segment -> the gallery)")
    g.add_argument("--clip-every", type=float, default=CLIP_EVERY,
                   help="an angle's clip keeps one frame every S seconds (2.5: 4 frames in 10 s); "
                        "the ocular task is not affected")
    g.add_argument("--angles", dest="trauma_angles", type=int, default=TRAUMA_ANGLES,
                   help="angles per casualty; after the last one the run closes (-> the DGX inference)")
    g = ap.add_argument_group("selection (defaults = the Spark galleries)")
    g.add_argument("--frames-per-segment", type=int, default=FRAMES_PER_SEGMENT, help="K crops sent per segment")
    g.add_argument("--per-side", type=int, default=PER_SIDE, help="max crops per side within a segment")
    g.add_argument("--seg-scan", type=int, default=SEG_SCAN,
                   help="candidate frames per segment through the person finder + Sapiens2; bounds the time")
    g.add_argument("--buffer-fps", type=float, default=BUFFER_FPS)
    g.add_argument("--buffer-dedup", type=float, default=BUFFER_DEDUP)
    g.add_argument("--buffer-max", type=int, default=BUFFER_MAX)
    g.add_argument("--run-dedup", type=float, default=RUN_DEDUP,
                   help="skip candidates like a crop already sent this run (0 = off)")
    g.add_argument("--gallery-dedup", type=float, default=GALLERY_DEDUP)
    g.add_argument("--quota-rel", type=float, default=QUOTA_REL)
    g.add_argument("--blur-rel", type=float, default=BLUR_REL)
    g.add_argument("--min-sharpness", type=float, default=MIN_SHARPNESS)
    g.add_argument("--shadow-min", type=float, default=SHADOW_MIN,
                   help="segmented body must span this share of the crop (else off-body)")
    g = ap.add_argument_group("models")
    g.add_argument("--yoloe", dest="person", action="store_const", const="yoloe", default=PERSON,
                   help="find the person with YOLOE (+ Sapiens2 regions on its crop) instead of "
                        "with Sapiens2 alone (the default)")
    g.add_argument("--sapiens-person-conf", type=float, default=SAPIENS_PERSON_CONF,
                   help="default person finder: body pixels at this Sapiens2 confidence")
    g.add_argument("--sapiens-person-min-area", type=float, default=SAPIENS_PERSON_MIN_AREA,
                   help="default person finder: smallest body as a share of the frame")
    g.add_argument("--sapiens-person-scale", type=float, default=SAPIENS_PERSON_SCALE,
                   help="default person finder: canvas size of its pass (0.75 = 768x576, 1 = 1024x768)")
    g.add_argument("--yoloe-weights", default=YOLOE_WEIGHTS)
    g.add_argument("--person-conf", type=float, default=PERSON_CONF)
    g.add_argument("--yolo-device", default=YOLO_DEVICE)
    g.add_argument("--sapiens-model", default=SAPIENS_MODEL,
                   help="FP4 folder (default) or the bf16 one, weights/sapiens2_regions_all_bf16")
    g.add_argument("--no-sapiens", action="store_true", default=not SAPIENS,
                   help="select without Sapiens2")
    g.add_argument("--sapiens-rotate", choices=["auto", "none"], default=SAPIENS_ROTATE,
                   help="none: 1 pass per crop (~2x faster); auto: landscape crops tried at +/-90")
    g.add_argument("--sapiens-min-conf", type=float, default=SAPIENS_MIN_CONF)
    g.add_argument("--sapiens-min-region", type=float, default=SAPIENS_MIN_REGION)
    g = ap.add_argument_group("serving")
    g.add_argument("--out-root", default=OUT_ROOT)
    g.add_argument("--archive-root", default=ARCHIVE_ROOT,
                   help="copy of every crop sent, per segment ('' = off)")
    g.add_argument("--host", default=HOST)
    g.add_argument("--port", "--stream-port", dest="port", type=int, default=PORT,
                   help=f"the stream: the DGX pulls the casualty frames here (default {PORT})")
    g.add_argument("--ip", default=None,
                   help="the DGX's IPv4 (the DGX gets this NX's: run_vlm --ip <it>). REQUIRED: every mode serves the "
                        "DGX - never guessed")
    g.add_argument("--iris-port", dest="vlm_port", type=int, default=VLM_PORT,
                   help=f"the DGX's JSON (its verdicts / ICD bodies) comes here (default {VLM_PORT})")
    g = ap.add_argument_group("feed (new in Trauma_Thread)")
    g.add_argument("--skip-ocular", action="store_true", default=not OCULAR,
                   help="no ocular task (eyes open / closed on every angle's clip; ocular/): its models not loaded")
    g.add_argument("--skip-gallery", action="store_true", default=SKIP_GALLERY,
                   help="no gallery selection (no person / region models): every segment (~4 s) publishes its "
                        "latest RAW camera frame, in the same wire format")
    g.add_argument("--save-feed", action=argparse.BooleanOptionalAction, default=SAVE_FEED,
                   help="every buffered frame -> <segment>/feed/*.jpg (--no-save-feed = off)")
    g.add_argument("--feed-quality", type=int, default=FEED_QUALITY)
    g = ap.add_argument_group("test")
    g.add_argument("--test", action="store_true",
                   help="run the trauma task now: every angle's clip back to back (--angles x --clip-sec), the "
                        "run closes (DGX inference), then keep serving")
    g.add_argument("--bypass", action="store_true",
                   help="do the task NOW: angle 1's clip now, then H in the terminal (or the RC: HOLD) for "
                        "each next angle; after --angles the run closes. Q / Ctrl-C closes it early, keeps serving")
    g.add_argument("--manual", dest="manual_capture", action="store_true", default=MANUAL_CAPTURE,
                   help="frames captured BY HAND: Enter (or the Capture button on http://<ip>:PORT/manual) "
                        "takes the newest frame -> YOLOE person crop -> one segment for the DGX (Sapiens2 + "
                        "the injury model run there); n + Enter / 'Next casualty' closes the casualty. "
                        "Any RC flight-mode change captures too. No Sapiens2 on the NX")
    g.add_argument("--manual-frames", type=int, default=MANUAL_FRAMES,
                   help="--manual: frames per capture, spread over --manual-span (1 = the press only)")
    g.add_argument("--manual-span", type=float, default=MANUAL_SPAN,
                   help="--manual: seconds from a capture's first frame to its last")
    g.add_argument("--manual-rc", action=argparse.BooleanOptionalAction, default=MANUAL_RC,
                   help="--manual: every flight-mode change on --mavros-state-topic (the RC mode switch) is a "
                        "capture too (--no-manual-rc = keys / web button only)")
    g.add_argument("--smoke", action="store_true",
                   help="no camera / models / ROS: publish ONCE a closed run with one segment of MAGENTA "
                        "crops in the real wire format (+ magenta.jpg), then serve, so the DGX pull can be tested")
    g.add_argument("--preload", action="store_true",
                   help="only load the models of these flags (./rover.sh load: into the warm process), then return")
    g.add_argument("--smoke_ros", "--smoke-ros", dest="smoke_ros", action="store_true",
                   help="no camera / models; the REAL /mavros/state (or H): every HOLD = one angle of magenta "
                        "crops; after --angles the run closes (the RC-mode integration check)")
    g.add_argument("--smoke-camfeed", "--camfeed", dest="camfeed", action="store_true",
                   help="open the camera, take ONE frame, close it, serve it at http://<ip>:PORT/camfeed.jpg")
    a = vars(ap.parse_args(argv))
    a["sapiens"] = not a.pop("no_sapiens")
    a["ocular"] = not a.pop("skip_ocular")
    if a.pop("fcbros"):                         # the ROS driver fcb_orin_ros instead of fcbbbb
        a["source"], a["fallback_source"] = "ros", ""
    return default_config(**a)


MAGENTA = (255, 0, 255)


def run_smoke(cfg):
    """--smoke: the HTTP side only. No camera, no models, no ROS. Publishes ONCE, with the real
    RunStore / publish_segment: a closed run with one segment of FRAMES_PER_SEGMENT magenta crops
    (+ magenta.jpg), so the DGX pulls it like real crops. Then only serves; Ctrl-C exits."""
    import signal
    from PIL import Image
    check_port(cfg.host, cfg.port)
    root = Path(SMOKE_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    w, h = 768, 1024                                   # a portrait "crop"
    Image.new("RGB", (w, h), MAGENTA).save(root / "magenta.jpg", quality=95)
    store = RunStore(root)
    rid = time.strftime("run-%Y%m%d-%H%M%S") + "-smoke"
    sid = f"{rid}_s01"
    store.open_run(rid, "smoke")
    store.add_segment(rid, {"id": sid, "idx": 1, "status": "selecting", "t_start": time.time(),
                            "t_stop": time.time(), "n_crops": 0})
    crop = Image.new("RGB", (w, h), MAGENTA)
    chosen = [(100 + k, 0.0, [0.0, 0.0, float(w), float(h)], crop, None, None, None)
              for k in range(cfg.frames_per_segment)]
    stats = {"n_scanned": 0, "n_person": 0, "n_run_dup": 0, "n_offbody": 0, "n_nobody": 0, "smoke": True}
    publish_segment(root, rid, SimpleNamespace(seg_id=sid, idx=1), chosen, stats)
    store.update_segment(rid, sid, status="done", n_crops=len(chosen), **stats)
    store.set_state(rid, "closing")
    store.set_state(rid, "closed")
    Handler.root, Handler.ctl, Handler.accept_triggers = str(root), None, False
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    import warm_cache
    warm_cache.track(httpd, lambda h: (h.shutdown(), h.server_close()))   # warm: port freed after the run
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[smoke] DGX link  ·  {cfg.ip}" if cfg.ip else f"[smoke] No DGX (no --ip)", flush=True)   # --ip: the DGX's (checked in _main)
    ip = "<this NX>"                             # (this NX's own address is not printed / guessed)
    print(f"[smoke] serving on http://{ip}:{cfg.port}  (no camera, no models, no ROS)\n"
          f"[smoke]   magenta image : http://{ip}:{cfg.port}/magenta.jpg\n"
          f"[smoke]   runs (DGX)    : http://{ip}:{cfg.port}/runs   run {rid} (closed, 1 segment, "
          f"{len(chosen)} magenta crop(s), published ONCE)\n"
          f"[smoke]   DGX viewer    : {VIEWER_CMD.format(ip=ip, port=cfg.port)}\n"
          f"[smoke]   Ctrl-C to exit.  Files: {root}", flush=True)

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()
        print("\n[smoke] exit.", flush=True)


def run_camfeed(cfg):
    """--camfeed: ONE camera frame -> <SMOKE_ROOT>/camfeed.jpg, served on http://<ip>:PORT/camfeed.jpg,
    and as a closed run with one segment / one crop on /runs (the wire format the DGX pulls).
    The camera (cfg.source, same switch as the real runs) is closed right after the frame, so it
    is free again. No models. Ctrl-C exits."""
    import queue as _q
    import signal
    import cv2
    check_port(cfg.host, cfg.port)
    src = open_camera(cfg, required=True, tag="camfeed")          # waits for the first frame
    q = src.subscribe(qsize=1)
    try:
        bgr = q.get(timeout=15.0)
    except _q.Empty:
        raise SetupError(f"camera {getattr(src, 'name', cfg.source)} opened but sent no frame in 15 s",
                         "is the camera powered / is another program holding it?")
    finally:
        src.unsubscribe(q)
        close_media()                          # the camera video: finalised
        src.close()
    root = Path(SMOKE_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cv2.imwrite(str(root / "camfeed.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(root / f"camfeed_{stamp}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    save_frames([bgr], "camfeed", stamp, 95)                       # <run>/images/camfeed/
    # the same frame in the real wire format: a closed run with one segment holding the whole
    # frame as its one "crop" (/runs -> <seg>/gallery_manifest.jsonl -> <seg>/<run>/<crop>.jpg)
    from PIL import Image
    h, w = bgr.shape[:2]
    store = RunStore(root)
    rid = f"run-{stamp}-camfeed"
    sid = f"{rid}_s01"
    store.open_run(rid, "camfeed")
    store.add_segment(rid, {"id": sid, "idx": 1, "status": "selecting", "t_start": time.time(),
                            "t_stop": time.time(), "n_crops": 0})
    chosen = [(0, 0.0, [0.0, 0.0, float(w), float(h)], Image.fromarray(bgr[:, :, ::-1]), None, None, None)]
    stats = {"n_scanned": 1, "n_person": 0, "camfeed": True}
    publish_segment(root, rid, SimpleNamespace(seg_id=sid, idx=1), chosen, stats)
    store.update_segment(rid, sid, status="done", n_crops=1, **stats)
    store.set_state(rid, "closing")
    store.set_state(rid, "closed")
    Handler.root, Handler.ctl, Handler.accept_triggers = str(root), None, False
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    import warm_cache
    warm_cache.track(httpd, lambda h: (h.shutdown(), h.server_close()))   # warm: port freed after the run
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[camfeed] DGX link  ·  {cfg.ip}" if cfg.ip else f"[camfeed] No DGX (no --ip)", flush=True)   # --ip: the DGX's (checked in _main)
    ip = "<this NX>"                             # (this NX's own address is not printed / guessed)
    print(f"[camfeed] ONE frame {w}x{h} from {getattr(src, 'kind', cfg.source)} "
          f"{getattr(src, 'name', '')} (camera closed again)\n"
          f"[camfeed]   http://{ip}:{cfg.port}/camfeed.jpg\n"
          f"[camfeed]   runs (DGX): http://{ip}:{cfg.port}/runs   run {rid} (1 segment, 1 crop)\n"
          f"[camfeed]   DGX viewer: {VIEWER_CMD.format(ip=ip, port=cfg.port)}\n"
          f"[camfeed]   saved: {root / ('camfeed_' + stamp + '.jpg')}   Ctrl-C to exit.", flush=True)

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()
        print("\n[camfeed] exit.", flush=True)


def run_smoke_ros(cfg):
    """--smoke_ros: the angle side of the integration check with the REAL mode switch. No camera, no
    models. /mavros/state HOLD (or H in the terminal) -> one angle: a segment of FRAMES_PER_SEGMENT
    magenta crops (real RunStore / publish_segment); after TRAUMA_ANGLES the run closes (the DGX's cue
    for the trauma inference). Only mode CHANGES count; the rover is never commanded. Ctrl-C / Q closes
    an open run, again exits."""
    import signal
    from PIL import Image
    from rc import ModeBus, TerminalRC
    require_ros()
    require_mavros_msgs()
    check_port(cfg.host, cfg.port)
    root = Path(SMOKE_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    w, h = 768, 1024
    Image.new("RGB", (w, h), MAGENTA).save(root / "magenta.jpg", quality=95)
    store = RunStore(root)
    Handler.root, Handler.ctl, Handler.accept_triggers = str(root), None, False
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    import warm_cache
    warm_cache.track(httpd, lambda h: (h.shutdown(), h.server_close()))   # warm: port freed after the run
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[smoke_ros] DGX link  ·  {cfg.ip}" if cfg.ip else f"[smoke_ros] No DGX (no --ip)", flush=True)   # --ip: the DGX's (checked in _main)
    ip = "<this NX>"                             # (this NX's own address is not printed / guessed)
    lock = threading.Lock()
    run = {"rid": None, "n": 0, "t0": 0.0}
    crop = Image.new("RGB", (w, h), MAGENTA)

    def close_run(why):
        if run["rid"] is None:
            return
        store.set_state(run["rid"], "closing")
        store.set_state(run["rid"], "closed")
        print(f"[smoke_ros] <<< run {run['rid']} CLOSED ({why}, {run['n']} angle(s)) -> the DGX "
              f"runs the trauma inference", flush=True)
        run["rid"] = None

    def on_mode(new, old, source):
        print(f"[mode] {old} -> {new} ({source})", flush=True)
        if new != cfg.assess_mode:
            return
        with lock:
            if run["rid"] is None:
                rid = time.strftime("run-%Y%m%d-%H%M%S") + "-smoke_ros"
                store.open_run(rid, "smoke_ros")
                run.update(rid=rid, n=0, t0=time.time())
                print(f"[smoke_ros] >>> {cfg.assess_mode}: casualty run {rid} open", flush=True)
            run["n"] += 1
            rid, n = run["rid"], run["n"]
            sid = f"{rid}_s{n:02d}"
            store.add_segment(rid, {"id": sid, "idx": n, "status": "selecting", "t_start": time.time(),
                                    "t_stop": time.time(), "n_crops": 0})
            chosen = [(n * 100 + k, time.time() - run["t0"], [0.0, 0.0, float(w), float(h)], crop,
                       None, None, None) for k in range(cfg.frames_per_segment)]
            stats = {"n_scanned": 0, "n_person": 0, "n_run_dup": 0, "n_offbody": 0, "n_nobody": 0,
                     "smoke": True}
            publish_segment(root, rid, SimpleNamespace(seg_id=sid, idx=n), chosen, stats)
            store.update_segment(rid, sid, status="done", n_crops=len(chosen), **stats)
            print(f"[smoke_ros]     angle {n}: {sid}, {len(chosen)} magenta crop(s) published", flush=True)
            if n >= cfg.trauma_angles:
                close_run(f"{n} angle(s)")

    bus = ModeBus(on_mode, start=cfg.manual_mode)
    node = _ros_node(None, cfg)
    subscribe_mode(node, cfg.mavros_state_topic, bus.vehicle, on_start=bus.vehicle_start)
    keys = TerminalRC(bus)
    keys.start()
    print(f"[smoke_ros] serving on http://{ip}:{cfg.port}  (no camera, no models; mode from "
          f"{cfg.mavros_state_topic} and the terminal)\n"
          f"[smoke_ros]   {cfg.assess_mode} (RC switch or H) -> one angle of magenta crops; after "
          f"{cfg.trauma_angles} the run closes.\n"
          f"[smoke_ros]   DGX viewer: {VIEWER_CMD.format(ip=ip, port=cfg.port)}\n"
          f"[smoke_ros]   Q / Ctrl-C closes an open run, again exits.  Files: {root}", flush=True)

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        with lock:
            close_run("Ctrl-C")
        print("[smoke_ros] still serving - Ctrl-C again to exit.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        keys.stop()
        httpd.shutdown()
        print("\n[smoke_ros] exit.", flush=True)


def _terminal_rc(driver):
    """The terminal as the RC (rc.py): H = HOLD (an angle), G = GUIDED, M = MANUAL, Q = quit (= Ctrl-C)."""
    from rc import ModeBus, TerminalRC
    keys = TerminalRC(ModeBus(driver.on_mode, start=driver.trauma.cfg.manual_mode))
    keys.start()
    from rc import KEYS_LINE
    print(f"[rc] terminal: {KEYS_LINE}", flush=True)
    return keys


def _ros_node(src, cfg):
    """The camera source's node when it has one, else a new node spun on its own thread."""
    if getattr(src, "node", None) is not None:      # a ROS camera source has its own node
        return src.node
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("frame_extractor_trigger")
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)

    def _spin():
        try:
            ex.spin()
        except (rclpy.executors.ExternalShutdownException, KeyboardInterrupt):
            pass                                    # Ctrl-C: rclpy's own handler shut ROS down
    threading.Thread(target=_spin, daemon=True).start()
    return node


def main():
    import sys
    try:
        _main()
    except SetupError as e:
        sys.exit(report("extract", e))
    except KeyboardInterrupt:                  # Ctrl-C while starting / loading the models
        print("\n[extract] stopped (Ctrl-C)", flush=True)
        close_media()
        hard_exit(130)


def _main():
    import signal
    from checks import check_python
    cfg = parse_args()
    if not cfg.preload:                        # every mode serves the DGX: --ip, before anything starts
        cfg.ip = check_ip(cfg.ip, "Trauma_Thread serves it")
    if cfg.smoke:                              # HTTP only: no camera, models, ROS, python check
        return run_smoke(cfg)
    if cfg.smoke_ros:                          # the real mode switch, magenta crops: no camera / models
        return run_smoke_ros(cfg)
    if cfg.camfeed:                            # one camera frame on HTTP: no models
        return run_camfeed(cfg)
    check_python("extract")
    if cfg.manual_capture:                     # frames by hand (+ RC mode changes); YOLOE person box only,
        cfg.trigger = "none"                   # the DGX segments the crop (Sapiens2 not loaded here)
        cfg.person, cfg.sapiens, cfg.skip_gallery = "yoloe", False, False
        cfg.bypass = cfg.test = False
    if cfg.bypass or cfg.test:                 # no trigger of any kind: no ROS, no HTTP triggers
        cfg.trigger = "none"
    if cfg.trigger == "mavros":
        require_mavros_msgs()
    elif cfg.trigger == "ros":
        require_ros()
    import loader                              # the models of this run, listed before anything loads
    loader.announce(loader.plan(trauma=cfg))
    if cfg.preload:                            # ./rover.sh load: the models only
        load_gallery_models(cfg)
        load_ocular(cfg)
        print("[loader] Done", flush=True)
        return
    trauma = TraumaThread(cfg).start()
    ctl, src, ip = trauma.ctl, trauma.src, "<this NX>"     # (its own address is not printed / guessed)

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    stop_evt = threading.Event()
    manual = rc_keys = None
    if cfg.manual_capture:
        manual = Handler.manual = ManualCapture(trauma, frames=cfg.manual_frames, span=cfg.manual_span)
        manual.keys()
        print(f"[extract] --manual: Enter = CAPTURE ({manual.frames} frame(s) over {manual.span:g}s -> "
              f"YOLOE person crops -> DGX)  ·  n + Enter = next casualty (closes this one -> DGX verdict)  ·  "
              f"q + Enter / Ctrl-C = stop", flush=True)
        if cfg.manual_rc and manual.attach_rc(cfg):
            print(f"[extract] --manual: any RC flight-mode change ({cfg.mavros_state_topic}) = CAPTURE too",
                  flush=True)
        print(f"[extract] --manual: or the web buttons: http://{ip}:{cfg.port}/manual  "
              f"(POST /capture, POST /next)", flush=True)
    elif cfg.bypass:                           # angle 1 now, L (or the RC) for the next ones
        driver = AngleDriver(trauma)
        rc_keys = _terminal_rc(driver)
        print(f"[extract] --bypass: angle 1 NOW ({cfg.clip_sec:g}s), then H for each next angle "
              f"({cfg.trauma_angles} in all); crops on http://{ip}:{cfg.port}/runs. Q / Ctrl-C closes the "
              f"casualty, again exits.", flush=True)
        driver.angle("bypass")
    elif cfg.test:
        print(f"[extract] --test: {cfg.trauma_angles} angle(s) of {cfg.clip_sec:g}s back to back, then "
              f"serving only", flush=True)

        def _test():
            driver = AngleDriver(trauma)
            for _ in range(cfg.trauma_angles):
                if stop_evt.is_set():
                    return
                driver.angle("test", wait=True)
            print(f"[extract] --test done; crops stay on http://{ip}:{cfg.port}/runs. "
                  f"Ctrl-C twice to exit.", flush=True)
        threading.Thread(target=_test, daemon=True).start()
    elif cfg.trigger == "timer":
        threading.Thread(target=timer_source, args=(ctl, cfg, stop_evt), daemon=True).start()
        print(f"[extract] trigger=timer: {cfg.timer_segments} x {cfg.window_sec:g}s segments per "
              f"run, K={cfg.frames_per_segment}", flush=True)
    elif cfg.trigger == "mavros":
        node = _ros_node(src, cfg)
        driver = AngleDriver(trauma)
        rc_keys = _terminal_rc(driver)
        subscribe_mode(node, cfg.mavros_state_topic, rc_keys.bus.vehicle, on_start=rc_keys.bus.vehicle_start)
        print(f"[extract] trigger=mavros: {cfg.assess_mode} (the RC, or H) -> an angle's {cfg.clip_sec:g}s "
              f"clip; after {cfg.trauma_angles} the run closes -> trauma inference ({cfg.mavros_state_topic})",
              flush=True)
    elif cfg.trigger == "ros":
        node = getattr(src, "node", None)
        if node is None:
            import rclpy
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("frame_extractor_trigger")
            ex = rclpy.executors.SingleThreadedExecutor()
            ex.add_node(node)
            threading.Thread(target=ex.spin, daemon=True).start()
        ros_trigger_source(ctl, cfg.trigger_topic, node)
        print(f"[extract] trigger=ros: listening on {cfg.trigger_topic} "
              f"(std_msgs/String 'region start' ...)", flush=True)
    else:
        print(f"[extract] trigger=http: POST http://{ip}:{cfg.port}/trigger "
              f"(rover_trigger.py --server http://{ip}:{cfg.port} region start)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[extract] Ctrl-C: stop capturing, closing the open run ...", flush=True)
    stop_evt.set()
    if rc_keys is not None:
        rc_keys.stop()                         # the terminal back to normal; no more angles
    if manual is not None:
        manual.stop()                          # no captures after Ctrl-C (the open casualty closes below)
    try:
        trauma.shutdown()                      # waits for the queued segments to be selected
    except KeyboardInterrupt:
        print("\n[extract] second Ctrl-C while the last segments were being selected - exit NOW "
              "(segments still queued are not published)", flush=True)
        close_media()
        hard_exit(130)                          # native (GPU) threads still running: no teardown
    try:
        print("[extract] capture stopped; still SERVING for the Spark. Ctrl-C again to exit.",
              flush=True)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[extract] exit.", flush=True)
        close_media()
        hard_exit(0)                            # everything is saved; skip the interpreter teardown


if __name__ == "__main__":
    main()
