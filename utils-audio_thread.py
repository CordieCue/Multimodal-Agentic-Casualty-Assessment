"""Helpers for Audio_Thread.py: the AUDIO (verbal) task and the MOTOR task of one casualty.

The work is the triage_system code, copied unchanged into triage/:
    triage/verbal_gated/     speak prompt -> record (Pico 8-mic array) -> WPE -> direction gate -> GSC -> MVDR
                             -> SepFormer -> MVDR -> high-pass + de-esser -> Whisper base.en LoRA -> LFM2.5-350M
                             triage (the audio team's ~/Audio, 2026-10-21; verbal_runner.Verbal drives it;
                             triage/verbal/ = the old Qwen chain, triage/config.yaml verbal.dir chooses)
    triage/motor/, pose_eval/  YOLO11m-pose posture -> spoken command -> arm raised? -> movement check
Weights: the new audio chain's in triage/verbal_gated/pretrained_models (copied from ~/Audio); the old chain's
are LINKED from folder-audio_thread/pretrained_models (the Gate3-Audio checkout); YOLO11m-pose in
triage/pose_eval/weights.

The only new piece is FeedSource: the motor pipeline wants a camera, and the camera is already held by
our shared source (frame_sources.py: the FCB driver, or the ROS topic). FeedSource hands it frames from
that source, shaped like triage's own ma.source.CameraSource, so the motor code runs unchanged and
nothing opens the camera a second time.

    runner = TriageRunner(src)                 # every model loaded ONCE (verbal + motor)
    cid, cas = runner.new_casualty()
    runner.audio_start(cas)                    # 2 x (speak -> listen 8 s); returns after the 2nd recording
    motor = runner.motor_task(cas, cid)        # meanwhile the takes are processed; 2 x (command -> 5 s to act)
    audio = runner.audio_result()              # the verbal result (first NORMAL take, else the last)
(the old order, --verbal-first). The casualty flow (casualty_flow.py, 2026-10-21) calls the steps itself:
    mf = runner.motor_flow(cas, cid)           # MotorFlow: posture() -> start_round(n) -> movement() -> finish()
    runner.verbal_open(cas)                    # then runner.verbal.take(n) when it is the verbal's turn, close()
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TRIAGE_DIR = HERE / "triage"
AUDIO_MODELS_DIR = HERE / "folder-audio_thread" / "pretrained_models"       # the old (Qwen) chain's weights
GATED_MODELS_DIR = TRIAGE_DIR / "verbal_gated" / "pretrained_models"         # the new chain's (2026-10-21)
NULLING_MODELS_DIR = TRIAGE_DIR / "verbal_nulling" / "pretrained_models"     # the audioNulling chain's (2026-10-23)

# --------------------------------------------------------------------------
# hyperparameters (everything else: triage/config.yaml, or CONFIG_SETS / --set key=value)
# --------------------------------------------------------------------------
VERBAL_RECORD_S = 10            # seconds the casualty has to answer each verbal prompt (a countdown; 8 until 2026-11-04)
VERBAL_ATTEMPTS = 2             # always 2 prompts + recordings; the 1st is processed while the 2nd records
MOTOR_RESPONSE_S = 5.0          # seconds the casualty has to act after each motor prompt (an 'Acting x' countdown)
PROMPT_PLACEHOLDER_S = 5.0      # no speaker: the printed prompt is followed by 'Act in x' for this long
CONFIG_SETS: list = []          # triage/config.yaml overrides, e.g. ["motor.timing.response_s=6"]
RUNS_DIR = Path(os.environ.get("TELEOPS_HOME") or Path.home()) / "triage_runs"
FEED_STALL_S = 5.0              # no camera frame for this long -> the motor step sees the feed end
FEED_BUFFER = 300               # frames kept for the motor inference to catch up (~22 s at 13 fps, ~0.8 GB at 1280)
FACE_KPS = (0, 1, 2, 3, 4)      # the face in YOLO11m-pose's 17 COCO keypoints: nose, left / right eye, left / right ear
FACE_MIN_CONF = 0.5             # a face keypoint counts when YOLO is at least this sure of it
FACE_WAIT_S = 1.0               # longest wait for a camera frame for the face check
PRESENCE_FRAMES = 8             # nobody in view? (2026-10-21) when no face check of this casualty saw a person, the
PRESENCE_MIN = 2                # motor task first looks at PRESENCE_FRAMES frames (~PRESENCE_GAP_S apart): a person in
PRESENCE_GAP_S = 0.2            # fewer than PRESENCE_MIN -> no motor test (NOT_TESTABLE, no prompts to an empty scene)
PRESENCE_KPS = 10               # a frame counts as a person only with a box AND >= PRESENCE_KPS of the 17 keypoints at
PRESENCE_KP_CONF = 0.5          # conf >= PRESENCE_KP_CONF: an EMPTY office chair (2026-10-21) got a box in ~40% of
                                # the frames but never more than 8 such keypoints (0 on the face) - the motor test ran
                                # on it ("Posture: sitting"); a casualty in view had 16 (mean conf 0.91)
# the casualty flow (casualty_flow.py, CASUALTY_FLOW_PLAN.md section 6): the trauma frames for the DGX
FULL_FPS = 5.0                  # full-size camera frames kept per second while posture / a response is watched (the
FULL_MAX = 30                   # motor task's are resized to 1280); at most this many held (~6 MB each at 1080x1920)
TRAUMA_POSTURE_FRAMES = 2       # from the posture window: the frames where the pose model sees the most of the body
TRAUMA_POSTURE_GAP_S = 0.5      # (keypoints with conf >= PRESENCE_KP_CONF), at least this far apart
TRAUMA_OBEYED_FRAMES = 2        # from the held arm (motor obeyed), the same way; not obeyed: none (posture only)
TRAUMA_OBEYED_GAP_S = 0.3
TRAUMA_FEED_DURATION = 10.0     # a later angle (trauma needed: Change -> HOLD, from the HOLD on - never while the
ANGLE_EVERY_S = 0.2             # rover moves): seconds of camera through the pose model (--trauma-feed; 2 s until
                                # 2026-10-23), a frame about every ANGLE_EVERY_S -> the TRAUMA_POSTURE_FRAMES where it
                                # sees the most of the body, cropped to the person
TRAUMA_MAIN_FEED_DURATION = 10.0  # the main angle's feed (2026-10-23, the user): seconds of camera IN THE BACKGROUND from
TRAUMA_MAIN_FEED_FRAMES = 4     # the posture on, while the flow goes on (--trauma-main-feed; 0 = none); its best
MAIN_FEED_EVERY_S = 0.5         # TRAUMA_MAIN_FEED_FRAMES (at least MAIN_FEED_GAP_S apart) go to the DGX - whatever the
MAIN_FEED_GAP_S = 1.5           # answer said (the trauma is the OR of the two). A frame every MAIN_FEED_EVERY_S, kept
                                # as JPEG in RAM until the pick; cut short at the casualty's verdict
MOVEMENT_GRACE_S = 2.0          # no round obeyed: the movement check is judged this long after the last response
                                # window, on the frames it checked by then (CASUALTY_FLOW_PLAN.md rule 4)
MOTOR_PROMPT_TEXT = {           # what the motor prompt WAVs say (printed when there is no speaker)
    "prompt_raise_arm.wav": "Can you hear me? Please raise both hands straight up, toward the sky, and hold them "
                            "there.",              # (2026-10-31, the user: says both hands; ONE hand up = obeyed)
    "prompt_cross_arms.wav": "Can you hear me? Please cross your arms over your chest, and put your hands on "
                             "your shoulders.",
}


def _setup_paths():
    """Make triage/ importable and point its verbal code at the linked audio weights."""
    os.environ.setdefault("PIPELINE_MODELS_DIR", str(AUDIO_MODELS_DIR))   # read by triage/verbal/config.py
    for p in (TRIAGE_DIR / "motor", TRIAGE_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def check_weights(verbal=True, motor=True):
    """-> list of missing weight files (empty = all there) - only of the models this run loads."""
    import loader
    sep = ("sepformer-wham16k-enhancement/masknet.ckpt", "sepformer-wham16k-enhancement/encoder.ckpt",
           "sepformer-wham16k-enhancement/decoder.ckpt", "sepformer-wham16k-enhancement/hyperparams.yaml")
    if not verbal:
        need = []
    elif loader.verbal_dir() == "verbal":            # the old chain (triage/config.yaml verbal.dir): its SepFormer,
        need = ([AUDIO_MODELS_DIR / f for f in sep]   # + since 2026-10-21 the fine-tuned Whisper and LFM2.5 weights
                + [GATED_MODELS_DIR / f for f in (    # of the new chain's folder (no longer Whisper base.en / Qwen)
                    "lfm2.5-350m-triage/model.safetensors", "lfm2.5-350m-triage/config.json",
                    "lfm2.5-350m-triage/tokenizer.json", "lfm2.5-350m-triage/tokenizer_config.json",
                    "lfm2.5-350m-triage/generation_config.json", "lfm2.5-350m-triage/chat_template.jinja",
                    "whisper/base.en-lora-ft.pt")])
    elif loader.verbal_dir() == "verbal_nulling":    # the audioNulling chain (2026-10-23): + the diarizer, small.en LoRA
        need = [NULLING_MODELS_DIR / f for f in sep + (
            "lfm2.5-350m-triage/model.safetensors", "lfm2.5-350m-triage/config.json",
            "lfm2.5-350m-triage/tokenizer.json", "lfm2.5-350m-triage/tokenizer_config.json",
            "lfm2.5-350m-triage/generation_config.json", "lfm2.5-350m-triage/chat_template.jinja",
            "whisper/large-v3-turbo-ft-v15.pt", "yolo11m-pose.pt",
            "nemotron-3-diarization/model.safetensors", "nemotron-3-diarization/config.json")]
        need.append(TRIAGE_DIR / "verbal_nulling" / "pylibs" / "librosa" / "__init__.py")   # (not in the image)
    else:                                            # the new chain (verbal_gated, ~/Audio); Whisper v9ep7 since 2026-10-22
        need = [GATED_MODELS_DIR / f for f in sep + (
            "lfm2.5-350m-triage/model.safetensors", "lfm2.5-350m-triage/config.json",
            "lfm2.5-350m-triage/tokenizer.json", "lfm2.5-350m-triage/tokenizer_config.json",
            "lfm2.5-350m-triage/generation_config.json", "lfm2.5-350m-triage/chat_template.jinja",
            "whisper/base.en-lora-v9ep7_merged.pt")]   # was base.en-lora-ft.pt (the old chain keeps it)
    if motor:
        need.append(TRIAGE_DIR / "pose_eval" / "weights" / "yolo11m-pose.pt")
    return [str(p) for p in need if not p.is_file() or p.stat().st_size == 0]


# --------------------------------------------------------------------------
# the camera for the motor pipeline, fed from our shared source
# --------------------------------------------------------------------------
def _resize(frame, max_side):
    s = max_side / max(frame.shape[:2])
    if s < 1:
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return frame


class FeedSource:
    """triage's ma.source.CameraSource interface (read / now / restart / set_fps / close, live, fps)
    on top of frame_sources. BUFFERED: a grabber thread keeps EVERY frame due on the 1/fps cadence
    (resized) in a queue, and read() hands them out in order - the motor inference may run behind real
    time without losing frames (the prompts go by the clock, ma/pipeline.py _prompt_response_buffered).
    At most FEED_BUFFER frames wait; beyond that new ones are dropped (counted). close() only
    unsubscribes: the camera stays open for the other threads."""
    live = True
    buffered = True
    path = "teleops camera feed"

    def __init__(self, src, fps, max_side=1280):
        import collections
        self.src = src
        self.native_fps = float(getattr(src, "fps", 0) or 30.0)
        self.fps = min(float(fps), self.native_fps)
        self.max_side = max_side
        self.ended, self.duration = False, None
        self.cv = threading.Condition()
        self.buf = collections.deque()
        self.next_due, self.dropped = None, 0
        self.reads = collections.deque(maxlen=64)               # wall time of each read: the inference rate
        self.paused = False
        self.keep_full = False                                   # casualty flow: full-size frames kept (FULL_FPS)
        self.full, self._last_full = collections.OrderedDict(), None   # t -> the camera's own frame
        self._stop = threading.Event()
        self.t0 = time.monotonic()
        self.q = src.subscribe(qsize=2)
        self.th = threading.Thread(target=self._grab, daemon=True)
        self.th.start()

    def _grab(self):
        while not self._stop.is_set():
            try:
                frame = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            t = time.monotonic() - self.t0
            if self.paused:
                continue
            if self.next_due is not None and t < self.next_due - 0.25 / self.fps:
                continue                                         # not due yet (the camera is faster than fps)
            self.next_due = t + 1.0 / self.fps if self.next_due is None or t - self.next_due > 1.0 / self.fps \
                else self.next_due + 1.0 / self.fps
            full, frame = frame, _resize(frame, self.max_side)
            with self.cv:
                if len(self.buf) >= FEED_BUFFER:
                    self.dropped += 1
                    continue
                self.buf.append((t, frame))
                if self.keep_full and (self._last_full is None or t - self._last_full >= 1.0 / FULL_FPS - 1e-3):
                    self._last_full = t
                    self.full[t] = full                          # the same frame, camera size (for the crops)
                    while len(self.full) > FULL_MAX:
                        self.full.popitem(last=False)
                self.cv.notify()

    def now(self, t_last=None):
        return time.monotonic() - self.t0

    def restart(self):
        with self.cv:
            self.t0 = time.monotonic()
            self.buf.clear()
        self.next_due, self.ended = None, False

    def read(self, timeout=FEED_STALL_S):
        """The next buffered frame -> (t, frame), or None if the feed stalls."""
        with self.cv:
            if not self.buf and not self.ended:
                self.cv.wait_for(lambda: self.buf, timeout)
            if self.buf:
                self.reads.append(time.monotonic())
                return self.buf.popleft()
        print(f"[motor] !! camera feed: no frame for {timeout:g}s - motor step ends", flush=True)
        self.ended = True
        return None

    def set_fps(self, fps):
        self.fps = min(fps, self.native_fps)
        return self.fps

    def rate(self):
        """Frames per second the reader (the inference) has taken lately, or None (too few reads)."""
        r = list(self.reads)
        if len(r) < 10 or r[-1] <= r[0]:
            return None
        return (len(r) - 1) / (r[-1] - r[0])

    def pause(self):
        """No more frames are needed (the response is judged): stop buffering."""
        self.paused = True

    def resume(self):
        """Frames again (the casualty flow's next motor round): the buffer starts empty."""
        with self.cv:
            self.buf.clear()
            self.full.clear()
            self._last_full = None
        self.next_due, self.ended, self.paused = None, False, False

    def take_full(self, t):
        """The camera-size frame of the buffered frame at t, if it was kept (keep_full, FULL_FPS), else None. The ones
        up to t are let go (frames are read in order: an older one is never asked for again)."""
        with self.cv:
            while self.full:
                k = next(iter(self.full))
                if k > t:
                    return None
                f = self.full.pop(k)
                if k == t:
                    return f
            return None

    def drop_full(self):
        with self.cv:
            self.full.clear()
            self._last_full = None

    def close(self):
        self._stop.set()
        self.th.join(timeout=1.0)
        self.src.unsubscribe(self.q)


# --------------------------------------------------------------------------
# no speaker: the prompts are printed, with a countdown to the action
# --------------------------------------------------------------------------
def speaker_present():
    """A speaker = the card named by ALSA_CARD (humble.sh sets it to the USB speaker), else any USB
    sound card that can play. Without one, aplay "plays" on card 0 = HDMI and nobody hears it."""
    asound = Path("/proc/asound")
    if not (asound / "cards").exists():
        return True                         # cannot tell: keep playing as before
    card = os.environ.get("ALSA_CARD")
    if card:
        return (asound / card).exists()
    return any((c / "usbid").exists() and any(c.glob("pcm*p")) for c in asound.glob("card[0-9]*"))


def _prompt_setup(verbal, mcfg, speaker):
    """The prompt texts for the console: the motor test's (mcfg <test>.text, printed by ma/pipeline.py with
    its 'Act in x' countdown); without a speaker the verbal prompt is not waited for (only printed)."""
    mcfg["prompt"]["placeholder_s"] = PROMPT_PLACEHOLDER_S
    for test in ("raise_arm", "cross_arms"):
        if test in mcfg:
            mcfg[test].setdefault("text", MOTOR_PROMPT_TEXT.get(Path(str(mcfg[test].get("audio", ""))).name))
    if verbal is not None and not speaker:
        verbal._speak = lambda attempt: None


# --------------------------------------------------------------------------
# the two tasks
# --------------------------------------------------------------------------
def get_models(cfg, mcfg, fps, verbal, motor, sets=(), log=print):
    """-> (motor Models or None, Verbal or None), through warm_cache (kept in the warm process)."""
    import loader
    import warm_cache

    def motor_models():
        with loader.step("motor (YOLO11m-pose)"):
            from ma.pipeline import Models
            return Models(mcfg, fps, log=log)

    def verbal_models():
        with loader.step("audio (" + ", ".join(n for n, _, _ in loader.audio_models()) + ")"):
            from verbal_runner import Verbal
            return Verbal(cfg["verbal"], log=log)
    mm = warm_cache.get(("motor", fps, tuple(sets)), "motor", motor_models) if motor else None
    vb = (warm_cache.get(("audio", Path(cfg["verbal"]["dir"]).name, tuple(sets)), "audio", verbal_models)
          if verbal else None)     # the chain's folder in the key: a switch (verbal.dir) never reuses the other chain
    return mm, vb


def preload(verbal=True, motor=True, sets=(), log=print, face=False):
    """Load (into the warm process) exactly the models a TriageRunner with these flags would use."""
    motor = motor or face                                    # the face check uses the pose model too
    missing = check_weights(verbal, motor)
    if missing:
        raise FileNotFoundError("weights missing or empty:\n  " + "\n  ".join(missing))
    _setup_paths()
    import triage as T
    cfg, mcfg = T.load_cfg(None, list(CONFIG_SETS) + list(sets))
    cfg["verbal"]["record_s"] = VERBAL_RECORD_S
    cfg["verbal"]["attempts"] = VERBAL_ATTEMPTS
    mcfg["timing"]["response_s"] = MOTOR_RESPONSE_S
    return get_models(cfg, mcfg, float(mcfg["processing"]["fps"]), verbal, motor, sets, log)


MOTOR_MODELS = {"pose": "YOLO11m-pose", "hands": "RTMW (hands)", "motion": "motion (keypoints)"}


def _motor_timings(m, session):
    """The motor task -> the run's TIMINGS (timings.py): the whole task, each step (camera time), and every
    model's inference per frame (the Session's ms lists)."""
    try:
        import timings
        timings.add("motor", "whole task", m.get("wall_s"))
        t0 = time.time() - float(m["wall_s"]) if m.get("wall_s") else None   # the task's start (wall clock)
        for step, v in (m.get("timing") or {}).items():           # t_start / t_end: s since the task started
            if isinstance(v, dict) and v.get("t_start") is not None and v.get("t_end") is not None:
                timings.add("motor", f"step: {step.replace('_', ' ')}", v["t_end"] - v["t_start"],
                            at=t0 + v["t_end"] if t0 is not None else None)
        for k, ms in (getattr(session, "ms", None) or {}).items():
            timings.add_many("motor", "models, per frame", [x / 1000 for x in ms if x is not None],
                             model=MOTOR_MODELS.get(k, k))
    except Exception:
        pass


class TriageRunner:
    """Loads the verbal and the motor models once; runs the two tasks for each casualty."""

    def __init__(self, src, speaker=True, sets=(), runs_dir=None, log=print, verbal=True, motor=True, lidar=False,
                 face=False):
        missing = check_weights(verbal, motor or face)
        if missing:
            raise FileNotFoundError("weights missing or empty:\n  " + "\n  ".join(missing))
        _setup_paths()
        import triage as T                                   # triage/triage.py: one settings file
        self.cfg, self.mcfg = T.load_cfg(None, list(CONFIG_SETS) + list(sets))
        self.cfg["verbal"]["record_s"] = VERBAL_RECORD_S
        self.cfg["verbal"]["attempts"] = VERBAL_ATTEMPTS
        self.mcfg["timing"]["response_s"] = MOTOR_RESPONSE_S
        if speaker and not speaker_present():
            log("[triage] !! no speaker connected: prompts are PRINTED")
            speaker = False
        self.speaker = speaker
        if not speaker:
            self.mcfg["prompt"]["player"] = "none"
        self.src, self.log = src, log
        self.runs_dir = Path(runs_dir or RUNS_DIR)
        self.fps = float(self.mcfg["processing"]["fps"])
        t0 = time.time()
        # motor=False (--skip-motor) and no face check: no pose model; verbal=False (--skip-audio): no
        # SepFormer / Whisper / the triage LLM. In the warm process (./rover.sh load) they come from warm_cache: loaded once, kept.
        self.motor_models, self.verbal = get_models(self.cfg, self.mcfg, self.fps, verbal, motor or face, sets, log)
        self.face_on = face and self.motor_models is not None
        _prompt_setup(self.verbal, self.mcfg, speaker)
        log(f"[triage] {' + '.join(x for x, on in (('verbal', verbal), ('motor', motor), ('pose (face)', face and not motor)) if on) or 'no'} "
            f"models ready in {time.time() - t0:.1f}s")
        # sitting support (motor): lidar=True (--lidar) -> the 3D LiDAR decides (ma/lidar_support.py on the live
        # /bf_lidar topics); else every sitting casualty counts as supported (the prompt test runs), as before.
        self.lidar = None
        self.people_seen = []                         # this casualty's face checks: a person in the frame? (motor)
        self.flow_motor = None                        # the casualty flow's MotorFlow of this casualty (the face check)
        sup = self.mcfg["support"]
        if lidar and motor:
            from ma.lidar_support import open_feed
            sup["method"] = "lidar"
            self.lidar = open_feed(sup["lidar"])
            atexit.register(self.lidar.close)   # its ROS thread must be joined before exit, or the C++ runtime aborts
            log(f"[triage] sitting support: LiDAR ({self.lidar.name}); undecided -> {sup['lidar']['fallback']}")
            if self.lidar.wait(sup["lidar"]["wait_s"]):
                log(f"[triage] LiDAR: receiving ({self.lidar.status()['clouds_received']} clouds so far)")
            else:
                log(f"[triage] !! LiDAR: no cloud on {sup['lidar']['cloud_topic']} after {sup['lidar']['wait_s']:g} s"
                    f"{' (' + self.lidar.error + ')' if self.lidar.error else ''} - sitting casualties count as "
                    f"{sup['lidar']['fallback']} until it publishes (fix: ./rover.sh rec starts the LiDAR)")
        elif sup["method"] == "lidar":                    # lidar in config.yaml but no --lidar: nothing feeds it
            sup["method"] = "always_supported"
        # (the ocular task, eyes open / closed, reads the trauma clips: Trauma_Thread.py, not here)

    def new_casualty(self, cid=None):
        self.people_seen = []
        self.flow_motor = None
        cid = cid or f"casualty_{time.strftime('%H%M%S')}"
        cas = self.runs_dir / f"{cid}__{datetime.now():%Y%m%d_%H%M%S}"
        cas.mkdir(parents=True, exist_ok=True)
        return cid, cas

    def audio_start(self, cas, wavs=None):
        """VERBAL_ATTEMPTS x (speak the verbal prompt -> listen VERBAL_RECORD_S from the Pico); each take
        is processed while the next one records. Returns after the LAST recording (speaker + mics free:
        the motor task can go) - the processing goes on; audio_result() waits for it.
        wavs: 8-channel takes used instead of the Pico (test without mic / speaker)."""
        self.verbal.start(Path(cas) / "raw" / "verbal", time.monotonic(), speaker=self.speaker, wavs=wavs,
                          face_fn=self.face_xy if self.face_on else None,
                          frame_fn=self.frame_now if self.src is not None and not wavs else None)
        self.verbal.gate_open.wait()

    def frame_now(self):
        """The newest camera frame (BGR, upright, full size: frame_sources turns it) or None after FACE_WAIT_S: the
        verbal chain's own picture of a take (teleops 2026-10-23, verbal_nulling: it finds the face in it, steers at
        it and saves it marked with the take). Called in its own thread as the take's recording starts."""
        if self.src is None:
            return None
        q = self.src.subscribe(qsize=1)
        try:
            return q.get(timeout=FACE_WAIT_S)
        except queue.Empty:
            return None
        finally:
            self.src.unsubscribe(q)

    def face_xy(self, take=None):
        """YOLO11m-pose (the motor model) on the newest camera frame -> the casualty's FACE as the average pixel
        (x, y) of the face keypoints (nose, eyes, ears) YOLO sees with conf >= FACE_MIN_CONF, on the nearest
        person (the motor task's lock; it resets for its own run), in the camera frame's pixels; None when
        there is no face. Before every audio take (recorded with the take). Printed as 'YOLO detects face as (x, y)' /
        'YOLO does not detect face'."""
        if self.motor_models is None or self.src is None:
            return None
        mf = self.flow_motor
        if mf is not None and mf.busy():              # the casualty flow: a motor round is judging frames right now -
            got = mf.latest_pose()                    # its newest pose IS this check (no 2nd call, no tracker reset)
            if got is not None:
                return self._face_from(got[0], got[1], got[2], take, " (the motor task's frame)")
        q = self.src.subscribe(qsize=1)
        try:
            bgr = q.get(timeout=FACE_WAIT_S)
        except queue.Empty:
            bgr = None
        finally:
            self.src.unsubscribe(q)
        if bgr is None:
            print("[audio] YOLO does not detect face  (no camera frame)", flush=True)
            return None
        h, w = bgr.shape[:2]
        s = min(1.0, float(self.mcfg["processing"]["max_side"]) / max(h, w))   # the motor task's input size
        img = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        # a fresh tracker + nearest-person lock for this one frame (2026-10-21): the pose model only returns the
        # person its lock holds, and the lock kept the LAST casualty's / run's person (a reused model server; the 2nd
        # casualty of a run) -> "no person" although one was in view. The motor task resets it again at its start.
        # The casualty flow: its motor task reset it for THIS casualty already, and may go on with it (no reset).
        if mf is None:
            self.motor_models.pose.reset(self.fps)
        pose = self.motor_models.pose(img)
        self.people_seen.append(self.is_person(pose))        # the motor task skips an empty scene (person_in_view)
        try:                                                 # the run's TIMINGS: audio / face check / model
            import timings
            timings.add("audio", "face check", (pose.get("ms") or 0) / 1000, model="YOLO11m-pose")
        except Exception:
            pass
        return self._face_from(pose, (h, w), s, take)

    def _face_from(self, pose, hw, s, take, note=""):
        """A pose result (on a frame scaled by s from the camera's h x w) -> the face pixel (x, y) in the camera frame,
        or None; printed as the face check."""
        h, w = hw
        idx = list(FACE_KPS)
        seen = pose["conf"][idx] >= FACE_MIN_CONF
        if pose["box"] is None or not seen.any():
            print("[audio] YOLO does not detect face", flush=True)
            print(f"[audio] face check{f' (take {take})' if take else ''}: "
                  f"{'no person' if pose['box'] is None else 'a person, no face keypoint' if self.is_person(pose) else 'no person (a box with too few body keypoints)'} in the {w}x{h} frame{note}",
                  flush=True)
            return None
        x, y = pose["kps"][idx][seen].mean(axis=0) / s
        xy = (int(round(x)), int(round(y)))
        box = [int(round(v / s)) for v in pose["box"]]
        print(f"[audio] YOLO detects face as ({xy[0]}, {xy[1]})", flush=True)
        print(f"[audio] face check{f' (take {take})' if take else ''}: {int(seen.sum())}/{len(idx)} face keypoints, "
              f"person box {box}, {w}x{h} frame{note}", flush=True)
        return xy

    def audio_result(self):
        """Waits for the processing of the takes -> the verbal result (the first NORMAL take, else the last)."""
        self.verbal.done.wait()
        s = self.verbal.summary
        r = s["result"]
        return dict(verbal_alertness=r.get("verbal_alertness"), injury_regions=r.get("injury_regions"),
                    kept_attempt=s.get("kept_attempt"),
                    observed_at=s.get("kept_at"),         # the kept take's recording end (wall clock; ICD time_ago)
                    injury_types=r.get("injury_types"),
                    attempts=[dict(attempt=a["attempt"], verbal_alertness=a["verbal_alertness"],
                                   transcript=a["transcript"], process_s=a["process_s"],
                                   face_xy=a.get("face_xy"))
                              for a in s["attempts"]],
                    error=s["error"], events=s["events"])

    @staticmethod
    def is_person(pose):
        """A pose model result -> a real person (see PRESENCE_KPS), not just a box (a chair got one)."""
        if pose is None or pose.get("box") is None or pose.get("conf") is None:
            return False
        return int((np.nan_to_num(np.asarray(pose["conf"], float)) >= PRESENCE_KP_CONF).sum()) >= PRESENCE_KPS

    def person_in_view(self):
        """Is anybody there for the motor test? -> (bool, why). Yes when a face check of this casualty saw a person;
        else PRESENCE_FRAMES fresh frames through the pose model (its tracker reset for each: one frame each) and a
        person in at least PRESENCE_MIN of them. Without the pose model / camera: yes (the motor task decides)."""
        if any(self.people_seen):
            return True, "the face check saw a person"
        if self.motor_models is None or self.src is None:
            return True, "no way to check"
        q = self.src.subscribe(qsize=1)
        n = hits = 0
        try:
            for _ in range(PRESENCE_FRAMES):
                try:
                    bgr = q.get(timeout=FACE_WAIT_S)
                except queue.Empty:
                    continue
                h, w = bgr.shape[:2]
                s = min(1.0, float(self.mcfg["processing"]["max_side"]) / max(h, w))
                img = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
                self.motor_models.pose.reset(self.fps)
                n += 1
                hits += self.is_person(self.motor_models.pose(img))
                time.sleep(PRESENCE_GAP_S)
        finally:
            self.src.unsubscribe(q)
        if n == 0:
            return True, "no camera frame to check"
        why = f"a person in {hits}/{n} frames" + (", the face check(s) saw nobody" if self.people_seen else "")
        return hits >= PRESENCE_MIN, why

    def snapshot(self, dest, key):
        """IRIS: the next camera frame (the moment a report's sensors start their feed) -> dest[key] = (JPEG, wall), in a
        thread of its own (the caller - e.g. a recording that starts now - never waits). The first one per key stays;
        no camera / no frame within 2 s: nothing (IRIS then stores its 'no camera frame' image)."""
        if self.src is None or key in dest:
            return
        dest[key] = "pending"
        wall = time.time()

        def grab():
            q = self.src.subscribe(qsize=1)
            try:
                bgr = q.get(timeout=2.0)
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    dest[key] = (buf.tobytes(), wall)
            except queue.Empty:
                pass
            finally:
                self.src.unsubscribe(q)
                if dest.get(key) == "pending":
                    dest.pop(key, None)
        threading.Thread(target=grab, name=f"iris-{key}", daemon=True).start()

    def angle_frames(self, seconds=None):
        """The casualty flow's further trauma angle (Change -> HOLD): `seconds` (TRAUMA_FEED_DURATION, --trauma-feed)
        of fresh camera frames through the pose model (its tracker reset for each; the motor task is over, so the model
        is free) -> the TRAUMA_POSTURE_FRAMES frames where it sees the most of the body (MotorFlow._score / _pick, as
        the posture frames), cropped to its person box; nobody in any: the whole frames.
        -> (frames [{bgr, box, wall, kps, full, frame_no}] = Trauma_Thread.add_frames' format, nobody)."""
        seconds = TRAUMA_FEED_DURATION if seconds is None else seconds
        if self.motor_models is None or self.src is None:
            return [], True
        q = self.src.subscribe(qsize=1)
        cands, end = [], time.monotonic() + float(seconds)
        try:
            while time.monotonic() < end:
                try:
                    bgr = q.get(timeout=FACE_WAIT_S)
                except queue.Empty:
                    continue
                wall = time.time()
                h, w = bgr.shape[:2]
                sc = min(1.0, float(self.mcfg["processing"]["max_side"]) / max(h, w))
                img = cv2.resize(bgr, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else bgr
                self.motor_models.pose.reset(self.fps)
                pose = self.motor_models.pose(img) or {}
                box = pose.get("raw_box") if pose.get("raw_box") is not None else pose.get("box")
                conf = np.nan_to_num(np.asarray(pose.get("conf") if pose.get("conf") is not None else [], float))
                good = conf >= PRESENCE_KP_CONF
                cands.append(dict(t=time.monotonic(), frame_no=len(cands) + 1, img=bgr, full=True,
                                  box=[float(v) / sc for v in box] if box is not None else None,
                                  kps=int(good.sum()), conf=round(float(conf[good].mean()), 3) if good.any() else 0.0,
                                  wall=wall, person=self.is_person(pose)))
                time.sleep(ANGLE_EVERY_S)
        finally:
            self.src.unsubscribe(q)
        nobody = not any(c["person"] for c in cands)
        picks = MotorFlow._pick(cands, TRAUMA_POSTURE_FRAMES, TRAUMA_POSTURE_GAP_S)
        return [dict(bgr=c["img"], box=None if nobody else c["box"], wall=c["wall"], kps=c["kps"], full=True,
                     frame_no=c["frame_no"]) for c in picks], nobody

    @property
    def trauma_feed_s(self):
        """A later angle's seconds of camera (TRAUMA_FEED_DURATION, --trauma-feed)."""
        return TRAUMA_FEED_DURATION

    def main_feed(self, latest, send, stop, seconds=None):
        """The casualty flow's main feed (--trauma-main-feed, 2026-10-23, the user): `seconds` (TRAUMA_MAIN_FEED_DURATION)
        of camera IN THE BACKGROUND from the posture on, while the flow goes on - a frame every MAIN_FEED_EVERY_S, kept as
        JPEG in RAM, each scored with the motor task's NEWEST pose result (latest() -> (t, pose, frame shape) or None).
        No model runs here: the pose model is the motor task's, one frame at a time (its tracker and its worker), so the
        main feed borrows its answers - the casualty's box and how much of the body it sees - instead of asking its own.
        Then the TRAUMA_MAIN_FEED_FRAMES best (MotorFlow._pick, at least MAIN_FEED_GAP_S apart), cropped to that box
        (nobody seen: the whole frames) -> send("main feed", frames). stop (an Event): ends it early with what it has
        (the casualty's verdict). -> the number of frames sent."""
        seconds = TRAUMA_MAIN_FEED_DURATION if seconds is None else float(seconds)
        if self.src is None or seconds <= 0:
            return 0
        q = self.src.subscribe(qsize=1)
        cands, end = [], time.monotonic() + seconds
        try:
            while time.monotonic() < end and not stop.is_set():
                try:
                    bgr = q.get(timeout=FACE_WAIT_S)
                except queue.Empty:
                    continue
                wall, box, kps, conf = time.time(), None, 0, 0.0
                got = latest() if latest is not None else None
                if got is not None:
                    _, pose, shape = got
                    pb = pose.get("raw_box") if pose.get("raw_box") is not None else pose.get("box")
                    if pb is not None:
                        sc = bgr.shape[1] / float(shape[1])     # the motor task's frames are resized (max_side)
                        box = [float(v) * sc for v in pb]
                    c = np.nan_to_num(np.asarray(pose.get("conf") if pose.get("conf") is not None else [], float))
                    good = c >= PRESENCE_KP_CONF
                    kps, conf = int(good.sum()), (round(float(c[good].mean()), 3) if good.any() else 0.0)
                ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok:
                    cands.append(dict(t=time.monotonic(), frame_no=len(cands) + 1, jpg=jpg, full=True, box=box,
                                      kps=kps, conf=conf, wall=wall, person=kps >= PRESENCE_KPS))
                stop.wait(MAIN_FEED_EVERY_S)
        finally:
            self.src.unsubscribe(q)
        if not cands:
            print("[motor] !! main feed: no camera frame came - nothing to the DGX", flush=True)
            return 0
        nobody = not any(c["person"] for c in cands)
        span = cands[-1]["t"] - cands[0]["t"]                # spread over the feed (a still scene scores alike)
        picks = MotorFlow._pick(cands, TRAUMA_MAIN_FEED_FRAMES, max(MAIN_FEED_GAP_S, 0.9 * span / TRAUMA_MAIN_FEED_FRAMES))
        frames = [dict(bgr=cv2.imdecode(c["jpg"], cv2.IMREAD_COLOR), box=None if nobody else c["box"], wall=c["wall"],
                       kps=c["kps"], full=True, frame_no=c["frame_no"]) for c in picks]
        if nobody:
            print("[motor] !! main feed: no person box - the whole frames go to the DGX", flush=True)
        send("main feed", frames)
        return len(frames)

    def motor_task(self, cas, cid, support=None):
        """Camera feed on -> posture (2 s) -> standing / unsupported sitting: done; else speak the
        command ("raise one arm ...") -> MOTOR_RESPONSE_S to act (watched live) -> obeyed: done, else a
        2nd command -> movement check. The feed is only taken while this runs.
        Nobody in view (person_in_view, 2026-10-21): no test at all -> NOT_TESTABLE, no prompts."""
        seen, why = self.person_in_view()
        if not seen:
            print(f"[motor] nobody in view ({why}) - no motor test", flush=True)
            return dict(motor_alertness="NOT_TESTABLE", reason=f"nobody in view ({why}) - not tested",
                        path=["nobody in view"], flags=[], folder=None)
        from ma.pipeline import Session
        feed = FeedSource(self.src, self.fps, self.mcfg["processing"]["max_side"])
        try:
            s = Session(self.mcfg, self.motor_models, feed, cid, speaker=self.speaker,
                        support_override=support, out_dir=Path(cas) / "raw" / "motor", lidar=self.lidar)
            m = s.run()
            s.c.close()
            _motor_timings(m, s)
        finally:
            feed.close()
            if feed.dropped:
                print(f"[motor] !! {feed.dropped} camera frames dropped (the inference fell "
                      f"{FEED_BUFFER} frames behind)", flush=True)
        posture = next((x.split("=", 1)[1] for x in m["path"] if str(x).startswith("posture=")), None)
        return dict(motor_alertness=m["result"], reason=m["reason"], path=m["path"], flags=m["flags"],
                    folder=m["folder"], posture=posture)      # posture: the evacuation priority's "Ambulatory"

    def motor_flow(self, cas, cid, support=None, on_frames=None):
        """The casualty flow's motor task, step by step (MotorFlow); the face check reads it while a round runs."""
        self.flow_motor = MotorFlow(self, cas, cid, support=support, on_frames=on_frames)
        return self.flow_motor

    def verbal_open(self, cas, t0, wavs=None):
        """The casualty flow's verbal task, opened (nothing said yet): then self.verbal.take(n) when it is the verbal's
        turn, and self.verbal.close() (-> audio_result())."""
        self.verbal.open(Path(cas) / "raw" / "verbal", t0, speaker=self.speaker, wavs=wavs,
                         face_fn=self.face_xy if self.face_on else None,
                         frame_fn=self.frame_now if self.src is not None and not wavs else None)
        return self.verbal

    def announce_done(self):
        """'Recording completed.' on the speaker (triage config finish:)."""
        fin = self.cfg.get("finish") or {}
        if not fin.get("announce", True):
            return
        from ma.audio import Prompt
        done = Prompt(str(TRIAGE_DIR / fin["audio"]), self.mcfg["prompt"]["player"], enabled=self.speaker)
        if done.start():                  # (start() waits for a sound still playing: speaker.refresh)
            try:                          # 2026-11-05 (the user): not waited for - the report is written while it
                import speaker            # plays; the next sound and the program's exit wait for it (speaker.py)
                speaker.playing(done.proc)
            except ImportError:
                done.proc.wait()
        self.log("[triage] >> Recording completed." + ("" if done.proc else "  (not played: no speaker)"))

    @staticmethod
    def write_decision(cas, d):
        p = Path(cas) / "decision.json"
        p.write_text(json.dumps(d, indent=2, default=str) + "\n")
        return p


# --------------------------------------------------------------------------
# the casualty flow's motor task, step by step (casualty_flow.py, CASUALTY_FLOW_PLAN.md, 2026-10-21)
# --------------------------------------------------------------------------
class _Round:
    """One motor round in its thread: prompt_end (the speech is over, at t_prompt_end = time.monotonic()) and done
    (the response is judged: result, or error)."""

    def __init__(self, n):
        self.n, self.result, self.error, self.t_prompt_end = n, None, None, None
        self.prompt_end, self.done = threading.Event(), threading.Event()

    def speech_over(self, t=None):
        if not self.prompt_end.is_set():
            self.t_prompt_end = time.monotonic() if t is None else t
            self.prompt_end.set()


class MotorFlow:
    """One casualty's motor task in the casualty flow, step by step on the shared camera (the feed is paused between
    the steps, so no frames pile up while the verbal task has the speaker):
        posture()        the posture window(s) (2 s) -> what comes next; its trauma frames go out at once
        start_round(n)   motor prompt n NOW; its response is judged in a thread -> a _Round (.prompt_end, .done)
        movement()       no round obeyed: the movement check, judged on the frames checked by then
        finish(r, why)   the verdict -> {motor_alertness, reason, path, flags, folder, posture, ...} (as motor_task())
    The trauma frames (CASUALTY_FLOW_PLAN.md section 6): the posture window's and the held arm's (a round obeyed)
    frames where the pose model sees the most of the body, at camera size, with the pose model's person box ->
    on_frames(label, frames) the moment they are known."""

    def __init__(self, runner, cas, cid, support=None, on_frames=None):
        from ma.pipeline import Session
        self.runner, self.on_frames = runner, on_frames
        self.feed = FeedSource(runner.src, runner.fps, runner.mcfg["processing"]["max_side"])
        try:
            self.s = Session(runner.mcfg, runner.motor_models, self.feed, cid, speaker=runner.speaker,
                             support_override=support, out_dir=Path(cas) / "raw" / "motor", lidar=runner.lidar)
            self.s.on_frame = self._on_frame
            self.s.say_posture = False            # the posture line comes after the presence rule (posture())
            self.s.flow_begin()
        except Exception:
            self.feed.close()
            raise
        self.collect, self.cands, self.last_cand, self.latest = None, [], None, None
        self.rounds, self.sent, self.posture_info, self.closed = {}, {}, None, False
        self._active, self._active_lock = 0, threading.Lock()

    def _busy(self, d):
        with self._active_lock:
            self._active += d

    # ---- the frames, as the motor task sees them -------------------------------------------------------------
    def busy(self):
        """Posture or a round is reading frames right now."""
        return self._active > 0

    def latest_pose(self, max_age=3.0):
        """(pose, (camera h, camera w), scale camera -> processed frame) of the newest frame judged, when it is at most
        max_age s old (the motor inference may run a little behind the camera); else None."""
        got = self.latest
        if got is None or self.feed.now() - got[0] > max_age:
            return None
        t, pose, (fh, fw) = got
        cw = int(getattr(self.runner.src, "w", 0) or fw)
        s = fw / float(cw) if cw else 1.0
        return pose, (int(round(fh / s)), int(round(fw / s))), s

    def _on_frame(self, t, frame_no, frame, pose, states):
        """Session.process() -> a trauma frame candidate (the posture window; an arm up in a round)."""
        self.latest = (t, pose, frame.shape[:2])
        full = self.feed.take_full(t)                       # (the older full-size frames are let go here)
        c = self.collect
        if c is None:
            return
        if c != "posture" and not any(v in ("BOTH", "LEFT", "RIGHT") for v in (states or {}).values()):
            return                                          # a round: only the frames with an arm up (the hold)
        if full is None and self.last_cand is not None and t - self.last_cand < 1.0 / FULL_FPS - 1e-3:
            return
        self.last_cand = t
        img = full if full is not None else frame
        sc = img.shape[1] / float(frame.shape[1])
        box = pose.get("raw_box") if pose.get("raw_box") is not None else pose.get("box")
        conf = np.nan_to_num(np.asarray(pose.get("conf"), float))
        good = conf >= PRESENCE_KP_CONF
        self.cands.append(dict(t=t, frame_no=frame_no, img=img, full=full is not None,
                               box=[float(v) * sc for v in box] if box is not None else None,
                               kps=int(good.sum()), conf=round(float(conf[good].mean()), 3) if good.any() else 0.0,
                               wall=time.time() - (self.feed.now() - t)))
        if c == "posture":
            if len(self.cands) > 12:                        # memory: the 12 best (~6 MB each)
                self.cands.remove(min(self.cands, key=self._score))
        else:
            while self.cands and t - self.cands[0]["t"] > 3.0:   # a round: the last 3 s (the hold is 1 s)
                self.cands.pop(0)

    @staticmethod
    def _score(c):
        """How much of the body the pose model sees: a box, the keypoints with conf >= PRESENCE_KP_CONF, a camera-size
        frame, their mean conf."""
        return (c["box"] is not None, c["kps"], c["full"], c["conf"])

    @classmethod
    def _pick(cls, cands, k, gap):
        """The k best frames (_score), at least gap s apart (closer ones only when there are no others), in time order."""
        order = sorted(cands, key=cls._score, reverse=True)
        out = []
        for c in order:
            if len(out) < k and all(abs(c["t"] - o["t"]) >= gap for o in out):
                out.append(c)
        for c in order:
            if len(out) < k and c not in out:
                out.append(c)
        return sorted(out, key=lambda c: c["t"])

    def _send(self, label, picks, whole=False):
        """The trauma frames -> on_frames(label, [{bgr, box, wall, kps, full, frame_no}]); whole: no person box (the
        whole frame goes)."""
        frames = [dict(bgr=c["img"], box=None if whole else c["box"], wall=c["wall"], kps=c["kps"], full=c["full"],
                       frame_no=c["frame_no"]) for c in picks]
        self.sent[label] = [dict(frame_no=f["frame_no"], body_keypoints=f["kps"], camera_size=f["full"],
                                 box=[round(v) for v in f["box"]] if f["box"] is not None else None,
                                 at=round(f["wall"], 3)) for f in frames]
        if frames and self.on_frames is not None:
            try:
                self.on_frames(label, frames)
            except Exception as e:                          # never stops the motor task
                print(f"[motor] !! trauma frames ({label}) not sent: {e!r}", flush=True)

    # ---- the steps -------------------------------------------------------------------------------------------
    def posture(self):
        """The posture window(s) -> {posture, branch, support, people, frames, prompt: a motor prompt is needed,
        result / reason: the motor verdict when it is known already}. The posture frames go out (on_frames)."""
        self._busy(+1)
        self.feed.keep_full, self.collect = True, "posture"
        try:
            branch, sup = self.s.flow_posture()
        finally:
            self.collect, self.feed.keep_full = None, False
            self.feed.pause()                               # standing: no more frames at all; else until round 1
            self.feed.drop_full()
            self._busy(-1)
        rec = getattr(self.s, "rec_posture", None)
        rows = rec.rows if rec is not None else []
        people = sum(TriageRunner.is_person(r["pose"]) for r in rows)
        out = dict(posture=self.s.steps["posture"].get("posture"), branch=branch, support=sup and sup.get("support"),
                   people=people, frames=len(rows), prompt=False, result=None, reason=None)
        nobody = False
        if branch is None:
            out.update(result="NOT_TESTABLE", reason="no person found")
            nobody = True
        elif people < PRESENCE_MIN:                         # an empty chair got a box (2026-10-21): not a person
            out.update(result="NOT_TESTABLE", reason=f"nobody in view (a person in {people}/{len(rows)} posture "
                                                     f"frames; a box with too few body keypoints)")
            self.s.flag(f"nobody in view: {people}/{len(rows)} posture frames with >= {PRESENCE_KPS} body keypoints")
            nobody = True
        if nobody:                                          # no posture of nobody (2026-10-23): a box on an empty
            out["posture"] = "none"                         # scene said STANDING -> "ambulatory", priority 4
            print("[motor] Posture: none  ·  nobody in view", flush=True)
        elif self.s.posture_line:                           # said only now that a person is known to be there
            print(f"[motor] {self.s.posture_line}", flush=True)
        if nobody:
            pass                                            # (the verdict above: NOT_TESTABLE, no prompts)
        elif branch == "standing":
            out.update(result="NORMAL", reason="standing")
        elif branch == "sitting" and out["support"] == "unsupported":
            out.update(result="NORMAL", reason="sitting unsupported")
        elif self.s.ended:
            out.update(result="NOT_TESTABLE", reason="camera feed ended before the prompt")
        else:
            out["prompt"] = True
        self.posture_info = out
        cands, self.cands = self.cands, []
        if nobody and cands:
            print("[motor] !! no person box for the trauma frames - the whole frames go to the DGX", flush=True)
        self._send("posture", self._pick(cands, TRAUMA_POSTURE_FRAMES, TRAUMA_POSTURE_GAP_S), whole=nobody)
        return out

    def start_round(self, n):
        """Motor round n NOW (the flow has waited for the motor's turn on the speaker) -> its _Round."""
        rd = _Round(n)
        self.rounds[n] = rd
        self._busy(+1)

        def run():
            self.cands, self.last_cand = [], None
            self.feed.keep_full, self.collect = True, ("round", n)
            try:
                rd.result = self.s.flow_round(n, on_prompt_end=rd.speech_over)
            except Exception as e:
                import traceback
                self.s.c.log(traceback.format_exc(), echo=False)
                self.s.flag(f"error in round {n}: {e!r}")
                rd.error = e
            finally:
                self.collect, self.feed.keep_full = None, False
                self.feed.drop_full()
                cands, self.cands = self.cands, []
                self._busy(-1)
                rd.speech_over()                            # (an error before the speech ended: the flow goes on)
            try:
                if rd.result is not None and rd.result["verdict"] == "OBEYED":
                    hold = float(self.s.tc.get("hold_s", 1.0))
                    t1 = self.s.last_t                      # the frame the hold was complete on
                    held = [c for c in cands if t1 - hold - 0.25 <= c["t"] <= t1 + 1e-6] or cands[-4:]
                    self._send("obeyed", self._pick(held, TRAUMA_OBEYED_FRAMES, TRAUMA_OBEYED_GAP_S))
            finally:
                rd.done.set()
        threading.Thread(target=run, name=f"motor-round-{n}", daemon=True).start()
        return rd

    def movement(self):
        """No round obeyed: the movement check (Session.flow_movement) -> its result."""
        return self.s.flow_movement(MOVEMENT_GRACE_S)

    def finish(self, result, reason):
        """The motor verdict -> {motor_alertness, reason, path, flags, folder, posture, rounds, trauma_frames}."""
        try:
            m = self.s.flow_decide(result, reason)
        finally:
            self.close()
        _motor_timings(m, self.s)
        posture = next((x.split("=", 1)[1] for x in m["path"] if str(x).startswith("posture=")), None)
        if (self.posture_info or {}).get("posture") == "none":     # nobody in view: no posture (not "ambulatory")
            posture = "none"
        return dict(motor_alertness=m["result"], reason=m["reason"], path=m["path"], flags=m["flags"],
                    folder=m["folder"], posture=posture,                 # posture: the priority's "Ambulatory"
                    rounds=[dict(round=k, verdict=r.result and r.result.get("verdict"),
                                 error=repr(r.error) if r.error else None) for k, r in sorted(self.rounds.items())],
                    trauma_frames=self.sent)

    def close(self):
        """The camera feed let go (once)."""
        if self.closed:
            return
        self.closed = True
        try:
            self.s.c.close()
        except Exception:
            pass
        self.feed.close()
        if self.feed.dropped:
            print(f"[motor] !! {self.feed.dropped} camera frames dropped (the inference fell "
                  f"{FEED_BUFFER} frames behind)", flush=True)
