"""Audio thread: the always-on side of one casualty visit (and the unified program).

Three modes (rc.py); the mode comes from the RC (/mavros/state) AND the terminal (the master:
H = HOLD, G = GUIDED, M = MANUAL, Q = quit; single keys, no Enter). The vehicle's modes since 2026-10-23 (the
mission casualty_orbit6; the RC's CH5 = GUIDED / HOLD / MANUAL; TELEOPS_HOLD_SPEC.md): GUIDED the autonomy drives,
HOLD the teleoperator's trigger (the motors stop, the models run; since 2026-10-24 EVERY HOLD, also the E-STOP and a
HOLD the mission names no casualty for), MANUAL the teleoperator drives. Only HOLD moves the flow on; when it is done the pipeline
sets GUIDED (the mission drives on) or MANUAL (the next angle) - only while the rover is still in HOLD (a mode the
teleoperator chose meanwhile stays). The casualty_id is the mission's (/mission/assess_target), else this run's own.

THE CASUALTY FLOW (the default since 2026-10-21; casualty_flow.py, CASUALTY_FLOW_PLAN.md):
    Travel (start) --HOLD--> Stand-By, a new casualty:
           posture (2 s) -> its 2 trauma frames to the DGX at once (the pose model's person crop)
           lying / sitting supported: motor prompt 1 (the ocular window opens; the response is watched in the
                                      background) -> 2 s -> verbal prompt 1 -> take 1
           standing / unsupported / nobody: verbal prompt 1 at once (the ocular window with it) -> take 1
           motor not NORMAL: 2 s after take 1 -> motor prompt 2 -> response 2; still not obeyed -> the movement check
           take 1 not NORMAL (or not known yet): 2 s later -> verbal prompt 2 -> take 2 (stopped if take 1 = NORMAL)
           obeyed: 2 frames of the held arm to the DGX; the trauma run closes with the motor verdict
           verdict (verbal, motor, ocular, evacuation priority, the Report) -> GUIDED -> Travel
           trauma needed: -> MANUAL -> Change: the teleoperator drives to angle 2 --HOLD--> its frames -> GUIDED
           -> Travel (GUIDED in Change instead: no more angles, the run closes with what it has)

--verbal-first: THE OLD ORDER (below), with the angle clips and the Change:
    Travel (start) --HOLD--> Stand-By, a new casualty (assess):
      |      angle 1: Trauma_Thread records a CLIP_SEC clip, meanwhile:
      |      record FEED_SEC of camera feed into StaticFeed (preallocated memory), meanwhile:
      |      Audio_Thread(): 2 x (speak the verbal prompt -> listen 10 s on the Pico mics); take 1 is
      |                      processed (Whisper + LFM) while take 2 records
      |      motor_task():   right after the 2nd recording, while the takes are processed: posture ->
      |                      2 x (speak "raise one arm" -> 5 s to act); obeyed -> no 2nd command
      |      audio_result(): verbal alertness + injuries (the first NORMAL take, else the last)
      |      trauma done?  occular done?  (on the audio/motor results + the feed)
      |      done -> GUIDED -> Travel (angle 1's clip is not used)
      |      not done (TRAUMA) -> angle 1 = segment 1 of the casualty's run -> the gallery (in the
      |                  background), /mavros/set_mode MANUAL -> Change: the pilot drives to angle 2
    Change --HOLD--> Stand-By: angle k's clip -> segment k -> the gallery; after TRAUMA_ANGLES the
                  run closes (the DGX runs the trauma inference) -> GUIDED -> Travel; else MANUAL -> Change

Trauma_Thread is loaded ONCE at start, in this process, and stays idle between casualties:
its models load in seconds and need GBs, the camera source is shared, its HTTP server keeps
serving the DGX, and only this thread reacts to the mode, so a HOLD is never handled twice.

    python3 Audio_Thread.py      (or ./start_teleops.sh; trauma knobs are in Trauma_Thread.py)
Bench tests, no ROS / mavros / rover (the code is in audio_tests.py):
    python3 Audio_Thread.py --bypass      run the audio + motor tasks NOW (no mavros / topic / Trauma_Thread), exit
    python3 Audio_Thread.py --test [--source file --device clip.mp4]   the same (= --bypass)
    python3 Audio_Thread.py --test --no-speaker --verbal-wav take.wav     no speaker / no Pico
    python3 Audio_Thread.py --smoke       terminal mode switch: H = HOLD -> "Listening..." every second
    python3 Audio_Thread.py --smoke_mic   same, really listening on the Pico mics (error if they are not there)
    ... --smoke --ros                     the mode from /mavros/state instead (rover check, needs mavros)
    python3 Audio_Thread.py --smoke_ros   = --smoke --ros (the RC-mode integration check; Teleops.sh --smoke_ros)
    python3 Audio_Thread.py --rc          just the RC: every rover mode change, the RC's mode switch (CH5) and the
                                          pipeline's reactions (its real mode rules, stand-ins for the work: no models,
                                          camera, Pico or DGX); nothing is sent to the rover. --trauma: a 2nd angle
The audio + motor work is triage_system's code (copied unchanged into triage/), driven through
utils-audio_thread.py; its models load ONCE at start.
Trauma_Thread's HTTP server lives as long as this process: it keeps serving the crops after
every casualty and after the first Ctrl-C / Q (the second exits).
Test without a rover:
    H in the terminal, or: ros2 topic pub -r 1 /mavros/state mavros_msgs/msg/State "{mode: HOLD}"
Python 3.10.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from checks import hard_exit  # noqa: E402  (no teardown; in the warm process: end of the run)
import timings  # noqa: E402  (each task's time -> the TIMINGS section at the end of stdout/debug_<stamp>.txt)

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# hyperparameters
# --------------------------------------------------------------------------
NODE_NAME = "teleops_audio"
MAVROS_STATE_TOPIC = "/mavros/state"            # mavros_msgs/State
MAVROS_SET_MODE_SRV = "/mavros/set_mode"        # mavros_msgs/srv/SetMode
STATUSTEXT_TOPIC = "/mavros/statustext/send"    # mavros_msgs/StatusText -> shows on the GCS
OPERATOR_TOPIC = "/teleops/operator"            # std_msgs/String, for any pilot display
GUIDED_MODE = "GUIDED"                          # the autonomy drives: set when a casualty is done (-> Travel)
HOLD_MODE = "HOLD"                              # CH5 middle: the teleoperator's trigger (-> Stand-By, the models)
MANUAL_MODE = "MANUAL"                          # the teleoperator drives: set for the next angle (-> Change)
ASSESS_MODE = HOLD_MODE                         # the mode that starts a casualty / an angle (rc.ASSESS; LOITER until
                                                # 16:55 2026-10-23: TELEOPS_HOLD_SPEC.md)
SET_MODE = True                                 # after a Stand-By the pipeline sets GUIDED / MANUAL itself (only
                                                # while the rover is still in HOLD: rc.ModeBus.pipeline)
MISSION_TARGET_TOPIC = "/mission/assess_target"  # std_msgs/Int32 (casualty_orbit6): the casualty a HOLD assesses, its
                                                # id 1..N (by distance from the start), 0 = none within 6 m; sent at the
                                                # HOLD and every second while in it (the bridge carries it)
MISSION_WAIT_S = 1.5                            # at a HOLD: how long the mission's casualty id is waited for
OCCULAR_MUST = False                            # the trauma angles also when the occular task is not done
LAZY_WAIT_S = 120.0                             # Lazy Assessment: the DGX's trauma verdict not in this long after the
                                                # casualty is done (its angles over) -> decided without it
PRIO_WAIT_S = 120.0                             # the priority (motor NORMAL, the legs from the DGX, 2026-11-03): its
                                                # trauma verdict not in this long after the casualty is done -> decided
                                                # without it (legs not known: standing 4, else 3)
GCS_SWEEP_S = 2.0                               # the trauma frames -> ~/images for the GCS GUI: looked for this
GCS_TAIL_S = 180.0                              # often, until this long after the casualty is over (2026-11-02)
FORCE_TRAUMA = False                            # --trauma: ALWAYS the trauma angles, whatever audio/motor say
ANGLE2 = False                                  # --angle2 (2026-11-04, the user): the 2nd angle ONLY with this flag
                                                # (then angle2_due's rule); without it no casualty gets one
FAKE_GPS = None                                 # --fake-gps LAT,LON (2026-11-06, the user): this location when there
                                                # is no real one (no GPS fix), so the reports still go; source fake_gps
TRAUMA = True                                   # load Trauma_Thread in this process
FEED_SEC = 25.0                                 # camera feed recorded during both audio takes (2 x prompt + 8 s)
FEED_FPS = 2.0                                  # 25 s x 2 fps x 1080p = 50 frames, ~310 MB, allocated once
AUDIO = True                                    # run the audio (verbal) task; False = --bypass-audio:
                                                # HOLD skips it (no Pico, verbal models not loaded) and
                                                # goes to the motor task (if on) and the trauma angles
AUDIO_DUMMY = False                             # --audio-dummy: the audio task is a STAND-IN (testing): HOLD ->
                                                # "Listening..." every second for DUMMY_AUDIO_SEC, no prompt / Pico /
                                                # verbal models; verbal = DUMMY (not NORMAL -> trauma always follows)
DUMMY_AUDIO_SEC = 8.0                           # as long as each real recording (2 of them)
MOTOR = True                                    # run the motor task after the audio task
FACE = True                                     # before every audio take YOLO11m-pose (the motor model) finds the
                                                # casualty's FACE: "YOLO detects face as (x, y)" = the average pixel
                                                # of nose / eyes / ears in the camera frame (kept with the take). The
                                                # pose model then loads with every audio task, even --skip-motor
SPEAKER = True                                  # play the spoken prompts (False: test without a speaker)
VERBAL_FIRST = False                            # --verbal-first: the old order (2 takes -> motor -> the angle clips +
                                                # Change); default: the casualty flow (casualty_flow.py)


FEEDS = {}   # --trauma-feed / --trauma-main-feed (seconds): applied to utils-audio_thread at every load (load_utils)


def load_utils():
    """utils-audio_thread.py (a hyphen in the name, so loaded by path), with this run's trauma feed lengths."""
    spec = importlib.util.spec_from_file_location("utils_audio_thread", HERE / "utils-audio_thread.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if FEEDS.get("trauma_feed") is not None:
        mod.TRAUMA_FEED_DURATION = float(FEEDS["trauma_feed"])
    if FEEDS.get("main_feed") is not None:
        mod.TRAUMA_MAIN_FEED_DURATION = float(FEEDS["main_feed"])
    return mod


# --------------------------------------------------------------------------
# the camera feed of the audio task, in memory allocated once and reused for every casualty
# --------------------------------------------------------------------------
class StaticFeed:
    def __init__(self, sec=None, fps=None):
        self.sec = FEED_SEC if sec is None else sec
        self.fps = FEED_FPS if fps is None else fps
        self.n = max(1, int(round(self.sec * self.fps)))
        self.buf = None                          # (n, H, W, 3) uint8, allocated on the first frame
        self.t = np.zeros(self.n)
        self.count = 0
        self.stop = threading.Event()            # set when the casualty's tasks are done: the feed ends early

    def record(self, src):
        """Fill the buffer from the camera source for `sec` seconds at `fps`."""
        import queue
        q = src.subscribe(qsize=4)
        self.count, nxt, t_end = 0, 0.0, time.time() + self.sec
        self.stop.clear()
        try:
            while self.count < self.n and not self.stop.is_set():
                try:
                    bgr = q.get(timeout=0.5)
                except queue.Empty:
                    if time.time() > t_end:
                        break
                    continue
                now = time.time()
                if now > t_end:
                    break
                if now < nxt:
                    continue
                nxt = now + 1.0 / self.fps
                if self.buf is None or self.buf.shape[1:] != bgr.shape:
                    self.buf = np.empty((self.n,) + bgr.shape, np.uint8)
                self.buf[self.count] = bgr
                self.t[self.count] = now
                self.count += 1
        finally:
            src.unsubscribe(q)
        print(f"[audio] feed: {self.count} frames recorded", flush=True)
        return self.count

    def frames(self):
        """The recorded frames (a view: valid until the next record())."""
        return self.buf[:self.count] if self.buf is not None else np.empty((0,), np.uint8)


# --------------------------------------------------------------------------
# tasks (triage_system's verbal + motor pipelines, through utils-audio_thread.py)
# --------------------------------------------------------------------------
def Audio_Thread(runner, cas, wavs=None):
    """The audio task, part 1: 2 x (speak the verbal prompt -> listen 10 s on the Pico 8-mic array); take 1
    is processed (enhance + Whisper + LFM) while take 2 records. Returns after the 2nd recording: the
    motor task runs while the processing finishes (audio_result)."""
    runner.audio_start(cas, wavs=wavs)


def _no_bodies(half):
    """A FINAL REPORT half without its ICD bodies: the NX keeps no report on disk (2026-10-23, the user: they live in
    its RAM for the run; IRIS on the DGX is the database)."""
    if half is None:
        return half
    return {k: v for k, v in half.items() if k != "packets"}


def audio_result(runner):
    """The audio task, part 2: the verbal result. -> {"verbal_alertness", "injury_regions",
    "injury_types", "attempts", ...}"""
    a = runner.audio_result()
    print(f"[audio] verbal: {a['verbal_alertness']}  injuries: {a['injury_regions']} {a['injury_types']}"
          + (f"  ERROR {a['error']}" if a["error"] else ""), flush=True)
    return a


def motor_task(runner, cas, cid, support=None):
    """The motor task: camera feed on -> posture -> speak "raise one arm ..." -> watch the response ->
    movement check. -> {"motor_alertness", "reason", "path", "flags", "folder"}"""
    m = runner.motor_task(cas, cid, support=support)
    print(f"[motor] motor: {m['motor_alertness']} ({m['reason']})"
          + (f"  FLAGS: {' | '.join(m['flags'])}" if m["flags"] else ""), flush=True)
    return m


def face_needed():
    """The pose model is loaded for the face check: an audio task (real or dummy) runs."""
    return FACE and (AUDIO or AUDIO_DUMMY)


def dummy_audio(runner=None):
    """--audio-dummy: a stand-in for the audio task (integration tests): no prompt, no Pico, no audio models;
    the face check (YOLO) still runs before each take."""
    import countdown
    print("[audio] Audio task: dummy", flush=True)
    for n in (1, 2):
        if runner is not None and getattr(runner, "face_on", False):
            runner.face_xy(n)
        countdown.countdown(DUMMY_AUDIO_SEC, "Listening", tag="audio", end_text=f"Recorded (attempt {n}, dummy)")
    return dict(verbal_alertness="DUMMY", injury_regions=[], injury_types=[], attempts=[])


NO_INJURY = ("No Region", "No Injury", "N/A", "")    # what the triage LLM answers when no injury is named


def injuries_described(audio):
    """-> [(region, type)] the triage LLM found in the casualty's answer (none: "No Region" / "N/A" / empty)."""
    regs, types = audio.get("injury_regions"), audio.get("injury_types")
    if not isinstance(regs, (list, tuple)):
        return []
    types = list(types) if isinstance(types, (list, tuple)) else []
    return [(r, types[i] if i < len(types) else "?") for i, r in enumerate(regs) if r not in NO_INJURY]


def trauma_done(audio, motor, frames):
    """Is the trauma task done without the angles? Verbally NORMAL AND at least one injury named (the casualty
    described it, the triage LLM listed it) -> done. 2026-10-21: NORMAL with "No Region" / no injury named counted as
    done before - the casualty described nothing, so the camera angles are needed."""
    return audio.get("verbal_alertness") == "NORMAL" and bool(injuries_described(audio))


def legs_named(audio):
    """The legs from the verbal answer (2026-11-03, the user's priority rule): verbal NORMAL -> True / False (an injury
    named on a leg?; 2026-11-04, the user: NORMAL and nothing named = no injury, no vision trauma); else None (the
    DGX's trauma verdict decides)."""
    from priority import is_leg
    if audio.get("verbal_alertness") != "NORMAL":
        return None
    return any(is_leg(r) for r, _ in injuries_described(audio))


def priority_of(audio, motor, dgx=None):
    """The casualty's evacuation priority (priority.py, 2026-11-03: the motor alone; motor NORMAL -> the legs): the legs
    from the verbal answer when it did the trauma task, else from the DGX's trauma verdict (dgx; None: not known)."""
    from priority import evacuation_priority, legs_from_dgx
    legs, src = legs_named(audio), "verbal answer"
    if legs is None and dgx is not None:
        legs, src = legs_from_dgx(dgx)[0], "the DGX"
    return evacuation_priority(audio.get("verbal_alertness"), motor and motor.get("motor_alertness"),
                               motor and motor.get("posture"), legs=legs, legs_from=src if legs is not None else None)


def angle2_due(audio, motor):
    """The 2nd angle (2026-10-31, the user): ONLY for an unresponsive casualty lying down - verbal ABSENT / NOT
    TESTABLE AND motor ABSENT AND posture lying (--trauma: every casualty, FORCE_TRAUMA). Everyone else: the frames
    of angle 1 (posture, obeyed, main feed) are all the DGX judges. -> (due, why).
    2026-11-04 (the user): the casualty flow asks this ONLY with --angle2 (ANGLE2); by default no 2nd angle."""
    v = str(audio.get("verbal_alertness") or "")
    m = str((motor or {}).get("motor_alertness") or "")
    p = str((motor or {}).get("posture") or "").lower()
    due = lazy_due(v) and m.upper() == "ABSENT" and p == "lying"
    return due, f"verbal {v or '-'}, motor {m or '-'}, posture {p or '-'}"


def vision_due(audio):
    """The vision trauma (the DGX judges the trauma frames)? 2026-11-04 (the user): ONLY when the verbal answer could
    not give the trauma - verbal not NORMAL (ABNORMAL, ABSENT / NOT TESTABLE; also a failed, dummy or skipped audio
    task). Verbal NORMAL: the answer IS the trauma (the injuries named; none named = no injury) - no frames go to the
    DGX. --trauma (FORCE_TRAUMA): always. -> (due, the console line's text)."""
    v = str(audio.get("verbal_alertness") or "-")
    if FORCE_TRAUMA:
        return True, f"needed - the DGX judges the frames (verbal {v}, --trauma)"
    if v != "NORMAL":
        return True, f"needed - the DGX judges the frames (verbal {v})"
    named = [r for r, _ in injuries_described(audio)]
    return False, (f"not needed (injuries described: {', '.join(named)})" if named
                   else "not needed (verbal NORMAL, no injury described)")


def trauma_report(audio):
    """The trauma task done by the verbal answer -> the report: {source, attempt, injuries [{region, type}]}."""
    return dict(source="verbal", attempt=audio.get("kept_attempt"),
                injuries=[dict(region=r, type=t) for r, t in injuries_described(audio)])


def verbal_failed(audio):
    """The verbal task FAILED (2026-10-31, the user): every take errored (the prompt did not play, no microphone ...)
    - nothing was recorded, so there is no answer to judge: NOT TESTABLE, never through the Lazy Assessment (a broken
    speaker is not an ABSENT casualty). -> the reason, or None (the task ran)."""
    err = (audio or {}).get("error")
    if not err or (audio or {}).get("attempts"):
        return None
    e = str(err)
    return ("the prompt did not play (the speaker)" if "aplay" in e or "paplay" in e else
            "no microphone" if "SERIOUS ERROR" in e else e[:80])


def icd_meta(n):
    """The casualty's folder / team / system / location for the trauma run record (icd.casualty_meta): the DGX writes
    its trauma reports with the same casualty_id, folder and location as the NX's (2026-11-01, the user)."""
    try:
        import icd
        return icd.casualty_meta(n)
    except Exception:
        return {}


def lazy_due(label):
    """Lazy Assessment (2026-10-24, the user): the verbal answer was ABSENT / NOT TESTABLE (the model's "ABSENT/NOT
    TESTABLE": nothing heard) - WHICH of the two is decided with the trauma verdict and the person detections
    (lazy_verdict), not taken as ABSENT at once (icd.norm's default)."""
    return str(label or "").strip().upper().replace(" ", "_") in ("ABSENT", "NOT_TESTABLE", "ABSENT/NOT_TESTABLE")


def seen_on_rover(audio, motor, ocular):
    """The rover's own person detections of the casualty -> the detectors that saw one ([] = nobody seen): the pose
    model (the motor task found the target), the face check before a take (a face position), the eye frames (a face)."""
    seen = []
    if motor:
        m, why = str(motor.get("motor_alertness") or "").upper(), str(motor.get("reason") or "").lower()
        if m in ("NORMAL", "ABNORMAL", "ABSENT") or (m == "NOT_TESTABLE" and "no person" not in why
                                                       and "nobody" not in why):
            seen.append("the pose model")
    if any(a.get("face_xy") for a in (audio or {}).get("attempts") or []):
        seen.append("the face check")
    oc = ocular or {}
    if str(oc.get("ocular_alertness") or "").upper() in ("OPEN", "CLOSED") or any(
            (w.get("frames_with_face") or 0) > 0 for w in oc.get("angles") or [] if isinstance(w, dict)):
        seen.append("the eye frames")
    return seen


def lazy_verdict(seen, dgx):
    """Lazy Assessment: the verbal ABSENT / NOT TESTABLE -> (ABSENT | NOT_TESTABLE, why). dgx: the DGX's trauma verdict
    (None: none came - always since 2026-11-01, the DGX sends nothing back: case 1 needs it). The cases (PIPELINE.md
    "Lazy Assessment"):
      1. the DGX found an injury on the HEAD                    -> NOT_TESTABLE  (the head injury)
      2. no head injury, the person was detected (the rover's
         pose / face / eye models, or the DGX found a person)    -> ABSENT        (seen, no answer to 2 prompts)
      3. no head injury, nobody detected anywhere                -> NOT_TESTABLE  (not in the frame: not testable)"""
    import icd
    inj = (dgx or {}).get("injuries") or []
    head = [i for i in inj if icd.region_type(i.get("region")) == "trauma_head"]
    if head:
        return "NOT_TESTABLE", "head injury (" + ", ".join(str(i.get("type") or "?").upper() for i in head) + ", the DGX)"
    by = list(seen) + (["the DGX"] if dgx and (inj or dgx.get("judged")) else [])
    if by:
        return "ABSENT", "the person was detected (" + ", ".join(by) + ")"
    return "NOT_TESTABLE", "nobody detected (not in the frame)"


def occular_done(frames, ocular=None):
    """Is the occular task done? Yes when the eyes were read OPEN or CLOSED on the trauma clips (Trauma_Thread
    ocular_result(): angle 1 at the verdict, every angle after the last one)."""
    return bool(ocular) and ocular.get("ocular_alertness") in ("OPEN", "CLOSED")


# --------------------------------------------------------------------------
# the always-on controller
# --------------------------------------------------------------------------
TRAVEL, STANDBY, CHANGE = "Travel", "Stand-By", "Change"
LATE_LOC_S = 120.0                              # no location at the HOLD: tried again this long while at it (2026-11-03)


class AudioController:
    """The casualty flow on three modes (rc.py). The mode comes from the RC (/mavros/state) and the
    terminal (H / G / M / Q, the master); only HOLD moves the flow on:
        Travel  -- HOLD -->  Stand-By: posture + motor + audio (+ angle 1) -> the verdict
                                 no trauma: GUIDED (the mission drives on) -> Travel
                                 trauma:    angle 1 -> the DGX, MANUAL -> Change
        Change  -- HOLD -->  Stand-By: angle k's frames -> the DGX; after the last angle the run
                               closes (-> the DGX inference), GUIDED -> Travel; else MANUAL -> Change
                -- GUIDED -->  no more angles (the teleoperator sent the rover on): the run closes -> Travel
    In Change nothing records: the rover is driven to the next angle. The pipeline sets GUIDED / MANUAL only while
    the rover is still in HOLD (rc.ModeBus.pipeline)."""

    def __init__(self, src, trauma=None, runner=None, wavs=None, support=None, reports=True):
        from rc import ModeBus
        self.src, self.trauma, self.runner = src, trauma, runner
        self.wavs, self.support = wavs, support      # test inputs (8-ch takes, forced sitting support)
        self.feed = StaticFeed()
        self.n_casualty = 0
        self._busy = threading.Lock()
        self.state, self.angle, self.cid, self.cas = TRAVEL, 0, None, None
        self.bus = ModeBus(self.on_mode, start=MANUAL_MODE, show=True)   # every rover mode change on the console
        self.rc = None                          # the terminal RC (start_rc)
        self.done = threading.Event()           # set whenever the flow is back in Travel
        self.set_mode = None                    # fn(mode) once attached to ROS
        self._notify_fns = []
        self.finals, self._finals_lock = {}, threading.Lock()   # cid -> the FINAL REPORT's halves (nx, dgx)
        self._lazy = {}                         # cid -> a Lazy Assessment waiting for the DGX's trauma verdict
        self._prio_wait = {}                    # cid -> a priority waiting for the DGX's legs (2026-11-03, the user)
        self._dgx_early = {}                    # cid -> a DGX verdict that came before its casualty's report
        if trauma is not None and hasattr(trauma, "verdict_listeners"):   # port 9821 (Trauma_Thread, with --ip)
            trauma.verdict_listeners.append(self.on_dgx_legs)            # the DGX's verdict: only for the priority
        threading.Thread(target=self._lazy_watch, daemon=True).start()
        self._gap_due, self._gapped = None, set()       # a casualty's end: ONE empty line (_end_line)
        self.n_local = 0                        # this run's Stand-Bys: 1, 2, 3 ...
        self.mission = False                    # subscribed to the mission's casualty id (attach_mission)
        self.mission_id = None                  # the casualty the mission named at this trigger (-> _new_id)
        self._target, self._target_cv = (None, 0.0), threading.Condition()   # its last id + when it came
        self._left_assess = 0.0                 # when the mode last left HOLD (an id sent before is an old HOLD's)
        self._ids = set()                       # the casualty ids this run has assessed
        self.snaps = {}                         # casualty id -> {key: (JPEG, wall)} the reports' proof frames
        self._trigger_loc = None                # (location, why): read when the pipeline was triggered (_at_casualty)
        self._gcs_runs = {}                     # casualty id -> {"cids": its trauma runs' casualty names, "until": t}
        self._gcs_lock = threading.Lock()       # (gcs_frames: its trauma frames -> ~/images for the GCS, 2026-11-02)
        self._col = dict(lock=threading.Lock(), busy=False, again=False)   # collect_casualties (2026-11-06)
        if reports:
            threading.Thread(target=self._gcs_watch, daemon=True, name="gcs_frames").start()
        try:                                    # this run's ICD reports: on the NX's disk (icd.ICD_DIR), not served -
            if reports:                         # nothing goes to the DGX (2026-11-01, the user). (--rc makes none)
                import icd                      # from an earlier run (the model server lives on between runs)
                icd.forget()
                print("[report] ICD reports: saved on the NX  ·  the DGX writes its own trauma reports", flush=True)
                import os
                run = Path(os.environ.get("TELEOPS_RUN_DIR") or "run").name
                print(f"[report] Every casualty in one folder (recordings + reports): ~/teleops/data/casualties/{run}/",
                      flush=True)
        except Exception as e:
            print(f"[report] !! the reports: {e!r}", flush=True)
        try:                                    # 2026-11-07, the user: ~/reports + ~/images EMPTY at every start
            import icd                          # (everything in them, any team's; also with --rc)
            n_rep, n_img = icd.clean_gcs()
            if n_rep or n_img:
                print(f"[report] Reports and images folders emptied: {n_rep} report file(s), {n_img} image item(s) "
                      f"removed (ours stay in ~/teleops/data)", flush=True)
            else:
                print("[report] Reports and images folders: empty", flush=True)
        except Exception as e:
            print(f"[report] !! the reports and images folders were not emptied: {e!r}", flush=True)

    @property
    def dgx(self):
        """Is a DGX there (--ip given)? It judges the trauma frames and writes the trauma reports on the DGX (2026-11-01:
        nothing comes back from it - the flow is the same with or without it)."""
        return bool(self.trauma is not None and getattr(self.trauma, "dgx_ip", None))

    def _new_id(self):
        """A new casualty: its ICD casualty_id and the console's number - the mission's (/mission/assess_target: 1..N by
        distance from the start, the user's numbering) when it named one at this trigger; else this run's next free
        number. The same casualty again (a retry, a 2nd HOLD) keeps its id: its fields are reported once (icd). IRIS on
        the DGX gives it a global id."""
        self.n_local += 1
        loc, why = self._trigger_loc if self._trigger_loc is not None else self._location_now()
        self._trigger_loc = None
        n, self.mission_id = self.mission_id, None
        if not n:
            n = self.n_local
            while n in self._ids:
                n += 1
        elif n in self._ids:
            print(f"[audio] casualty {n} again (the mission's id): a field it has a report for is not reported again",
                  flush=True)
        again = n in self._ids
        self._ids.add(n)
        try:                                            # its folder on the NX + its location, at its start (the same
            import icd                                  # casualty again keeps its first ones)
            icd.casualty_started(n, location=loc)
            if not again:
                print(f"[report] Location: {loc['latitude']:.7f}, {loc['longitude']:.7f}  ·  FAKE (--fake-gps; {why})"
                      if loc and loc.get("source") == "fake_gps" else
                      f"[report] Location: {loc['latitude']:.7f}, {loc['longitude']:.7f}  ·  2.5 m ahead of the rover"
                      if loc else f"[report] !! No location yet: {why}  ·  trying again while at {ASSESS_MODE}",
                      flush=True)
            if not loc and not (icd.casualty_meta(n).get("latitude") is not None):
                self._late_location(n, why, say=not again)
        except Exception as e:
            print(f"[report] !! casualty {n}'s report folder was not made: {e!r}", flush=True)
        if n > 99:
            print(f"[report] !! casualty_id {n} is outside the ICD's 0-99", flush=True)
        self.snaps[n] = {}
        for old in sorted(self.snaps)[:-20]:            # (memory: the proofs of the last 20 casualties)
            self.snaps.pop(old, None)
        return n

    def _late_location(self, n, why, say=True):
        """No location at the HOLD (2026-11-03: the Cube's reader, without MAVROS, starts ~6 s into a run): tried again
        every 0.5 s while the rover is still at that HOLD (Stand-By), at most LATE_LOC_S - the rover has not moved, so
        it is the same place. Found -> the casualty's location (icd.set_location, never changed once set)."""
        def run():
            import icd
            t0, last = time.monotonic(), why
            while time.monotonic() - t0 < LATE_LOC_S:
                time.sleep(0.5)
                if time.monotonic() - t0 > 3.0 and self.state != STANDBY:   # driven on / to angle 2: not this place
                    break
                loc, w = self._location_now()
                if loc:
                    if icd.set_location(n, loc) and say:
                        print(f"[report] Location: {loc['latitude']:.7f}, {loc['longitude']:.7f}  ·  2.5 m ahead of "
                              f"the rover ({time.monotonic() - t0:.0f} s after the {ASSESS_MODE})", flush=True)
                    return
                last = w
            if say:
                print(f"[report] !! No location: {last}  ·  the reports have none", flush=True)
        threading.Thread(target=run, daemon=True, name="late-location").start()

    def _location_now(self):
        """The casualty's location now (location.py: 2.5 m ahead of the rover along its heading) -> (location, why).
        None and --fake-gps: its LAT,LON instead (marked source fake_gps; why = why there is no real one)."""
        try:
            import location
            loc, why = location.now()
        except Exception as e:
            loc, why = None, f"location: {e!r}"
        if not loc and FAKE_GPS:
            return dict(FAKE_GPS, source="fake_gps"), why
        return loc, why

    def _label(self):
        """How the REPORT names this casualty: its casualty_id."""
        return f"casualty {self.n_casualty}"

    def snap(self, key, n=None):
        """The camera frame of NOW, when a report's sensors start their feed -> its proof image, kept in RAM with the
        report on the NX's disk (key: start = the posture / the trauma frames / the priority, motor, ocular,
        verbal_<take>). The caller never waits."""
        if self.runner is not None:
            self.runner.snapshot(self.snaps.setdefault(self.n_casualty if n is None else n, {}), key)

    def _image(self, n, p):
        """A report's proof image (JPEG): the frame of when ITS sensors started (snap); else the casualty's first."""
        snaps, t, src = self.snaps.get(n, {}), p["body"]["type"], p.get("source", "")
        kept = snaps.get("_kept") or 1
        keys = (["motor"] if t == "alertness_motor" else ["ocular"] if t == "alertness_ocular" else
                [f"verbal_{kept}", "verbal_1", "verbal_2"] if t == "alertness_verbal" or src.startswith("verbal") else
                [])
        for k in keys + ["start"]:
            if isinstance(snaps.get(k), tuple):
                return snaps[k][0]
        return None

    def _write_reports(self, casualty_id, packets):
        """The ICD reports (icd.write_reports): exactly the ICD body + the casualty's location, time_ago from the
        observation; saved on the NX's disk with their proof images (2026-11-01: not sent to the DGX). ONE report per
        field: a second one for a field is not made (a debug line says which). The console names them - no JSON."""
        try:
            import icd
            before = len(icd.skipped)
            done = icd.write_reports(casualty_id, packets, image=lambda p: self._image(casualty_id, p))
            if done:                                      # the names only
                names = [b["type"].replace("alertness_", "").replace("evacuation_", "").replace("_", " ")
                         for _, b, _ in done]
                print(f"[report] ICD reports: {', '.join(names)}", flush=True)
            for cid, t, v, src in icd.skipped[before:]:   # (debug: "ICD: " lines are details)
                print(f"[report] ICD: casualty {cid} has a {t} report already - {src or 'a 2nd one'}'s value {v} not "
                      "made (Gate 3: one report per field)", flush=True)
            for name, b, bad in done:
                if bad:
                    print(f"[report] !! {name}: {'; '.join(bad)}", flush=True)
        except Exception as e:
            print(f"[report] !! the reports of casualty {casualty_id} were not made: {e!r}", flush=True)
        try:                                              # the GCS GUI's file (its transmitter sends it; 2026-11-02)
            import icd
            state, text = icd.write_gcs(casualty_id)
            if state == "written":
                print(f"[report] To the GCS: casualty {text}", flush=True)
            elif state == "updated":
                print(f"[report] To the GCS: casualty {text} (more fields)", flush=True)
            elif state == "error":
                print(f"[report] !! Not to the GCS: {text}", flush=True)
        except Exception as e:
            print(f"[report] !! the GCS report of casualty {casualty_id}: {e!r}", flush=True)
        self._collect()                                   # the casualty's folder: its recordings + reports (11-06)

    def _collect(self):
        """Every casualty of this run -> data/casualties/<run>/NN_.../ (collect_casualties.py; 2026-11-06, the user):
        in the background, one at a time (asked again while busy: once more after it). Never raises."""
        c = self._col
        with c["lock"]:
            if c["busy"]:
                c["again"] = True
                return
            c["busy"] = True

        def run():
            try:
                import collect_casualties
                while True:
                    collect_casualties.collect_now()
                    with c["lock"]:
                        if not c["again"]:
                            c["busy"] = False
                            return
                        c["again"] = False
            except Exception as e:
                with c["lock"]:
                    c["busy"] = False
                print(f"[report] !! casualty folders: {e!r}", flush=True)
        threading.Thread(target=run, daemon=True, name="casualty-folders").start()

    def on_icd_bodies(self, bodies, source):
        """Port 9821 (Trauma_Thread.vlm_json): ICD bodies the DGX's VLM sent -> the casualties' reports, as the rover's."""
        import icd
        by = {}
        for b in bodies:
            n = int(b["casualty_id"])
            by.setdefault(n, []).append(icd.packet(n, b["type"], b["value"], time.time() - int(b.get("time_ago") or 0),
                                                   source=f"the DGX ({source})"))
        for n, pk in by.items():
            self._write_reports(n, pk)

    def notify(self, text):
        print(f"[audio] >>> PILOT: {text}", flush=True)
        for fn in self._notify_fns:
            try:
                fn(text)
            except Exception as e:
                print(f"[audio] !! notify failed: {e}", flush=True)

    def start_rc(self):
        """The terminal as the RC (the master): H = HOLD, G = GUIDED, M = MANUAL, Q = quit (= Ctrl-C)."""
        from rc import KEYS_LINE, TerminalRC
        self.rc = TerminalRC(self.bus)
        self.rc.start()
        print(f"[rc] terminal: {KEYS_LINE}", flush=True)

    def _mode(self, state, why=""):
        old, self.state = self.state, state
        print(f"[mode] {old} -> {state}" + (f"  ({why})" if why else ""), flush=True)
        if state == TRAVEL:
            self.done.set()
            if old in (STANDBY, CHANGE) and getattr(self, "cid", None):
                self._casualty_over(self.cid)
        else:
            self.done.clear()

    # ---- a casualty's end on the console: ONE empty line, after its last line (2026-10-22, the user) ----
    def _casualty_over(self, cid):
        """The casualty's flow is over (-> Travel): its empty line now (2026-11-01: no DGX verdict comes back)."""
        self._end_line(cid)
        with self._gcs_lock:                    # its trauma frames still being cropped: copied for GCS_TAIL_S more
            for g in self._gcs_runs.values():
                if cid in g["cids"] and g["until"] is None:
                    g["until"] = time.time() + GCS_TAIL_S

    # ---- the casualty's trauma frames -> ~/images for the GCS GUI (vision trauma on the GCS; 2026-11-02) ----
    def _save_trauma(self, n, items, sent):
        """The trauma frames [(label, frames)] -> the casualty's NX report folder (icd.save_trauma_frames), in the
        background, one label after another (2026-11-04, the user: kept on the NX, sent or not)."""
        items = [(label, frames) for label, frames in items or [] if frames]
        if not items:
            return

        def save():
            import icd
            for label, frames in items:
                icd.save_trauma_frames(n, label, frames, sent)
        threading.Thread(target=save, name="trauma-frames-save", daemon=True).start()

    def _gcs_run(self, n, cid):
        """Casualty n's trauma run is <cid>'s (its run record): its frames are copied as they are cropped."""
        with self._gcs_lock:
            g = self._gcs_runs.setdefault(n, {"cids": [], "until": None})
            if cid not in g["cids"]:
                g["cids"].append(cid)
            g["until"] = None

    def _gcs_sweep(self):
        """Every casualty being watched: its new trauma frames -> ~/images (icd.add_gcs_images; only after its
        report is there). Never raises."""
        if self.trauma is None:
            return
        import icd
        with self._gcs_lock:
            todo = {n: (list(g["cids"]), g["until"]) for n, g in self._gcs_runs.items()}
        for n, (cids, until) in todo.items():
            try:
                items = []
                for cid in cids:
                    for k, seg in enumerate(self.trauma.casualty_crops(cid), 1):
                        items += [(k, seg["label"], f) for f in seg["files"]]
                got = icd.add_gcs_images(n, items)
                if got:
                    print(f"[report] To the GCS: {got} trauma frame(s) of casualty {n}", flush=True)
            except Exception as e:
                print(f"[report] !! the trauma frames of casualty {n} for the GCS: {e!r}", flush=True)
            if until is not None and time.time() > until:
                with self._gcs_lock:
                    if self._gcs_runs.get(n, {}).get("until") == until:
                        self._gcs_runs.pop(n, None)

    def _gcs_watch(self):
        while True:
            time.sleep(GCS_SWEEP_S)
            self._gcs_sweep()

    def _end_line(self, cid):
        """ONE empty line: the casualty's block on the console is over (once per casualty). Through colorize.py
        (TELEOPS_COLORIZE=1) as the hidden line "@@GAP" - it drops empty lines - else an empty line."""
        import os
        with self._finals_lock:
            if cid is None or cid in self._gapped:
                return
            self._gapped.add(cid)
            if self._gap_due == cid:
                self._gap_due = None
        print("@@GAP" if os.environ.get("TELEOPS_COLORIZE") == "1" else "", flush=True)

    def end_due(self):
        """The casualty still waiting for its empty line (the DGX's verdict did not come): now - the next casualty
        starts, or the run stops."""
        if self._gap_due is not None:
            self._end_line(self._gap_due)

    def _vehicle(self, mode):
        """The pipeline sets the mode itself: GUIDED (the casualty is done: the mission drives on) or MANUAL (Change /
        a failure: the teleoperator drives); the vehicle too when MAVROS is up - only while it is still in HOLD (a
        mode the teleoperator chose meanwhile stays: rc.ModeBus.pipeline)."""
        self.bus.pipeline(mode, command=SET_MODE)

    def on_mode(self, new, old=None, source="rc"):
        """A mode CHANGE (the RC or the terminal). HOLD moves the flow on (a casualty / its next angle) - unless the
        mission says it is at no casualty (_at_casualty: an E-STOP); GUIDED in Change ends the casualty's angles (the
        teleoperator sent the rover on)."""
        if new != ASSESS_MODE:
            self._left_assess = time.monotonic()
        if new == GUIDED_MODE and self.state == CHANGE:
            if self._busy.acquire(blocking=False):
                threading.Thread(target=self._no_more_angles, daemon=True).start()
            return
        if new != ASSESS_MODE:
            if self._busy.locked():
                print(f"[audio] {new} during {self.state}: what runs finishes first", flush=True)
            return
        if not self._busy.acquire(blocking=False):
            print(f"[audio] {ASSESS_MODE} while {self.state} is still busy - ignored", flush=True)
            return
        step = self._next_angle if self.state == CHANGE else self._assess
        since = max(time.monotonic() - 0.3, self._left_assess)    # (the mission may answer a moment before us)
        threading.Thread(target=self._at_casualty, args=(step, since), daemon=True).start()

    # ---- the mission's casualty id (TELEOPS_HOLD_SPEC.md 2 + 3, 2026-10-23) ----
    def attach_mission(self, node):
        """/mission/assess_target (casualty_orbit6, through the bridge) -> on_target."""
        from std_msgs.msg import Int32
        node.create_subscription(Int32, MISSION_TARGET_TOPIC, lambda m: self.on_target(m.data), 10)
        self.mission = True

    def on_target(self, value):
        with self._target_cv:
            self._target = (int(value), time.monotonic())
            self._target_cv.notify_all()

    def _mission_target(self, since):
        """The mission's casualty for the HOLD that came at `since`: the first /mission/assess_target from then on, waited
        for up to MISSION_WAIT_S. None: no mission (nothing came, or no MAVROS / no subscription: nothing to wait for)."""
        from checks import mavros_up
        if not self.mission or not mavros_up(MAVROS_STATE_TOPIC):
            return None
        end = time.monotonic() + MISSION_WAIT_S
        with self._target_cv:
            while True:
                v, t = self._target
                if v is not None and t >= since:
                    return v
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._target_cv.wait(left)

    def _at_casualty(self, step, since):
        """The trigger came: first the mission's casualty (/mission/assess_target). 0 = the mission names none: since
        2026-10-24 (the user) every HOLD runs anyway, with this run's own number - also an E-STOP / a failsafe's HOLD,
        and the GUIDED set after it lets the mission drive off. Nothing from the mission: this run's own number, with a
        warning. Then the step (a new casualty / the next angle, which keeps its casualty's id). The casualty's
        location is read first: at the trigger (2026-11-01, the user; angle 2 keeps its casualty's)."""
        if self.state != CHANGE:
            self._trigger_loc = self._location_now()
        try:
            target = self._mission_target(since)
        except Exception as e:
            print(f"[audio] !! the mission's casualty id: {e!r}", flush=True)
            target = None
        if target == 0:                                 # 2026-10-24, the user: EVERY HOLD runs the pipeline (no 6 m
            print(f"[audio] {ASSESS_MODE}: the mission names no casualty - Stand-By anyway, this run's own number",
                  flush=True)                           # condition) - an E-STOP too, and its GUIDED after drives on
            target = None
        elif target is None and self.mission and self.state != CHANGE:
            from checks import mavros_up
            if mavros_up(MAVROS_STATE_TOPIC):
                print(f"[audio] !! no casualty id from the mission ({MISSION_TARGET_TOPIC}) in {MISSION_WAIT_S:g} s - "
                      "this run's own number", flush=True)
        self.mission_id = target if self.state != CHANGE else None
        step()

    def assess_now(self):
        """Run one assessment in the calling thread (--bypass / --test: Stand-By now)."""
        self._busy.acquire()
        self._trigger_loc = self._location_now()
        self._assess()

    def _assess(self):
        self.end_due()                                  # the casualty before: its block ends before this one starts
        self._lights(1)                                 # the flag lights: the pipeline at work (2026-11-06: was 2)
        try:
            (self._assess_verbal_first if VERBAL_FIRST else self._assess_flow)()
        finally:
            self._lights(2)                             # done, failed or angle 2 next: the rover moves again (was 1)

    def _lights(self, n):
        """The Cube's flag lights (location.lights; 2026-11-05, the user; 1 and 2 swapped 2026-11-06): 2 moving, 1 from
        the casualty's HOLD to its last recording (the pipeline at work), 3 until the report. Never raises, never
        waits."""
        try:
            import location
            location.lights(n)
        except Exception as e:
            print(f"[lights] !! {e!r}", flush=True)

    def _assess_flow(self):
        """The casualty flow (casualty_flow.py, CASUALTY_FLOW_PLAN.md): posture -> the motor / verbal rounds, 2 s apart ->
        the verdict. The trauma frames go to the DGX as they are known (the run closes with the motor verdict); no
        angle clips, no Change: -> Travel."""
        from casualty_flow import CasualtyFlow
        flow = None
        try:
            self.n_casualty = self._new_id()
            cid, cas = self.runner.new_casualty()
            self.cid, self.cas, self.angle = cid, cas, 0
            timings.set_casualty(cid)             # what is timed from now on is this casualty's
            self._mode(STANDBY, f"casualty {self.n_casualty}")
            tasks = " + ".join(t for t, on in (("motor", MOTOR), ("audio", AUDIO), ("audio (DUMMY)", AUDIO_DUMMY))
                               if on) or "no tasks"
            print(f"\n[audio] ===== casualty #{self.n_casualty} ({cid}): {tasks} =====  -> {cas}", flush=True)
            t0, m0 = time.time(), time.monotonic()
            if self.trauma is not None:           # the eyes (its windows open in the flow) and the run's ICD id
                self.trauma.ocular_casualty(Path(cas) / "raw" / "ocular", cid)
                self.trauma.ctl.casualty_meta = dict(casualty=cid, casualty_id=self.n_casualty,   # -> run record:
                                                     **icd_meta(self.n_casualty))   # the DGX's reports as these
                self._gcs_run(self.n_casualty, cid)
            # (no camera feed over the whole casualty since 2026-10-21, the user: only each step's own recording -
            #  the posture / response / eye-window videos and the takes; the old order still keeps its 25 s feed)
            flow = CasualtyFlow(self.runner, self.trauma, cas, cid, m0,
                                audio="real" if AUDIO else "dummy" if AUDIO_DUMMY else None, motor=MOTOR,
                                wavs=self.wavs, support=self.support, dummy_sec=DUMMY_AUDIO_SEC,
                                hold_run=self.trauma is not None,   # the run closes after the verdict (or angle 2)
                                snap=self.snap,                     # IRIS: the proof frames, when each feed starts
                                hold_frames=self.trauma is not None)   # 2026-11-04: the frames wait for the verbal
            out = flow.run()
            self._lights(3)                       # every recording done: until the report
            motor = out["motor"]
            if AUDIO:
                audio = audio_result(self.runner)
            elif AUDIO_DUMMY:
                audio = dict(verbal_alertness="DUMMY", injury_regions=[], injury_types=[], attempts=[])
            else:                                 # --skip-audio
                print("[audio] audio task SKIPPED (--skip-audio)", flush=True)
                audio = dict(verbal_alertness="BYPASSED", injury_regions=[], injury_types=[], attempts=[])
            # the verbal result is in: the vision trauma only when it is not NORMAL (2026-11-04, the user) - the frames
            # kept back go to the DGX now, or are dropped (said ONCE, here; the takes no longer say it)
            vis, vis_text = vision_due(audio)
            flow.release(vis, "verbal " + str(audio.get("verbal_alertness") or "-"))
            self._save_trauma(self.n_casualty, flow.kept, vis)   # kept on the NX beside its reports (sent or not)
            print(f"[audio] Trauma: {vis_text}", flush=True)
            t_ok = trauma_done(audio, motor, None)
            # a 2nd angle (2026-10-31, the user: only verbal + motor ABSENT and lying; --trauma: always) after
            # the verdict (2026-10-22, the user): Change, the pilot drives to it, HOLD -> its frames join this run
            a2, a2_why = angle2_due(audio, motor)   # 2026-10-31: only verbal + motor ABSENT and lying (--trauma: all)
            more = (self.trauma is not None and self.runner.motor_models is not None
                    and (FORCE_TRAUMA or (ANGLE2 and a2))          # 2026-11-04: the rule only with --angle2
                    and self.trauma.cfg.trauma_angles > 1)
            # the eyes: ONE vote over every window, made when no more frames come (2026-10-22, the user). No 2nd angle:
            # now. A 2nd angle: its window joins this one first - no partial vote / line / report here (_after_angle)
            ocular = self.trauma.ocular_result(final=True) if self.trauma is not None and not more else None
            t_ocular = time.time() if ocular is not None else None
            if ocular is not None:
                flow.tl(f"ocular: {ocular['ocular_alertness']}")
            with timings.timer("casualty", "'Recording completed.' (speaker)"):
                self.runner.announce_done()
            o_ok = occular_done(None, ocular)
            report = trauma_report(audio) if t_ok else None   # the injuries the casualty named (Report prints it)
            prio = priority_of(audio, motor)      # priority.py: the motor; NORMAL -> the legs (2026-11-03, the user)
            n_frames = sum(flow.frames_sent.values())
            total = round(time.time() - t0, 1)
            flow.tl("verdict")
            self.runner.write_decision(cas, dict(
                casualty=cid, flow="casualty flow (CASUALTY_FLOW_PLAN.md)", verbal_alertness=audio["verbal_alertness"],
                injury_regions=audio["injury_regions"], injury_types=audio["injury_types"],
                motor_alertness=motor and motor["motor_alertness"], motor_reason=motor and motor["reason"],
                ocular_alertness=ocular and ocular["ocular_alertness"],
                trauma_done=t_ok, occular_done=o_ok, trauma_frames=flow.frames_sent, trauma_report=report,
                trauma_angle_2=more, evacuation_priority=prio, total_s=total,
                timeline=[dict(step=w, t=t) for w, t in flow.tl.events], motor_rounds=out["rounds"],
                posture=out["posture"], audio=audio, motor=motor, ocular=ocular))
            try:                                  # the run folder's run.json (run_store.py)
                import run_store
                run_store.add_casualty(dict(
                    casualty=cid, folder=str(cas).replace("/data/", "data/", 1),    # ~/teleops/data/...
                    verbal_alertness=audio["verbal_alertness"],
                    injury_regions=audio["injury_regions"], injury_types=audio["injury_types"],
                    transcripts=[a.get("transcript") for a in audio.get("attempts") or []],
                    faces=[a.get("face_xy") for a in audio.get("attempts") or []],
                    motor_alertness=motor and motor["motor_alertness"], motor_reason=motor and motor["reason"],
                    ocular_alertness=ocular and ocular["ocular_alertness"],
                    trauma_frames=n_frames, trauma_report=report,
                    evacuation_priority=prio["value"], total_s=total))
            except Exception as e:
                print(f"[audio] !! run.json: {e}", flush=True)
            timings.add("casualty", "assessment (HOLD -> verdict)", time.time() - t0)
            print(f"[audio] Assessed in {total:.0f} s" + (f"  ·  next: angle 2 ({'--trauma' if FORCE_TRAUMA and not a2 else a2_why})"
                                                          if more else ""),   # ("Trauma:
                  flush=True)                                                                        # NEEDED" was said)
            o_from = ", ".join(w.get("window") or f"angle {w['angle']}" for w in (ocular or {}).get("angles") or []) or None
            # when each result was observed (the ICD reports' time_ago): the kept take's end, the motor evidence, the
            # last eye frame with a face. The eyes' windows are over: their report is final now (no more frames come)
            self._report(cid, cas, audio, motor, ocular, prio, report, t0,
                         audio.get("observed_at") or flow.t_audio or t0,
                         flow.t_motor_seen or flow.t_motor or t0,
                         t_ocular=(ocular or {}).get("observed_at") or t_ocular, ocular_from=o_from,
                         trauma_by="the DGX judges the trauma frames" if vis else "the verbal answer",
                         ocular_final=not more, frames=n_frames)
            self._lights(2)                       # the report is written: moving
            self._organize(cas, cid)
            if more:                                      # the posture view was angle 1: -> Change, the pilot drives to
                self.angle = 1                            # angle 2 and switches HOLD (_next_angle_flow)
                self._after_angle()
                return
            if self.trauma is not None:                   # no more frames: the run closes (-> the DGX's final verdict)
                self.trauma.close_casualty(f"{cid}: " + ("the frames sent" if vis else "no vision trauma (verbal NORMAL)"))
            self.notify("casualty assessed")
            self._vehicle(GUIDED_MODE)
            self._mode(TRAVEL, "casualty assessed")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[audio] !! assessment failed: {e}", flush=True)
            if flow is not None:                  # frames kept back: the verbal result never came -> the DGX judges
                try:
                    flow.release(True, "assessment failed")
                    self._save_trauma(self.n_casualty, flow.kept, True)
                except Exception as e2:
                    print(f"[audio] !! trauma frames after the failure: {e2!r}", flush=True)
            if self.trauma is not None:           # the frames sent so far: their run closes with them
                self.trauma.close_casualty(f"{self.cid}: assessment failed")
                self.trauma.ocular_close()
            self._vehicle(MANUAL_MODE)
            self._mode(TRAVEL, "assessment failed")
        finally:
            self._busy.release()

    def _assess_verbal_first(self):
        """--verbal-first: the old order (2 takes -> the motor task -> the verdict -> the angle clips + Change)."""
        clip = sender = None
        try:
            self.n_casualty = self._new_id()
            cid, cas = self.runner.new_casualty()
            self.cid, self.cas, self.angle = cid, cas, 0
            timings.set_casualty(cid)             # what is timed from now on is this casualty's
            self._mode(STANDBY, f"casualty {self.n_casualty}")
            tasks = " + ".join(t for t, on in (("audio", AUDIO), ("audio (DUMMY)", AUDIO_DUMMY),
                                               ("motor", MOTOR)) if on) or "no tasks"
            print(f"\n[audio] ===== casualty #{self.n_casualty} ({cid}): {tasks} =====  -> {cas}",
                  flush=True)
            t0 = time.time()
            self.snap("start")                    # IRIS: the proof frame (angle 1, the audio task start here)
            if self.trauma is not None:           # angle 1's clip, beside the tasks (the ocular task reads it too)
                self.trauma.ocular_casualty(Path(cas) / "raw" / "ocular", cid)
                clip = self.trauma.clip_start()
                print(f"[extract] angle 1: {self.trauma.cfg.clip_sec:g}s clip recording beside the tasks",
                      flush=True)
                # crop streaming from the first frames: when the clip ends (clip_sec after HOLD) it opens the
                # casualty's run and goes to the gallery, so its crops are on the server for the DGX DURING the
                # tasks - not after the verdict (that was 2.5 min later). No trauma needed: the run closes with it.
                self.trauma.ctl.casualty_meta = dict(casualty=cid, casualty_id=self.n_casualty,   # -> run record:
                                                     **icd_meta(self.n_casualty))   # the DGX's reports as these
                self._gcs_run(self.n_casualty, cid)
                sender = threading.Thread(target=self.trauma.add_clip, args=(clip, f"angle 1, {cid}"),
                                          daemon=True, name="angle1")
                sender.start()
            rec = threading.Thread(target=self.feed.record, args=(self.src,), daemon=True)
            rec.start()
            audio = None
            if AUDIO_DUMMY:
                with timings.timer("casualty", "audio task (dummy)"):
                    audio = dummy_audio(self.runner)
            elif AUDIO:
                with timings.timer("casualty", "audio: 2 x (prompt + record)"):
                    Audio_Thread(self.runner, cas, wavs=self.wavs)   # returns after the 2nd recording
            else:                                 # --bypass-audio: trauma comes from the angles
                print("[audio] audio task SKIPPED (--skip-audio)", flush=True)
                audio = dict(verbal_alertness="BYPASSED", injury_regions=[], injury_types=[],
                             attempts=[])
            t_audio = time.time()                 # the verbal assessment's time (ICD time_ago)
            motor = None
            if MOTOR:
                self.snap("motor")
                with timings.timer("casualty", "motor task"):
                    motor = motor_task(self.runner, cas, cid, support=self.support)
            t_motor = time.time()
            self._lights(3)                       # the takes + the motor task recorded: until the report
            if audio is None:                     # the takes were processed while the motor task ran
                with timings.timer("casualty", "audio: waiting for the takes' processing"):
                    audio = audio_result(self.runner)
            ocular = self.trauma.ocular_result() if self.trauma is not None else None   # angle 1's clip (eyes)
            with timings.timer("casualty", "'Recording completed.' (speaker)"):
                self.runner.announce_done()
            self.feed.stop.set()                  # the tasks are done: no waiting out the rest of FEED_SEC
            rec.join()
            frames = self.feed.frames()
            from checks import save_frames
            with timings.timer("casualty", "saving the feed images"):
                save_frames(frames, "audio", cid)          # <run>/images/audio_feed/
            if len(frames) == 0:
                print("[audio] !! WARNING: the feed is EMPTY - camera not delivering; the trauma / "
                      "occular checks run without frames", flush=True)
            t_ok, o_ok = trauma_done(audio, motor, frames), occular_done(frames, ocular)
            trauma = FORCE_TRAUMA or angle2_due(audio, motor)[0] or (OCCULAR_MUST and not o_ok)   # (2026-10-31)
            report = trauma_report(audio) if t_ok else None   # the injuries the casualty named (Report prints it)
            prio = priority_of(audio, motor)      # priority.py: the motor; NORMAL -> the legs (2026-11-03, the user)
            self.runner.write_decision(cas, dict(
                casualty=cid, verbal_alertness=audio["verbal_alertness"],
                injury_regions=audio["injury_regions"], injury_types=audio["injury_types"],
                motor_alertness=motor and motor["motor_alertness"], motor_reason=motor and motor["reason"],
                ocular_alertness=ocular and ocular["ocular_alertness"],
                trauma_done=t_ok, occular_done=o_ok, trauma=trauma, trauma_forced=FORCE_TRAUMA, trauma_report=report,
                evacuation_priority=prio, feed_frames=len(frames),
                total_s=round(time.time() - t0, 1), audio=audio, motor=motor, ocular=ocular))
            try:                                  # the run folder's run.json (run_store.py)
                import run_store
                run_store.add_casualty(dict(
                    casualty=cid, folder=str(cas).replace("/data/", "data/", 1),    # ~/teleops/data/...
                    verbal_alertness=audio["verbal_alertness"],
                    injury_regions=audio["injury_regions"], injury_types=audio["injury_types"],
                    transcripts=[a.get("transcript") for a in audio.get("attempts") or []],
                    faces=[a.get("face_xy") for a in audio.get("attempts") or []],
                    motor_alertness=motor and motor["motor_alertness"], motor_reason=motor and motor["reason"],
                    ocular_alertness=ocular and ocular["ocular_alertness"],
                    trauma=trauma, trauma_forced=FORCE_TRAUMA, trauma_report=report,
                    evacuation_priority=prio["value"], total_s=round(time.time() - t0, 1)))
            except Exception as e:
                print(f"[audio] !! run.json: {e}", flush=True)
            timings.add("casualty", "assessment (HOLD -> verdict)", time.time() - t0)
            print(f"[audio] ==> VERBAL {audio['verbal_alertness']} | MOTOR "
                  f"{motor and motor['motor_alertness']} | trauma done {t_ok}, occular done {o_ok} "
                  f"(must {OCCULAR_MUST}) -> {'TRAUMA' if trauma else 'finished'}"
                  f"{' (--trauma: forced)' if FORCE_TRAUMA else ''}  "
                  f"({time.time() - t0:.0f}s, {cas}/decision.json)", flush=True)
            # the eyes' report: now when no other angle follows; else at the last angle (the trauma inference)
            self._report(cid, cas, audio, motor, ocular, prio, report, t0, audio.get("observed_at") or t_audio, t_motor,
                         t_ocular=(ocular or {}).get("observed_at"), ocular_final=not trauma or self.trauma is None)
            self._lights(2)                       # the report is written: moving
            self._organize(cas, cid)
            if not trauma:
                if sender is not None:            # angle 1 went to the DGX already: its run closes with it alone
                    sender.join()
                    self.trauma.close_casualty(f"{cid}: no trauma needed, angle 1 only")
                    clip = None
                if self.trauma is not None:       # the eyes: angle 1 was the only angle
                    self.trauma.ocular_close()
                self.notify("casualty assessed - no trauma needed")
                self._vehicle(GUIDED_MODE)
                self._mode(TRAVEL, "no trauma")
                return
            if self.trauma is None:               # --skip-trauma / --bypass without --trauma
                self.notify("trauma needed, but Trauma_Thread is off here - no angles recorded")
                self._vehicle(GUIDED_MODE)
                self._mode(TRAVEL, "Trauma_Thread off")
                return
            sender.join()                         # angle 1: sent when its clip ended (above)
            clip, self.angle = None, 1
            self._after_angle()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[audio] !! assessment failed: {e}", flush=True)
            if clip is not None and sender is not None:   # angle 1 was sent: its run closes with what it has
                sender.join(clip.seconds + 5)
                self.trauma.close_casualty(f"{self.cid}: assessment failed")
            if self.trauma is not None:
                self.trauma.ocular_close()
            self._vehicle(MANUAL_MODE)
            self._mode(TRAVEL, "assessment failed")
        finally:
            self._busy.release()

    def _next_angle_flow(self):
        """Casualty flow, Change -> HOLD (trauma needed, 2026-10-22): angle k of the same casualty - from the HOLD on
        (the pilot has stopped: never while the rover moves), TRAUMA_FEED_DURATION s (--trauma-feed, 10) of camera
        through the pose model, a countdown on the console -> the frames where it sees the most of the body, cropped to
        the person -> the casualty's trauma run (the DGX), with an eye window beside it (OCULAR_MIN_S). The last angle
        closes the run: the DGX's verdict, the ocular report over every window (_after_angle)."""
        try:
            from casualty_flow import OCULAR_MIN_S
            k = self.angle + 1
            self._mode(STANDBY, f"angle {k} of {self.cid}")
            opened = time.monotonic()
            self.trauma.ocular_window(f"angle {k}", lambda: opened, min_s=OCULAR_MIN_S)
            import countdown
            secs, recorded = self.runner.trauma_feed_s, threading.Event()
            countdown.start(secs, "Recording", tag="trauma", until=recorded, end_text=f"Angle {k} recorded")
            with timings.timer("casualty", f"angle {k} (HOLD -> frames sent)"):
                try:
                    frames, nobody = self.runner.angle_frames(secs)
                finally:
                    recorded.set()
            self._lights(3)
            if nobody and frames:
                print(f"[motor] !! angle {k}: no person box - the whole frames go to the DGX", flush=True)
            if frames:
                self.trauma.add_frames(f"angle {k}", frames, source=f"angle {k}, {self.cid}")
                self._save_trauma(self.n_casualty, [(f"angle {k}", frames)], True)
            print(f"[audio] Angle {k}: {len(frames)} trauma frame(s) to the DGX"
                  + ("" if frames else " - no camera frame came"), flush=True)
            self.angle = k
            self._after_angle()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[audio] !! angle failed: {e}", flush=True)
            self._vehicle(MANUAL_MODE)
            self._mode(CHANGE, f"angle failed - {ASSESS_MODE} to try again")
        finally:
            self._busy.release()

    def _next_angle(self):
        """Change -> HOLD: the camera again (the flag lights: 1 recording, 3 its frames out, then 2 moving)."""
        self._lights(1)
        try:
            self._next_angle_run()
        finally:
            self._lights(2)

    def _next_angle_run(self):
        """Change -> HOLD: the camera again. The casualty flow: _next_angle_flow; the old order (--verbal-first): angle
        k's clip -> the gallery."""
        if not VERBAL_FIRST:
            return self._next_angle_flow()                # (it releases _busy itself)
        try:
            import countdown
            k = self.angle + 1
            self._mode(STANDBY, f"angle {k} of {self.cid}")
            rec = self.trauma.clip_start()
            with timings.timer("casualty", f"angle {k} (HOLD -> clip recorded)"):
                countdown.countdown(self.trauma.cfg.clip_sec, "Recording", tag="trauma",
                                    end_text=f"Angle {k} recorded")
                self._lights(3)
                self.trauma.add_clip(rec, f"angle {k}, {self.cid}")
            self.angle = k
            self._after_angle()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[audio] !! angle failed: {e}", flush=True)
            self._vehicle(MANUAL_MODE)
            self._mode(CHANGE, f"angle failed - {ASSESS_MODE} to try again")
        finally:
            self._busy.release()

    def _report(self, cid, cas, audio, motor, ocular, prio, verbal_report, t0, t_audio, t_motor, t_ocular=None,
                ocular_from=None, trauma_by=None, ocular_final=True, frames=None):
        """The casualty's REPORT (Report + Priority components, coloured; report.py), its Gate 3 ICD reports
        (~/teleops/reports/casualty_NN/, one file per prediction: _write_reports) and <casualty>/icd_assessment.json
        (icd.py; nothing is POSTed here). t_audio / t_motor / t_ocular: when each was observed (time_ago); the
        priority's time = the latest of the alertness it rests on. ocular_final=False: other angles follow - the eyes'
        report waits for the last one (_ocular_update, at the trauma inference). frames: how many trauma frames went
        to the DGX (None: not counted). Motor NORMAL and the legs not known from the answer (2026-11-03, the user): the
        priority waits for the DGX's trauma verdict (_prio_hold -> on_dgx_legs / PRIO_WAIT_S)."""
        try:
            import icd
            from report import casualty_report
            lazy = None
            failed = verbal_failed(audio)
            if failed:                                    # nothing recorded: NOT TESTABLE, no Lazy Assessment
                audio = dict(audio, verbal_alertness="NOT_TESTABLE")
                prio = priority_of(audio, motor)
                print(f"[report] Verbal task failed ({failed}): NOT TESTABLE, no Lazy Assessment", flush=True)
            elif lazy_due(audio.get("verbal_alertness")):  # ABSENT or NOT TESTABLE: the Lazy Assessment decides
                lazy = dict(cid=cid, cas=cas, n=self.n_casualty, label=self._label(), audio=audio, motor=motor,
                            seen=seen_on_rover(audio, motor, ocular), t_audio=t_audio, t_motor=t_motor,
                            since=time.time())
                lazy["now"] = {}                    # decided now, on the rover's own detections (2026-11-01, the
                                                    # user: nothing comes back from the DGX)
                if "now" in lazy:                         # decided now: the verbal + the priority from it, as usual
                    final, why = lazy_verdict(lazy["seen"], lazy["now"] or None)
                    lazy.update(final=final, why=why)
                    audio = dict(audio, verbal_alertness=final)
                    prio = priority_of(audio, motor)
                    self._lazy_line(final, why)
                    self._lazy_save(lazy, prio)
            clip = self.trauma.cfg.clip_sec if self.trauma is not None else 0
            seen = [t for t, lab, table in ((t_audio, audio.get("verbal_alertness"), icd.VERBAL),
                                            (t_motor, motor and motor.get("motor_alertness"), icd.MOTOR))
                    if t is not None and table.get(icd.norm(lab)) is not None]
            self.snaps.setdefault(self.n_casualty, {})["_kept"] = audio.get("kept_attempt")
            lines, packets = casualty_report(self.n_casualty, cid, audio, motor, ocular, prio, verbal_report,
                                             label=self._label(),
                                             t_ocular=t_ocular if t_ocular is not None else t0 + clip,
                                             t_audio=t_audio, t_motor=t_motor,
                                             t_verdict=max(seen) if seen else time.time(),
                                             ocular_from=ocular_from or "angle 1",
                                             trauma_by=trauma_by or "the DGX judges the trauma angles")
            waiting = lazy is not None and "now" not in lazy
            if waiting:                                   # the verbal + the priority (it rests on the verbal) wait
                from report import SEP
                lines = [x for x in lines if x[0] != "Priority"] + [
                    ("Report", "Verbal: " + icd.mark("yellow", "ABSENT or NOT TESTABLE") + f"{SEP}Lazy Assessment "
                     "after the trauma verdict", False),
                    ("Priority", "Evacuation priority: " + icd.mark("grey", "after the Lazy Assessment"), False)]
                packets = [p for p in packets if p["body"]["type"] not in ("alertness_verbal", "evacuation_priority")]
            elif lazy is not None:                        # its reports say how it was decided (server.py, IRIS)
                for p in packets:
                    if p["body"]["type"] == "alertness_verbal":
                        p["source"] = f"Lazy Assessment: {lazy['why']}"
            elif failed:
                for p in packets:
                    if p["body"]["type"] == "alertness_verbal":
                        p["source"] = f"verbal task failed: {failed}"
            legs_wait = not waiting and self._legs_due(prio, frames)
            if legs_wait:                                 # motor NORMAL, the legs from the DGX: the priority waits
                from report import SEP
                lines = [x for x in lines if x[0] != "Priority"] + [
                    ("Priority", "Evacuation priority: " + icd.mark("grey", "after the DGX's trauma verdict")
                     + f"{SEP}the legs", False)]
                packets = [p for p in packets if p["body"]["type"] != "evacuation_priority"]
            for comp, text, _ in lines:
                print(f"[{comp.lower()}] {text}", flush=True)
            self._write_reports(self.n_casualty, [p for p in packets
                                                  if ocular_final or p["body"]["type"] != "alertness_ocular"])
            from report import nx_report                  # the rover's half of the FINAL REPORT
            self._final_nx(cid, cas, nx_report(self.n_casualty, cid, lines, packets, audio, motor, ocular, prio,
                                               verbal_report),
                           inputs=(self.n_casualty, audio, motor, prio, verbal_report, t_audio, t_motor))
            if legs_wait:
                self._prio_hold(dict(cid=cid, cas=cas, n=self.n_casualty, label=self._label(), audio=audio,
                                     motor=motor, t_audio=t_audio, t_motor=t_motor,
                                     t_verdict=max(seen) if seen else time.time(), since=time.time()))
        except Exception as e:                            # the report never stops the casualty flow
            print(f"[report] !! the casualty report failed: {e!r}", flush=True)

    # ---- the FINAL REPORT (2026-10-21): this casualty's results + the DGX's trauma verdict, once both are in ----
    def _final_nx(self, cid, cas, nx, inputs=None):
        """The rover's half: kept here (2026-11-01, the user: the NX's report is not shared - nothing of it goes into
        the trauma run record, and no DGX half comes back)."""
        rid, nx_lazy = None, False
        with self._finals_lock:
            f = self.finals.setdefault(cid, {})
            first = f.get("nx") is None
            f.update(nx=nx, cas=cas, rid=rid)
            if inputs is not None:
                f["inputs"] = inputs
            go = f.get("dgx") is not None                # (written again when the rover's half changes: the eyes)
            waiting = "dgx_run" in f and first           # the DGX's verdict came before this one: its reports now,
        if waiting:                                      # after the casualty's own (the OR, the casualty's first)
            self._trauma_reports(f["dgx_run"], f["dgx"])
        if nx_lazy:                                      # a Lazy Assessment waiting for a verdict that never comes
            self._lazy_decide(cid, None)
        if go:
            self._final_files(cid)

    def on_dgx_verdict(self, run, payload):
        """Trauma_Thread port 9821: the DGX's trauma verdict of a casualty's run (the DGX receiver sends it) -> its ONE
        line ("Trauma (DGX): ..."), its trauma_<region> reports. Nothing the console showed already is shown again
        (2026-10-22, the user: no prediction / decision twice - there is no FINAL REPORT on the console); the casualty's
        files get both halves (_final_files) once its own verdict is in too.
        The trauma is the OR of the two (2026-10-23 noon, the user): the injuries the casualty named AND the DGX's (it
        judges the main feed and the angles whatever the answer said); a region both name keeps the casualty's (one
        report per field, the first stays). So the DGX's reports are made only AFTER the casualty's verdict (its named
        injuries): a DGX verdict that comes first waits for it (_final_nx)."""
        cid = payload.get("casualty") or (run or {}).get("casualty")
        with self._finals_lock:
            f = self.finals.setdefault(cid or payload.get("run_id"), {})
            if f.get("dgx") is not None:                  # the DGX posted it again (a retry): in already
                return
            f["dgx"] = payload
            go = cid is not None and f.get("nx") is not None
        from report import SEP
        first = (payload.get("lines") or [["Report", "Trauma (DGX): in"]])[0]
        late = cid in self._gapped                        # its block is over (the next casualty is on): say whose
        who = ((f.get("nx") or {}).get("label") or f"casualty {payload.get('casualty_id')}") if late else None
        print(f"[report] {first[1]}" + (f"{SEP}{who}" if who else ""), flush=True)
        self._lazy_decide(cid, payload)                   # its verbal ABSENT / NOT TESTABLE waited for this verdict
        if go:                                            # the casualty's own reports are made: the DGX's join them
            self._trauma_reports(run, payload)            # -> "ICD reports: trauma ..."
        else:                                             # before the casualty's verdict: they wait (_final_nx)
            with self._finals_lock:
                f["dgx_run"] = run
        if go:
            self._final_files(cid)
        if self._gap_due == cid:                          # its last line: the casualty's block ends
            self._end_line(cid)

    # ---- the Lazy Assessment (2026-10-24, the user): the verbal ABSENT / NOT TESTABLE decided with the trauma ----
    def _lazy_line(self, final, why):
        import icd
        from report import SEP, word
        print("[report] Verbal: " + icd.colored("alertness_verbal", icd.VERBAL.get(final), word(final))
              + f"{SEP}Lazy Assessment{SEP}{why}", flush=True)

    def _lazy_decide(self, cid, dgx, late=""):
        """A Lazy Assessment that waited (_report) -> decided now: with the DGX's trauma verdict (dgx) or without it
        (None: no frames went / it did not come / the run ended). Its line, the casualty's verbal + priority reports,
        its files; the FINAL REPORT's rover half gets them too."""
        with self._finals_lock:
            lazy = self._lazy.pop(cid, None)
        if lazy is None:
            return
        try:
            import icd
            from report import casualty_report
            final, why = lazy_verdict(lazy["seen"], dgx)
            why += late
            motor, audio = lazy["motor"], dict(lazy["audio"], verbal_alertness=final)
            prio = priority_of(audio, motor, dgx)
            lazy.update(final=final, why=why)
            self._lazy_line(final, why)
            n, t_audio = lazy["n"], lazy["t_audio"]
            seen = [t for t in (t_audio, lazy["t_motor"]) if t is not None]
            lines, packets = casualty_report(n, cid, audio, motor, None, prio, None, label=lazy["label"],
                                             t_audio=t_audio, t_motor=lazy["t_motor"],
                                             t_verdict=max(seen) if seen else time.time())
            for comp, text, _ in lines:                   # the priority now (it rests on the verbal)
                if comp == "Priority":
                    print(f"[priority] {text}", flush=True)
            packets = [p for p in packets if p["body"]["type"] in ("alertness_verbal", "evacuation_priority")]
            for p in packets:
                if p["body"]["type"] == "alertness_verbal":
                    p["source"] = f"Lazy Assessment: {why}"
            self._write_reports(n, packets)
            self._lazy_save(lazy, prio)
            with self._finals_lock:                       # the FINAL REPORT's rover half: the decided values
                nx = (self.finals.get(cid) or {}).get("nx")
                if nx is not None:
                    nx["alertness"] = dict(nx.get("alertness") or {}, verbal=final)
                    nx["priority"] = {k: prio.get(k) for k in ("value", "level", "rule", "rules", "gaps")}
                    nx["packets"] = list(nx.get("packets") or []) + packets
                    pr = [[c, t] for c, t, _ in lines if c == "Priority"]
                    nx["lines"] = [x for x in nx.get("lines") or [] if x[0] != "Priority"] + pr[:1]
                    nx["rule_lines"] = pr[1:]
                    nx["lazy_assessment"] = dict(verbal=final, why=why)
        except Exception as e:
            print(f"[report] !! the Lazy Assessment of {cid} failed: {e!r}", flush=True)

    def _lazy_save(self, lazy, prio):
        """The decided verbal + its priority into the casualty's decision.json and run.json."""
        try:
            p = Path(lazy["cas"]) / "decision.json"
            d = json.loads(p.read_text()) if p.is_file() else {}
            d.update(verbal_alertness_final=lazy["final"], lazy_assessment=dict(verbal=lazy["final"], why=lazy["why"]),
                     evacuation_priority=prio)
            self.runner.write_decision(lazy["cas"], d)
        except Exception as e:
            print(f"[report] !! the Lazy Assessment was not saved in decision.json: {e!r}", flush=True)
        try:
            import run_store
            run_store.update_casualty(lazy["cid"], verbal_alertness_final=lazy["final"], lazy_assessment=lazy["why"],
                                      evacuation_priority=prio["value"])
        except Exception as e:
            print(f"[report] !! the Lazy Assessment was not saved in run.json: {e!r}", flush=True)

    # ---- the priority's legs from the DGX (2026-11-03, the user): motor NORMAL and the answer named no injuries ----
    def _legs_due(self, prio, frames):
        """Does this priority wait for the DGX's trauma verdict? Motor NORMAL (the user's rule), the legs not known from
        the verbal answer, a DGX (--ip) and trauma frames sent (frames None: not counted - assumed sent)."""
        inp = (prio or {}).get("inputs") or {}
        return bool(self.dgx and inp.get("motor") == "NORMAL" and "legs" in inp and inp["legs"] is None
                    and frames != 0)

    def _prio_hold(self, w):
        """The casualty's priority waits for its DGX verdict (port 9821, on_dgx_legs; PRIO_WAIT_S at most after the
        casualty is done). A verdict that came already: decided now."""
        with self._finals_lock:
            early = self._dgx_early.pop(w["cid"], None)
            if early is None:
                self._prio_wait[w["cid"]] = w
        if early is not None:
            self._prio_decide(w, early)

    def on_dgx_legs(self, run, payload):
        """Trauma_Thread port 9821: the DGX's trauma verdict of a casualty's run -> ONLY its priority, when that waits for
        the legs (2026-11-03). Nothing else is taken from it: the DGX writes its own trauma reports (2026-11-01)."""
        cid = (payload or {}).get("casualty") or (run or {}).get("casualty")
        if not cid:
            return
        with self._finals_lock:
            w = self._prio_wait.pop(cid, None)
            if w is None:                                 # not waiting (yet): kept in case its report comes after
                self._dgx_early[cid] = payload
                for old in list(self._dgx_early)[:-20]:
                    self._dgx_early.pop(old, None)
        if w is not None:
            self._prio_decide(w, payload)

    def _prio_decide(self, w, dgx, late=""):
        """A waiting priority -> decided now: with the DGX's verdict (dgx) or without it (None: the legs not known).
        Its Priority lines, its ICD report (-> the GCS file), decision.json / run.json, the FINAL REPORT's rover half."""
        try:
            from priority import legs_from_dgx
            from report import casualty_report
            audio, motor, n, cid = w["audio"], w["motor"], w["n"], w["cid"]
            prio = priority_of(audio, motor, dgx)
            if dgx is None:
                prio["rule"] += late
            elif prio["inputs"].get("legs") is None:      # it came, but did not judge the legs
                prio["rule"] += f" ({legs_from_dgx(dgx)[1]} by the DGX)"
            lines, packets = casualty_report(n, cid, audio, motor, None, prio, None, label=w["label"],
                                             t_audio=w["t_audio"], t_motor=w["t_motor"], t_verdict=w["t_verdict"])
            pr = [(c, t) for c, t, _ in lines if c == "Priority"]
            from report import SEP
            who = f"{SEP}{w['label']}" if cid in self._gapped else ""   # its block is over: say whose
            for k, (c, t) in enumerate(pr):
                print(f"[priority] {t}{who if k == 0 else ''}", flush=True)
            packets = [p for p in packets if p["body"]["type"] == "evacuation_priority"]
            self._write_reports(n, packets)
            self._prio_save(w, prio)
            with self._finals_lock:                       # the FINAL REPORT's rover half: the decided priority
                f = self.finals.get(cid) or {}
                nx = f.get("nx")
                if nx is not None:
                    nx["priority"] = {k: prio.get(k) for k in ("value", "level", "rule", "rules", "gaps", "legs_text")}
                    nx["packets"] = list(nx.get("packets") or []) + packets
                    nx["lines"] = [x for x in nx.get("lines") or [] if x[0] != "Priority"] + [list(x) for x in pr[:1]]
                    nx["rule_lines"] = [list(x) for x in pr[1:]]
                if f.get("inputs"):
                    i = list(f["inputs"])
                    i[3] = prio
                    f["inputs"] = tuple(i)
        except Exception as e:
            print(f"[report] !! the priority of {w.get('cid')} failed: {e!r}", flush=True)

    def _prio_save(self, w, prio):
        """The decided priority into the casualty's decision.json and run.json (they had the one without the DGX)."""
        try:
            p = Path(w["cas"]) / "decision.json"
            d = json.loads(p.read_text()) if p.is_file() else {}
            d.update(evacuation_priority=prio)
            self.runner.write_decision(w["cas"], d)
        except Exception as e:
            print(f"[report] !! the priority was not saved in decision.json: {e!r}", flush=True)
        try:
            import run_store
            run_store.update_casualty(w["cid"], evacuation_priority=prio["value"])
        except Exception as e:
            print(f"[report] !! the priority was not saved in run.json: {e!r}", flush=True)

    def _lazy_watch(self):
        """A Lazy Assessment whose trauma verdict does not come: decided without it LAZY_WAIT_S after its casualty is
        done (its angles over - the pilot may take a while to reach angle 2). The same for a priority waiting for the
        DGX's legs (PRIO_WAIT_S, 2026-11-03)."""
        while True:
            time.sleep(5.0)
            now = time.time()
            with self._finals_lock:
                for cid, lz in list(self._lazy.items()) + list(self._prio_wait.items()):
                    if cid == self.cid and self.state != TRAVEL:
                        lz["since"] = now                 # still its angles
                due = [cid for cid, lz in self._lazy.items() if now - lz["since"] > LAZY_WAIT_S]
                late = [self._prio_wait.pop(cid) for cid, w in list(self._prio_wait.items())
                        if now - w["since"] > PRIO_WAIT_S]
            for cid in due:
                self._lazy_decide(cid, None, late=f" (the DGX's verdict did not come in {LAZY_WAIT_S:.0f} s)")
            for w in late:
                self._prio_decide(w, None, late=f" (the DGX's verdict did not come in {PRIO_WAIT_S:.0f} s)")

    def lazy_flush(self, why="the run ended"):
        """At the exit: every Lazy Assessment still waiting is decided without the trauma verdict, every priority still
        waiting for the DGX's legs too (2026-11-03); the last trauma frames go to ~/images for the GCS."""
        with self._finals_lock:
            todo = list(self._lazy)
            prios = list(self._prio_wait.values())
            self._prio_wait.clear()
        for cid in todo:
            self._lazy_decide(cid, None, late=f" ({why})")
        for w in prios:
            self._prio_decide(w, None, late=f" ({why})")
        self._gcs_sweep()

    def _trauma_reports(self, run, payload):
        """The DGX's injuries -> the casualty's trauma_<region> reports, as soon as its verdict is in (once per region
        + type). Observed: the last frame the DGX judged (the run's last segment, on the wall clock)."""
        try:
            import icd
            n = payload.get("casualty_id") or (run or {}).get("casualty_id")
            if n is None:
                return
            ts = [s.get("t_stop") or s.get("t_start") for s in (run or {}).get("segments") or []]
            ts = [t for t in ts if t]
            packets = []
            for i in payload.get("injuries") or []:
                typ, val = icd.region_type(i.get("region")), icd.INJURY.get(str(i.get("type", "")).title())
                if typ and val is not None:
                    packets.append(icd.packet(int(n), typ, val, max(ts) if ts else None, source="the DGX"))
            if packets:
                self._write_reports(int(n), packets)
        except Exception as e:
            print(f"[report] !! the DGX's trauma reports were not written: {e!r}", flush=True)

    def _final_files(self, cid):
        """Both halves in (the casualty's own verdict + the DGX's trauma verdict): <casualty>/final_report.json and the
        DGX's injury bodies added to <casualty>/icd_assessment.json (every body for the Command Post in one file).
        Files only - the console showed every part already (2026-10-22, the user: nothing twice)."""
        try:
            import icd
            from report import final_report
            f = self.finals[cid]
            nx, dgx = f.get("nx"), f.get("dgx")
            _, packets = final_report(nx, dgx)
            cas = Path(f["cas"])
            doc = dict(casualty=cid, casualty_id=(nx or {}).get("casualty_id"), run_id=(dgx or {}).get("run_id"),
                       written=time.strftime("%Y-%m-%d %H:%M:%S"), rover=_no_bodies(nx), dgx=_no_bodies(dgx),
                       packets="in the NX's RAM for the run only (IRIS on the DGX stores them)", posted=False)
            (cas / "final_report.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        except Exception as e:
            print(f"[report] !! the final files of {cid} were not written: {e!r}", flush=True)
        self._organize(Path(self.finals[cid]["cas"]), cid, quiet=True)   # README.txt with the DGX's verdict

    def _organize(self, cas, cid, quiet=False):
        """The casualty folder made easy to read (casualty_folder.py): a folder per step in the order they happened,
        README.txt; the programs' own files stay under raw/."""
        try:
            import casualty_folder
            crops = self.trauma.casualty_crops(cid) if self.trauma is not None else None
            if casualty_folder.organize(cas, crops) and not quiet:
                print(f"[report] Casualty folder: {cas}/README.txt", flush=True)
        except Exception as e:
            print(f"[report] !! the casualty folder was not organized: {e!r}", flush=True)

    def _ocular_update(self, ocular):
        """The ocular vote over every angle -> this casualty's decision.json and run.json (written at the verdict
        with angle 1 alone)."""
        try:
            import json
            import run_store
            p = Path(self.cas) / "decision.json"
            d = json.loads(p.read_text())
            d.update(ocular_alertness=ocular["ocular_alertness"], ocular=ocular,
                     occular_done=occular_done(None, ocular))
            self.runner.write_decision(self.cas, d)
            run_store.update_casualty(self.cid, ocular_alertness=ocular["ocular_alertness"])
        except Exception as e:
            print(f"[audio] !! the ocular result over every angle was not saved: {e}", flush=True)
        try:                                              # its ICD report: the vote over every angle (made once)
            import icd
            n = self.n_casualty
            code = icd.OCULAR.get(icd.norm(ocular["ocular_alertness"]))
            pk = icd.packet(n, "alertness_ocular", code, ocular.get("observed_at"), source="ocular, every angle") \
                if code is not None else None
            # (its "Ocular: ..." line was printed by the vote - not again here: nothing twice, 2026-10-22)
            if pk is not None:                            # now: the last angle is in (the trauma inference)
                self._write_reports(n, [pk])
        except Exception as e:
            print(f"[report] !! the ocular report was not made: {e!r}", flush=True)
        try:                                              # the FINAL REPORT's rover half: with the eyes of every angle
            from report import casualty_report, nx_report
            fin = self.finals.get(self.cid) or {}
            if fin.get("inputs"):                         # (the files only: nothing is printed again)
                n, audio, motor, prio, verbal_report, t_audio, t_motor = fin["inputs"]
                lines, packets = casualty_report(n, self.cid, audio, motor, ocular, prio, verbal_report,
                                                 t_audio=t_audio, t_motor=t_motor, ocular_from="every angle",
                                                 label=self._label())
                self._final_nx(self.cid, self.cas, nx_report(n, self.cid, lines, packets, audio, motor, ocular, prio,
                                                             verbal_report))
        except Exception as e:
            print(f"[report] !! the FINAL REPORT's ocular was not updated: {e!r}", flush=True)

    def ocular_cut_short(self):
        """Ctrl-C while the next angle is awaited (Change): its window never comes, so the eyes are judged on the frames
        there are, and reported (2026-10-22, the user: wait for the eyes' vote only while more frames come)."""
        if self.trauma is None or self.state != CHANGE or getattr(self.trauma, "_oc", None) is None:
            return
        try:
            ocular = self.trauma.ocular_result(final=True)
            if ocular is not None:
                self._ocular_update(ocular)
        except Exception as e:
            print(f"[audio] !! the eyes of the open casualty: {e}", flush=True)

    def _after_angle(self):
        """The last angle - or a GUIDED meanwhile (the teleoperator sent the rover on) - closes the casualty's run (-> the
        DGX inference) -> GUIDED, Travel; else MANUAL -> Change."""
        if self.angle >= self.trauma.cfg.trauma_angles:
            self._angles_done("casualty done")
            return
        if self.bus.mode == GUIDED_MODE:                  # GUIDED while the angle ran: no more angles
            self._angles_done(f"{GUIDED_MODE} - no more angles")
            return
        self._vehicle(MANUAL_MODE)
        self._mode(CHANGE, f"drive to angle {self.angle + 1}, then {ASSESS_MODE}")
        self.notify(f"drive to angle {self.angle + 1} of the casualty, then {ASSESS_MODE}")

    def _angles_done(self, why):
        """The casualty's run closes with the angles it has (-> the DGX inference), the eyes over every window ->
        GUIDED (the mission drives on), Travel."""
        self.trauma.close_casualty(f"{self.cid}: {self.angle} angle(s)")
        ocular = self.trauma.ocular_result(final=True)   # the eyes over every angle
        if ocular is not None:
            self._ocular_update(ocular)
        self.notify(f"{self.angle} angle(s) done - the DGX runs the trauma inference")
        self._vehicle(GUIDED_MODE)
        self._mode(TRAVEL, why)

    def _no_more_angles(self):
        """Change -> GUIDED: the teleoperator sent the rover on before the next angle (the mission counts the casualty as
        done): its run closes with the angles it has -> Travel."""
        try:
            self._angles_done(f"{GUIDED_MODE} - no more angles")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[audio] !! closing the casualty's angles failed: {e}", flush=True)
            self._mode(TRAVEL, f"{GUIDED_MODE} - no more angles")
        finally:
            self._busy.release()

    def attach_ros(self, node):
        """Mode subscription, the set-mode service and the two pilot channels."""
        from mavros_msgs.msg import StatusText
        from mavros_msgs.srv import SetMode
        from std_msgs.msg import String
        from checks import mavros_up, subscribe_mode
        subscribe_mode(node, MAVROS_STATE_TOPIC, self.bus.vehicle,
                       note="DUMMY flags from now on: the terminal keys H / G / M stand in for the RC, and the "
                            "pipeline's own mode changes stay in the pipeline (nothing is sent to the rover)",
                       back="real flags again: mode changes go to the rover", on_start=self.bus.vehicle_start)
        cli = node.create_client(SetMode, MAVROS_SET_MODE_SRV)

        def set_mode(mode):
            if not mavros_up(MAVROS_STATE_TOPIC):     # no MAVROS: DUMMY flags - the mode lives in the pipeline
                return                                # only (rc.ModeBus); no 2 s wait, no "set_mode: FAILED"
            if not cli.wait_for_service(timeout_sec=2.0):
                print(f"[audio] !! {MAVROS_SET_MODE_SRV} not available - pilot must set {mode}",
                      flush=True)
                return
            req = SetMode.Request()
            req.custom_mode = mode
            cli.call_async(req).add_done_callback(
                lambda f: print(f"[audio] set_mode {mode}: "
                                f"{'sent' if f.result() and f.result().mode_sent else 'FAILED'}",
                                flush=True))
        self.set_mode = set_mode
        self.bus.attach_vehicle(set_mode)       # the terminal (master) and the pipeline command the rover
        self.attach_mission(node)               # the mission's casualty id at each HOLD (0: an E-STOP - ignored)
        try:                                    # the casualty's location: GPS + heading (location.py, 2026-11-01)
            import location
            location.attach(node)

            def ch8_hold(ev):                   # no MAVROS: the RC's CH8 to HOLD, read from the Cube (2026-11-03,
                print(f"[rc] CH8 -> {ASSESS_MODE} (position {ev.get('pos')})", flush=True)   # Gate 2's) = the H key
                self.bus.request(ASSESS_MODE, "rc")
            location.on_hold(ch8_hold)
        except Exception as e:
            print(f"[report] !! no location (GPS / heading subscription): {e!r}", flush=True)
        pub_txt = node.create_publisher(StatusText, STATUSTEXT_TOPIC, 10)
        pub_op = node.create_publisher(String, OPERATOR_TOPIC, 10)

        def to_gcs(text):
            m = StatusText()
            m.severity = StatusText.NOTICE
            m.text = text[:50]                     # MAVLink STATUSTEXT limit
            pub_txt.publish(m)

        def to_display(text):
            pub_op.publish(String(data=text))
        self._notify_fns += [to_gcs, to_display]
        print(f"[audio] listening on {MAVROS_STATE_TOPIC} (and the terminal): {ASSESS_MODE} -> Stand-By",
              flush=True)


def preload(a):
    """Load the models this run would use (from the flags) - no camera, no mics, no server, no ROS."""
    import Trauma_Thread as T
    import loader
    from checks import SetupError
    if a.smoke or a.smoke_mic:
        print("[loader] smoke tests load no models", flush=True)
        return
    over = {k: v for k, v in (("person", "yoloe" if a.yoloe else None),
                              ("skip_gallery", True if a.skip_gallery else None),
                              ("ocular", False if a.skip_ocular else None)) if v is not None}
    cfg = T.default_config(trigger="none", casualty_frames=not VERBAL_FIRST, **over)
    trauma = (TRAUMA and not (a.bypass or a.test)) or ((a.bypass or a.test) and FORCE_TRAUMA)
    loader.announce(loader.plan(audio=AUDIO, motor=MOTOR or face_needed(), trauma=cfg if trauma else None))
    U = load_utils()
    missing = U.check_weights(AUDIO, MOTOR or face_needed())
    if missing:
        raise SetupError("audio / motor weights missing or empty:\n    " + "\n    ".join(missing),
                         "audio: triage/verbal_gated/pretrained_models/ (copied from ~/Audio); pose: triage/pose_eval/weights/")
    U.preload(verbal=AUDIO, motor=MOTOR, sets=a.set, face=face_needed())
    if trauma:
        T.load_gallery_models(cfg)
        T.load_ocular(cfg)                     # the ocular task reads the trauma clips
    print("[loader] Done", flush=True)


def _lat_lon(text):
    """--fake-gps LAT,LON -> {latitude, longitude} (degrees; argparse says what is wrong)."""
    import argparse
    import math
    try:
        lat, lon = (float(x) for x in str(text).replace(" ", "").split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: give LAT,LON in degrees, e.g. 28.75,77.117")
    if not (math.isfinite(lat) and math.isfinite(lon)) or not -90 <= lat <= 90 or not -180 <= lon <= 180 \
            or (lat == 0 and lon == 0):
        raise argparse.ArgumentTypeError(f"{text!r}: latitude -90..90, longitude -180..180, not 0,0")
    return {"latitude": round(lat, 7), "longitude": round(lon, 7)}


def _collect_end():
    """The run ends: every casualty's folder once more (frames that came after its report), then where it is."""
    try:
        import collect_casualties
        out = collect_casualties.collect_now()
        if out is not None:
            n = len([p for p in out.iterdir() if p.is_dir()])
            if n:
                print(f"[report] Saved: {n} casualt{'y' if n == 1 else 'ies'} in ~/teleops/data/casualties/{out.name}/",
                      flush=True)
    except Exception as e:
        print(f"[report] !! casualty folders: {e!r}", flush=True)


def main(argv=None):
    from checks import SetupError, report
    try:
        _main(argv)
    except SetupError as e:
        sys.exit(report("audio", e))
    except KeyboardInterrupt:                  # Ctrl-C while starting / loading the models
        import os
        from checks import close_media
        print("\n[audio] stopped (Ctrl-C)", flush=True)
        close_media()
        hard_exit(130)                          # native (GPU) threads may be loading: no teardown


def _main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bypass", action="store_true",
                    help="do the task NOW: audio + motor + decision once, then exit. No mavros, no ROS "
                         "topic, no Trauma_Thread (camera, mics and speaker are still used)")
    ap.add_argument("--test", action="store_true",
                    help="run the task now (feed + audio + motor + decision) once and exit; "
                         "no mavros, no Trauma_Thread")
    ap.add_argument("--source", choices=["fcb", "ros", "v4l2", "file"], default=None,
                    help="camera source: fcb = the FCB opened directly (no ROS), ros = the ROS FCB "
                         "driver's topic (fcb_jazzy container) (default: Trauma_Thread.py SOURCE)")
    ap.add_argument("--fcbros", action="store_true",
                    help="camera frames from the ROS driver ~/fcb_orin_ros (fcb_jazzy / fcb_ros.sh running) "
                         "instead of fcbbbb; = --source ros --fallback-source ''")
    ap.add_argument("--flip", action="store_true",
                    help="turn every camera frame 180 deg (the camera is mounted upside down)")
    ap.add_argument("--cw90", action="store_true",
                    help="turn every camera frame 90 deg clockwise - the DEFAULT since the 2026-10-31 remount "
                         "(frame_sources.CAMERA_ROTATE), so this changes nothing now. Not a --file clip")
    ap.add_argument("--fcb-driver", choices=["fcbbbb", "manipulator", "non-ros"], default=None,
                    help="--source fcb: non-ROS driver package (default: Trauma_Thread.py FCB_DRIVER)")
    ap.add_argument("--image-topic", default=None,
                    help="--source ros: the topic (default: Trauma_Thread.py IMAGE_TOPIC, the JPEG stream)")
    ap.add_argument("--fallback-source", choices=["", "fcb", "ros", "v4l2", "file"], default=None,
                    help="used when --source fails (default: Trauma_Thread.py FALLBACK_SOURCE)")
    ap.add_argument("--device", default=None, help="fcb/v4l2 device or video file")
    ap.add_argument("--no-speaker", action="store_true", help="do not play prompts (their time is waited)")
    ap.add_argument("--verbal-wav", nargs="+", default=None, metavar="WAV",
                    help="8-channel take(s) instead of the Pico mics (attempt 1, attempt 2)")
    ap.add_argument("--support", choices=["supported", "unsupported"], default=None,
                    help="force the motor sitting-support answer")
    ap.add_argument("--lidar", action="store_true",
                    help="motor: the 3D LiDAR (/bf_lidar topics, ./rover.sh rec) decides whether a sitting casualty "
                         "is supported; without it every sitting casualty counts as supported (prompt test)")
    ap.add_argument("--verbal-first", action="store_true",
                    help="the OLD order: 2 verbal takes, then the motor task, then the trauma angle clips + Change "
                         "(default: the casualty flow - posture, then motor and verbal take turns 2 s apart, the "
                         "trauma frames from the motor task; CASUALTY_FLOW_PLAN.md)")
    ap.add_argument("--skip-motor", "--no-motor", dest="no_motor", action="store_true",
                    help="skip the motor task (--no-motor = the old name)")
    ap.add_argument("--skip-ocular", action="store_true",
                    help="no ocular task (eyes open / closed, read on every trauma angle's clip by Trauma_Thread; "
                         "ocular/): its models not loaded")
    ap.add_argument("--port", "--stream-port", dest="port", type=int, default=None,
                    help="the stream: the trauma server the DGX pulls the casualty frames from (default 9843)")
    ap.add_argument("--server-port", type=int, default=None,
                    help="(unused since 2026-11-01: the reports stay on the NX's disk, nothing is served)")
    ap.add_argument("--iris-port", type=int, default=None,
                    help="where the DGX's VLM sends its JSON - verdicts / ICD bodies (default 9821)")
    ap.add_argument("--ip", default=None,
                    help="the DGX's IPv4 (the DGX gets this NX's: run_vlm --ip <it>). Not given: no DGX is there - "
                         "never guessed (the trauma frames are not judged, no IRIS)")
    ap.add_argument("--iris", action="store_true",
                    help="(moved to the DGX on 2026-10-23: python3 ~/receive/iris.py --ip <this NX> there)")
    ap.add_argument("--preload", action="store_true",
                    help="only load the models these flags need (./rover.sh load: into the warm process), then return")
    ap.add_argument("--skip-trauma", action="store_true",
                    help="rover mode WITHOUT Trauma_Thread: HOLD -> audio + motor -> decision only (no angles are "
                         "not started, the rover mode is not changed, no port for the DGX)")
    ap.add_argument("--skip-gallery", action="store_true",
                    help="trauma angles: no gallery models, every angle publishes its latest RAW frame")
    ap.add_argument("--yoloe", action="store_true",
                    help="trauma crops: find the person with YOLOE (+ Sapiens2 regions) instead of "
                         "Sapiens2 alone (Trauma_Thread.py PERSON)")
    ap.add_argument("--clip-sec", type=float, default=None,
                    help="trauma: seconds of camera per angle (default: Trauma_Thread.py CLIP_SEC)")
    ap.add_argument("--clip-every", type=float, default=None,
                    help="trauma: an angle's clip keeps one frame every S seconds (default: Trauma_Thread.py "
                         "CLIP_EVERY); the ocular task is not affected")
    ap.add_argument("--trauma-main-feed", "--trauma_main_feed", dest="trauma_main_feed", type=float, default=None,
                    metavar="SECONDS",
                    help="the casualty flow's main feed: seconds of camera recorded in the background from the posture "
                         "on (its best frames go to the DGX, whatever the answer said; 0 = none; default 10)")
    ap.add_argument("--trauma-feed", "--trauma_feed", dest="trauma_feed", type=float, default=None, metavar="SECONDS",
                    help="a later angle (trauma needed: Change -> HOLD): seconds of camera from the HOLD on "
                         "(default 10)")
    ap.add_argument("--angles", type=int, default=None,
                    help="trauma: angles per casualty before the run closes (default: Trauma_Thread.py TRAUMA_ANGLES)")
    ap.add_argument("--audio-dummy", "--audio_dummy", dest="audio_dummy", action="store_true",
                    help="rover mode: the audio task is a DUMMY (HOLD -> 'Listening...' for DUMMY_AUDIO_SEC, no "
                         "prompt / Pico / verbal models; verbal = DUMMY -> trauma always follows)")
    ap.add_argument("--angle2", "--second-angle", dest="angle2", action="store_true",
                    help="the casualty flow: a 2nd angle (MANUAL -> Change -> HOLD) for a casualty with verbal "
                         "ABSENT / NOT TESTABLE, motor ABSENT and lying (2026-11-04: off by default - no casualty "
                         "gets one without this flag; --trauma: every casualty)")
    ap.add_argument("--fake-gps", "--fake_gps", dest="fake_gps", type=_lat_lon, default=None, metavar="LAT,LON",
                    help="no GPS fix: use this location for the casualty instead (its reports still go to the GCS, "
                         "location_source fake_gps); a real fix is always used first. E.g. --fake-gps 28.75,77.117")
    ap.add_argument("--trauma", action="store_true",
                    help="rover mode: ALWAYS do the trauma angles after the audio/motor tasks, whatever "
                         "they found (the decision is still computed and saved, with trauma_forced=true)")
    ap.add_argument("--skip-audio", "--bypass-audio", dest="bypass_audio", action="store_true",
                    help="skip the audio (verbal) task (--bypass-audio = the old name): on HOLD go to the "
                         "motor task (unless --skip-motor) "
                         "and then straight to the trauma angles; no Pico needed, verbal models not loaded")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="triage/config.yaml override, e.g. motor.timing.response_s=6")
    ap.add_argument("--smoke", action="store_true",
                    help="no models / mic / camera / ROS: keyboard h = HOLD -> 'Listening...' every second, "
                         "g / m = GUIDED / MANUAL -> stop, q = quit")
    ap.add_argument("--smoke_ros", "--smoke-ros", dest="smoke_ros", action="store_true",
                    help="= --smoke --ros: no models, the REAL /mavros/state (HOLD -> 'Listening...', "
                         "any other mode -> stop); the RC-mode integration check")
    ap.add_argument("--smoke_mic", "--smoke-mic", dest="smoke_mic", action="store_true",
                    help="like --smoke but really listening on the Pico mics; error if they are not there")
    ap.add_argument("--ros", action="store_true",
                    help="with --smoke / --smoke_mic: the mode from /mavros/state instead of the keyboard")
    ap.add_argument("--rc", action="store_true",
                    help="just the RC: every rover mode change (/mavros/state), the RC's mode switch (CH5, "
                         "/mavros/rc/in) and the pipeline's reactions - its real mode rules with stand-ins for the "
                         "work (no models / camera / Pico / DGX); nothing is sent to the rover. --trauma: every "
                         "casualty asks for a 2nd angle")
    a = ap.parse_args(argv)
    if a.smoke_ros:                            # the RC-mode integration check
        a.smoke, a.ros = True, True
    if a.fcbros:                               # the ROS driver fcb_orin_ros instead of fcbbbb
        a.source, a.fallback_source = "ros", ""
    global MOTOR, SPEAKER, AUDIO, FORCE_TRAUMA, AUDIO_DUMMY, TRAUMA, VERBAL_FIRST, ANGLE2, FAKE_GPS
    once = a.test or a.bypass                  # the DGX is served -> --ip, checked before anything starts
    if not (a.preload or a.smoke or a.smoke_mic or a.rc) and (
            (FORCE_TRAUMA or a.trauma) if once else (TRAUMA and not a.skip_trauma)):
        from checks import check_ip
        a.ip = check_ip(a.ip, "this run sends it the trauma frames")
    for name, val in (("--trauma-main-feed", a.trauma_main_feed), ("--trauma-feed", a.trauma_feed)):
        if val is not None and (val < 0 or (name == "--trauma-feed" and val == 0)):
            ap.error(f"{name} {val:g}: seconds, {'> 0' if name == '--trauma-feed' else '>= 0 (0 = none)'}")
    FEEDS.update(trauma_feed=a.trauma_feed, main_feed=a.trauma_main_feed)
    VERBAL_FIRST = VERBAL_FIRST or a.verbal_first
    import os                                  # 2026-11-04: the casualty flow says "Trauma:" once, after the verbal
    os.environ["TELEOPS_TRAUMA_LINE"] = "attempt" if VERBAL_FIRST else "verdict"   # result (verbal_runner)
    TRAUMA = TRAUMA and not a.skip_trauma
    if not TRAUMA:
        print("[audio] --skip-trauma: Audio_Thread only - decisions are logged, no angles are recorded", flush=True)
    AUDIO_DUMMY = AUDIO_DUMMY or a.audio_dummy
    if AUDIO_DUMMY and a.bypass_audio:
        ap.error("--audio-dummy and --skip-audio: choose one")
    FORCE_TRAUMA = FORCE_TRAUMA or a.trauma
    ANGLE2 = ANGLE2 or a.angle2
    FAKE_GPS = a.fake_gps or FAKE_GPS
    if FAKE_GPS:
        print(f"[report] Fake GPS: {FAKE_GPS['latitude']:.7f}, {FAKE_GPS['longitude']:.7f}  ·  used only when there is "
              "no GPS fix", flush=True)
    if a.rc:
        pass                                   # (--rc says its own)
    elif FORCE_TRAUMA and VERBAL_FIRST:
        print("[audio] --trauma: every casualty gets the trauma angles, whatever the audio / motor result", flush=True)
    elif FORCE_TRAUMA:
        print("[audio] --trauma: the casualty flow sends every casualty's trauma frames anyway (with --bypass / --test "
              "it loads Trauma_Thread)", flush=True)
    if a.preload or a.smoke or a.smoke_mic or a.rc:
        pass                                   # no casualty here
    elif VERBAL_FIRST:
        print("[audio] --verbal-first: the old order - 2 takes, the motor task, then the angle clips + Change", flush=True)
    else:
        main_s = 10.0 if a.trauma_main_feed is None else a.trauma_main_feed
        angle_s = 10.0 if a.trauma_feed is None else a.trauma_feed
        a2_text = ("every casualty (--trauma)" if FORCE_TRAUMA else "verbal + motor ABSENT, lying (--angle2)"
                   if ANGLE2 else "off (--angle2 to turn it on)")
        print(f"[audio] Casualty flow  ·  posture, then motor and verbal 2 s apart  ·  2nd angle: {a2_text}  ·  "
              + (f"main feed {main_s:g} s" if main_s > 0 else "no main feed") + f", angle feed {angle_s:g} s",
              flush=True)
        old = [f for f, on in (("--clip-sec", a.clip_sec), ("--clip-every", a.clip_every),
                               ("--skip-gallery", a.skip_gallery), ("--yoloe", a.yoloe)) if on]
        if old:
            print(f"[audio] !! {' '.join(old)}: angle-clip settings - ignored by the casualty flow (--verbal-first "
                  "uses them)", flush=True)
    MOTOR, SPEAKER = MOTOR and not a.no_motor, SPEAKER and not a.no_speaker
    AUDIO = AUDIO and not a.bypass_audio and not AUDIO_DUMMY   # dummy: no Pico, no verbal models
    if AUDIO_DUMMY:
        print("[audio] --audio-dummy: HOLD -> 'Listening...' (no models) -> "
              + ("motor task -> " if MOTOR else "") + "trauma angles", flush=True)
    elif not AUDIO:
        print("[audio] --skip-audio: no verbal task; HOLD -> "
              + ("motor task -> " if MOTOR else "") + "trauma angles", flush=True)

    if a.preload:                              # ./rover.sh load: the models of these flags, nothing else
        return preload(a)

    import icd                                 # the reports: on the NX's disk (icd.ICD_DIR), not served
    icd.SERVE["port"] = a.server_port or icd.REPORTS_PORT
    if a.iris:                                 # IRIS lives on the DGX now (2026-10-23, the user)
        from checks import SetupError
        raise SetupError("--iris: IRIS runs on the DGX now, not on the NX",
                         "drop --iris here; on the DGX: python3 ~/receive/iris.py --ip <this NX's IPv4>")

    # bench tests (audio_tests.py): no ROS / mavros / rover (--rc and --ros: the rover's /mavros/state)
    if a.rc:
        import audio_tests
        return audio_tests.run_rc(a, sys.modules[__name__])
    if a.smoke or a.smoke_mic:
        import audio_tests
        return audio_tests.run_smoke(mic=a.smoke_mic, ros=a.ros, state_topic=MAVROS_STATE_TOPIC,
                                     node_name=NODE_NAME + "_smoke")
    if a.test or a.bypass:
        import audio_tests
        return audio_tests.run_bypass(a, sys.modules[__name__])

    # the rover: always on, the mode from mavros
    run_rover(a)


def run_rover(a):
    from checks import (CameraWatchdog, SetupError, check_audio, check_python, open_camera,
                        require_mavros_msgs)
    import Trauma_Thread as T
    check_python("audio")
    over = {k: v for k, v in (("source", a.source), ("device", a.device),
                              ("fallback_source", a.fallback_source),
                              ("fcb_driver", a.fcb_driver), ("image_topic", a.image_topic),
                              ("clip_sec", a.clip_sec), ("clip_every", a.clip_every),
                              ("trauma_angles", a.angles), ("port", a.port), ("vlm_port", a.iris_port),
                              ("ip", a.ip),
                              ("person", "yoloe" if a.yoloe else None),
                              ("skip_gallery", True if a.skip_gallery else None),
                              ("flip", True if a.flip else None),
                              ("cw90", True if a.cw90 else None),
                              ("ocular", False if a.skip_ocular else None))
            if v is not None}
    cfg = T.default_config(trigger="none", casualty_frames=not VERBAL_FIRST, **over)   # Trauma_Thread.py knobs
    require_mavros_msgs()                      # fail before loading anything
    U = load_utils()
    import loader                              # the models of this run, listed before anything loads
    loader.announce(loader.plan(audio=AUDIO, motor=MOTOR or face_needed(), trauma=cfg if TRAUMA else None))
    missing = U.check_weights(AUDIO, MOTOR or face_needed())
    if missing:
        raise SetupError("audio / motor weights missing or empty:\n    " + "\n    ".join(missing),
                         "audio: triage/verbal_gated/pretrained_models/ (copied from ~/Audio); pose: triage/pose_eval/weights/")
    check_audio(speaker=SPEAKER, pico=AUDIO and not a.verbal_wav)
    src = open_camera(cfg, required=False, tag="audio")
    CameraWatchdog(src, getattr(src, "name", cfg.device), tag="audio")
    try:
        runner = U.TriageRunner(src, speaker=SPEAKER, sets=a.set, verbal=AUDIO, motor=MOTOR, face=face_needed(),
                                lidar=a.lidar)   # models, once
    except Exception:
        src.close()
        raise

    import rclpy
    if not rclpy.ok():
        rclpy.init()
    try:
        trauma = T.TraumaThread(cfg, src=src).start() if TRAUMA else None
    except Exception:
        src.close()
        raise
    if trauma is None and not a.skip_ocular:
        print("[ocular] off: --skip-trauma - the ocular task reads the trauma clips", flush=True)
    ctl = AudioController(src, trauma, runner=runner, wavs=a.verbal_wav, support=a.support)
    # (2026-11-01, the user: nothing comes back from the DGX - it writes its own trauma reports; no 9821 listener)
    node = rclpy.create_node(NODE_NAME)
    ctl.attach_ros(node)
    ctl.start_rc()                             # the terminal: H / G / M / Q, with or without the RC
    print(f"[audio] {TRAVEL}: waiting for {ASSESS_MODE} (the RC switch, or H)", flush=True)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)

    def _spin():
        try:
            ex.spin()
        except (rclpy.executors.ExternalShutdownException, KeyboardInterrupt):
            pass                                # Ctrl-C: rclpy's own handler shut ROS down
    threading.Thread(target=_spin, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        ctl.end_due()                          # a casualty still waiting for the DGX: its block ends here
        print("\n[audio] Ctrl-C: stop listening, closing the open casualty ...", flush=True)
        if ctl._busy.locked():                 # cut short: in the warm process it would go on into the next run
            from checks import end_warm_after_run
            end_warm_after_run(f"casualty {ctl.n_casualty} was cut short")
    ctl.ocular_cut_short()                     # Change: the next angle never came - the eyes from what is there
    if ctl.rc is not None:
        ctl.rc.stop()                          # the terminal back to normal
    ex.shutdown()
    node.destroy_node()
    try:                                       # the Cube's MAVLink reader (no MAVROS) never outlives the run
        import location
        location.detach()
    except Exception:
        pass
    if trauma is not None:
        try:
            trauma.shutdown(close_source=False)  # waits for the queued segments to be selected
        except KeyboardInterrupt:
            import os
            print("\n[audio] second Ctrl-C while the last segments were being selected - exit NOW "
                  "(segments still queued are not published)", flush=True)
            from checks import close_media
            close_media()
            hard_exit(130)
    src.close()
    if trauma is None:
        ctl.lazy_flush()
        _collect_end()
        return
    try:                                   # the crops stay available until the second Ctrl-C
        print(f"[audio] still SERVING crops on :{cfg.port}/runs. "
              f"Ctrl-C again to exit.", flush=True)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        import os
        ctl.lazy_flush()                        # a Lazy Assessment still waiting: decided now
        _collect_end()                          # every casualty in one folder (2026-11-06)
        print("\n[audio] exit.", flush=True)
        from checks import close_media
        close_media()
        hard_exit(0)                            # everything is saved; skip the teardown (native threads)


if __name__ == "__main__":
    main()
