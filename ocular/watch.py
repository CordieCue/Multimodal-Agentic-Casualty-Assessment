"""teleops 2026-10-21: the ocular task now reads the TRAUMA CLIPS - Trauma_Thread.TraumaThread.clip_start() starts an
OcularWatch with a clip_window() for every angle's clip (angle 1 beside the audio / motor tasks, angle 2 after the
Change), and ocular_result() votes over all the angles of the casualty. verbal_window() below is no longer used.

The ocular task: read the casualty's eyes (open / closed) WHILE THE SPEAKER PLAYS THE FIRST VERBAL PROMPT,
in parallel with it - the shortest window there is, and a quiet one: no take is recorded yet, no speech
processing and no motor task run, so the eye classifier has the GPU to itself and slows nothing down.

    TriageRunner.audio_start():  verbal.start() -> OcularWatch.start(src, verbal, out) -> the speaker plays
                                 prompt 1: frames classified as they come, until target_frames with a face
                                 or the prompt ends -> done (stop() at the last recording is a no-op)
    TriageRunner.ocular_result(): the vote -> {"ocular_alertness": OPEN | CLOSED | NOT_TESTABLE, ...}

The window comes from the verbal test's own events (verbal_prompt_1_start .. verbal_record_1_start): the verbal
code is not touched.  Frames: the shared camera source (frame_sources fan-out), a queue of 1 - a slow ocular
never holds up the camera or another consumer, it just samples less.  The eye classifier runs in its own process
(ocular/worker.py, as the pose model).  The window is also saved as a video (prompt.mp4, half size).
Nothing ocular does can fail the casualty: any error -> NOT_TESTABLE with the reason."""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG_FILE = HERE / "config.yaml"


def load_cfg():
    import yaml
    return yaml.safe_load(CFG_FILE.read_text())


class RemoteEyes:
    """EyeEngine in its own process (ocular/worker.py): the frame goes through shared memory, the answer comes
    back through a pipe (triage/motor/ma/pose.py RemotePoseEngine, the same protocol).  RuntimeError on failure."""

    SHM_PREFIX = "teleops_ocular_"

    def __init__(self, cfg):
        import subprocess
        import sys
        from multiprocessing import shared_memory
        from multiprocessing.connection import Connection
        self.cfg = cfg
        self._shm_mod = shared_memory
        self.shm, self.buf = None, None
        to_child_r, to_child_w = os.pipe()
        from_child_r, from_child_w = os.pipe()
        n = str(int(cfg.get("worker_threads", 1)))     # one CPU thread per math library (pose_worker: spinning)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
                   OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
        self.proc = subprocess.Popen([sys.executable, str(HERE / "worker.py"), str(to_child_r), str(from_child_w)],
                                     pass_fds=(to_child_r, from_child_w), env=env, close_fds=True)
        os.close(to_child_r)
        os.close(from_child_w)
        self.tx = Connection(to_child_w, readable=False)
        self.rx = Connection(from_child_r, writable=False)
        self._send(dict(cfg))
        msg = self._recv(float(cfg.get("start_timeout_s", 300)))
        if not (isinstance(msg, tuple) and msg[0] == "ready"):
            self.close()
            raise RuntimeError(f"ocular worker did not start: {msg!r}")
        _, self.device, self.det_providers = msg
        import atexit
        atexit.register(self.close)

    def _send(self, msg):
        try:
            self.tx.send(msg)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"ocular worker gone ({e!r})") from None

    def _recv(self, timeout):
        try:
            if not self.rx.poll(timeout):
                raise RuntimeError(f"ocular worker: no answer within {timeout:g} s")
            msg = self.rx.recv()
        except (EOFError, OSError) as e:
            raise RuntimeError(f"ocular worker gone ({e!r}, exit code {self.proc.poll()})") from None
        if isinstance(msg, tuple) and msg and msg[0] == "error":
            raise RuntimeError(f"ocular worker: {msg[1]}")
        return msg

    @staticmethod
    def _pid_ns():
        try:
            return os.stat("/proc/self/ns/pid").st_ino
        except OSError:
            return 0

    @classmethod
    def _sweep_stale_shm(cls):
        """Frame buffers of force-killed pipelines (pose.py RemotePoseEngine._sweep_stale_shm)."""
        for f in Path("/dev/shm").glob(f"{cls.SHM_PREFIX}{cls._pid_ns()}_*"):
            try:
                os.kill(int(f.name.rsplit("_", 2)[1]), 0)
            except ProcessLookupError:
                try:
                    f.unlink()
                except OSError:
                    pass
            except (ValueError, PermissionError):
                pass

    def _ensure_shm(self, nbytes):
        if self.shm is not None and self.shm.size >= nbytes:
            return
        old = self.shm
        if old is None:
            self._sweep_stale_shm()
        self._shm_n = getattr(self, "_shm_n", 0) + 1
        self.shm = self._shm_mod.SharedMemory(name=f"{self.SHM_PREFIX}{self._pid_ns()}_{os.getpid()}_{self._shm_n}",
                                              create=True, size=max(nbytes, 1920 * 1080 * 3))
        self.buf = np.ndarray((self.shm.size,), np.uint8, buffer=self.shm.buf)
        self._send(("shm", self.shm.name))
        self._recv(30.0)
        if old is not None:
            old.close()
            old.unlink()

    def label(self, frame, crop_path=None):
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self._ensure_shm(frame.nbytes)
        self.buf[:frame.nbytes] = frame.reshape(-1)
        self._send(("frame", frame.shape, crop_path))
        msg = self._recv(float(self.cfg.get("call_timeout_s", 30)))
        if not (isinstance(msg, tuple) and msg and msg[0] == "result"):
            raise RuntimeError(f"ocular worker: unexpected reply {type(msg).__name__}")
        return msg[1], msg[2]

    def close(self):
        try:
            self.tx.send(None)
        except (OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        if self.shm is not None:
            try:
                self.shm.close()
                self.shm.unlink()
            except (FileNotFoundError, BufferError):
                pass
            self.shm = None


def _phase(events, n=1):
    """Where the verbal test is relative to its prompt n: "before" it is spoken, "speaking" (the speaker plays
    it), "after" (the prompt is over: its recording started).  events: verbal [(name, t), ...]."""
    names = [e[0] for e in list(events)]
    if f"verbal_record_{n}_start" in names:
        return "after"
    if f"verbal_prompt_{n}_start" in names:
        return "speaking"
    return "before"


def verbal_window(verbal, n=1, min_s=0.0):
    """A window for OcularWatch: verbal prompt n, kept open at least min_s from its start (a short prompt, or none:
    --no-speaker skips the playback, its recording starts at once).  -> fn() -> "before" | "open" | "over"."""
    def phase():
        t = {name: tt for name, tt in list(verbal.events)}
        t0 = t.get(f"verbal_prompt_{n}_start")
        if t0 is None:
            return "over" if verbal.gate_open.is_set() else "before"
        t1 = t.get(f"verbal_record_{n}_start")
        if t1 is None:
            return "open"
        return "open" if time.monotonic() - verbal.t0 < max(t1, t0 + min_s) else "over"
    return (f"verbal prompt {n}", phase)


def clip_window(name, seconds):
    """A window for OcularWatch: open for `seconds` from now - a trauma angle's clip (Trauma_Thread.clip_start)."""
    t_end = time.monotonic() + float(seconds)
    return (name, lambda: "open" if time.monotonic() < t_end else "over")


class OcularWatch:
    """One casualty's ocular task: the eyes are read WHILE THE SPEAKER PLAYS A PROMPT - the casualty is being
    spoken to.  windows: [(name, phase fn -> "before" | "open" | "over")], tried in order (motor first: motor
    prompt 1, then verbal prompt 1 as the fallback; verbal first: verbal prompt 1 only).  Frames are classified
    as they come (the eye classifier in its own process) until `target_frames` frames with a face are in, or the
    windows are over.  The windows are also saved as a video.
    start() -> ... -> stop() (no-op when done already) -> result()."""

    def __init__(self, eyes, cfg, log=print):
        self.eyes, self.cfg, self.log = eyes, cfg, log
        self.th = None

    def start(self, src, verbal, out_dir, windows=None, t0=None, video_name="prompt.mp4"):
        self.src, self.verbal, self.video_name = src, verbal, video_name
        self.windows = list(windows) if windows else [verbal_window(verbal, int(self.cfg.get("prompt", 1)),
                                                                    float(self.cfg.get("min_window_s", 0)))]
        self.t0 = verbal.t0 if t0 is None else t0
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.crops = self.out / "crops"
        if self.cfg.get("save_crops", True):
            self.crops.mkdir(exist_ok=True)
        self.frames = []                     # per classified frame: dict(t, window, label, info)
        self.error, self.ended = None, None
        self.t_window = []                   # [name, start, end] per window used, s on the casualty timeline
        self._stop, self._active, self._done = threading.Event(), threading.Event(), threading.Event()
        self.t_busy = 0.0
        self.th = threading.Thread(target=self._run, name="ocular", daemon=True)
        self.th.start()
        self.video = None
        if self.cfg.get("save_video", True):
            self.vth = threading.Thread(target=self._record, name="ocular-video", daemon=True)
            self.vth.start()

    def _t(self):
        return round(time.monotonic() - self.t0, 2)

    def _faces(self):
        return sum(f["label"] is not None for f in self.frames)

    def _run(self):
        q = None
        period = 1.0 / float(self.cfg["fps"])
        target = int(self.cfg["target_frames"])
        nxt = 0.0
        ends = []
        try:
            q = self.src.subscribe(qsize=1)
            for name, phase in self.windows:
                if self._stop.is_set() or self._faces() >= target:
                    break
                while not self._stop.is_set() and phase() == "before":     # wait for the speaker to start it
                    time.sleep(0.02)
                if phase() != "open":
                    ends.append(f"{name}: not spoken")
                    continue
                w = [name, self._t(), None]
                self.t_window.append(w)
                self._active.set()
                why = "stopped"
                while not self._stop.is_set():
                    if phase() != "open":
                        why = "prompt over"
                        break
                    if self._faces() >= target:
                        why = f"{target} frames with a face"
                        break
                    try:
                        frame = q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    now = time.monotonic()
                    if now < nxt:
                        continue
                    nxt = now + period
                    k = len(self.frames) + 1
                    crop = str(self.crops / f"{k:04d}_{{label}}.jpg") if self.cfg.get("save_crops", True) else None
                    tic = time.monotonic()
                    label, info = self.eyes.label(frame, crop)
                    dt = time.monotonic() - tic
                    self.t_busy += dt
                    self.frames.append(dict(t=round(now - self.t0, 2), window=name, label=label, info=info,
                                            ms=round(1000 * dt, 1)))
                w[2] = self._t()
                self._active.clear()
                ends.append(f"{name}: {why}")
            self.ended = "; ".join(ends) or "no window"
        except Exception as e:                            # ocular never fails the casualty
            self.error = f"{type(e).__name__}: {e}"
            self.log(f"[ocular] !! stopped: {self.error}")
        finally:
            for w in self.t_window:
                if w[2] is None:
                    w[2] = self._t()
            self._active.clear()
            self._done.set()
            if q is not None:
                self.src.unsubscribe(q)

    def _record(self):
        """The windows as a video (<casualty>/ocular/prompt.mp4, half size): every camera frame, own queue."""
        import cv2
        q, wr = None, None
        scale = float(self.cfg.get("video_scale", 0.5))
        period = 1.0 / float(self.cfg.get("video_fps", 15))   # written at this rate, so it plays at real speed
        nxt = 0.0
        try:
            q = self.src.subscribe(qsize=4)
            while not self._done.is_set():
                try:
                    f = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if not self._active.is_set():
                    continue
                now = time.monotonic()
                if now < nxt:
                    continue
                nxt = max(nxt + period, now)
                if scale != 1.0:
                    f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if wr is None:
                    self.video = self.out / self.video_name
                    wr = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / period,
                                         (f.shape[1], f.shape[0]))
                wr.write(f)
        except Exception as e:
            self.log(f"[ocular] !! video not saved: {e!r}")
        finally:
            if wr is not None:
                wr.release()
            if q is not None:
                self.src.unsubscribe(q)

    def wait(self, timeout=None):
        """Until the windows are over (or target_frames are in). -> True when they are."""
        return self.th is None or self._done.wait(timeout)

    def stop(self, timeout=1.0):
        """Called when the last verbal recording has ended (normally the window closed long before): the frame in
        flight finishes (tens of ms), then the camera is the motor task's alone."""
        if self.th is None:
            return
        self._stop.set()
        self.th.join(timeout)
        self._done.set()

    def result(self):
        from .eyes import LABELS, alertness, vote
        self.stop()
        if getattr(self, "vth", None) is not None:
            self.vth.join(2.0)
        preds = [f["label"] for f in self.frames if f["label"] is not None]
        n_min = int(self.cfg["min_valid_frames"])
        if self.error and not preds:
            decision, reason = "NON-TESTABLE", f"ocular failed: {self.error}"
        elif len(preds) < n_min:
            decision, reason = "NON-TESTABLE", (f"only {len(preds)} frame(s) with a face (< min_valid_frames "
                                                f"{n_min}) out of {len(self.frames)} classified ({self.ended})")
        else:
            decision = vote(preds, self.cfg["threshold"])
            reason = f"eye_classifier vote over {len(preds)} frames with a face ({self.ended})"
        n = max(len(preds), 1)
        res = dict(ocular_alertness=alertness(decision), decision=decision, reason=reason,
                   window_s=self.t_window, ended=self.ended,
                   frames_classified=len(self.frames), frames_with_face=len(preds),
                   **{f"{LABELS[i]}_pct": round(100 * preds.count(i) / n, 1) for i in range(3)},
                   ms_per_frame=round(1000 * self.t_busy / max(len(self.frames), 1), 1),
                   video=str(self.video) if self.video else None, error=self.error)
        (self.out / "ocular.json").write_text(json.dumps(dict(res, frames=self.frames), indent=2) + "\n")
        return res
