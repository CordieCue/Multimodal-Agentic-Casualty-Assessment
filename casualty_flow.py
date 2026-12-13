"""The per-casualty flow (teleops 2026-10-21, CASUALTY_FLOW_PLAN.md): posture first, then the motor and the verbal
tasks take turns on the speaker, 2 s apart, while the camera work (the motor response, the ocular task) runs in the
background. Each test is repeated at most once, and only when its first result is not NORMAL.

    HOLD (the trigger) -> posture (2 s; the 2 posture trauma frames -> the DGX at once)
      standing / sitting unsupported / nobody:  verbal prompt 1 at once (the ocular window opens with it)
      lying / sitting supported:  motor prompt 1 (the ocular window opens with it; the response is watched in the
                                  background for response_s after the speech) -> 2 s -> verbal prompt 1
    take 1 at once when verbal prompt 1 ends -> processed in the background
    motor not NORMAL:        2 s after take 1 -> motor prompt 2 -> response 2 (background)
    take 1 not NORMAL, or its result not in yet:  2 s after motor prompt 2 (else after take 1) -> verbal prompt 2 ->
                             take 2; stopped the moment take 1 comes back NORMAL
    motor still not obeyed:  the movement check, judged 2 s after response 2 ends (the frames checked by then)
    verdict: verbal (the first NORMAL take, else the last), motor, ocular; the trauma run closes with the motor
             verdict (2 posture frames + 2 of the held arm when a prompt was obeyed); no angle clips, no Change.

Rules (CASUALTY_FLOW_PLAN.md section 8): one sound at a time; GAP_S of silence between the END of a prompt (or a
take) and the START of the next prompt; the mics record only during takes; camera work never blocks the speaker.
--verbal-first (Audio_Thread.py) keeps the old order (two takes, then the motor task, then the angle clips)."""
from __future__ import annotations

import threading
import time
import traceback

import timings

GAP_S = 2.0                 # silence between the end of a prompt (or a take) and the start of the next prompt
OCULAR_MIN_S = 5.0          # an ocular window is open at least this long (no speaker: a prompt takes no time)
WAIT_MAX_S = 120.0          # no wait for a step of the flow is longer (then it goes on, said)
NORMAL = "NORMAL"


class Timeline:
    """The casualty's clock: each step as it happens, s since HOLD ([flow] lines: the console's debug mode, and the
    run's debug .txt) -> decision.json "timeline"."""

    def __init__(self, t0):
        self.t0, self.events = t0, []

    def __call__(self, what, t=None):
        t = round((time.monotonic() if t is None else t) - self.t0, 2)
        self.events.append((what, t))
        print(f"[flow] +{t:.1f}s {what}", flush=True)
        return t


class Speaker:
    """Whose turn on the speaker: one sound at a time, and GAP_S of silence between the end of a prompt (or a take)
    and the start of the next prompt. The flow calls wait() before every prompt and ended() when a prompt or a take
    is over."""

    def __init__(self):
        self.free_at = None

    def wait(self, cancel=None):
        """Until GAP_S after the last prompt / take ended (at once when nothing played yet). -> False: cancel was set."""
        while True:
            if cancel is not None and cancel.is_set():
                return False
            left = 0.0 if self.free_at is None else self.free_at + GAP_S - time.monotonic()
            if left <= 0:
                return True
            time.sleep(min(left, 0.02))

    def ended(self, t=None):
        self.free_at = time.monotonic() if t is None else t


class DummyVerbal:
    """--audio-dummy: a stand-in for the verbal task (no prompt, Pico or verbal models) with the real one's calls:
    each take is `sec` of "Listening" (the face check still runs); the result is DUMMY (not NORMAL: take 2 always)."""

    def __init__(self, runner, sec):
        self.runner, self.sec = runner, float(sec)
        self.normal, self.marks, self.n_max = threading.Event(), {}, 2

    def take(self, n, cancel=None, on_event=None):
        import countdown
        if getattr(self.runner, "face_on", False):
            self.runner.face_xy(n)
        for name in ("prompt_start", "prompt_end", "record_start"):
            if on_event is not None:
                on_event(name)
        countdown.countdown(self.sec, "Listening", tag="audio", stop=cancel,
                            end_text=f"Recorded (attempt {n}, dummy)", stopped_text=f"Stopped (attempt {n}, dummy)")
        if on_event is not None:
            on_event("record_end")
        return "recorded"

    def known(self, n):
        return True

    def close(self):
        return None


class CasualtyFlow:
    """One casualty, start to verdict (Audio_Thread.AudioController._assess_flow runs it).
        runner     utils-audio_thread.TriageRunner (the models, the camera)
        trauma     Trauma_Thread.TraumaThread or None (--skip-trauma: no trauma frames, no ocular)
        audio:     "real" | "dummy" | None (--skip-audio);  motor: run the motor task (posture is run whenever the
                   pose model is there: its frames are the trauma frames)
    run() -> dict(audio, motor, ocular, frames, timeline, rounds, t_audio, t_motor, t_ocular).
    t_motor_seen: when the motor result was OBSERVED, on the wall clock (the ICD report's time_ago): the posture's end
    (no prompt), the arm held (obeyed), the last response window's end (the movement check), else the verdict."""

    def __init__(self, runner, trauma, cas, cid, t0, audio="real", motor=True, wavs=None, support=None,
                 dummy_sec=8.0, notify=None, hold_run=False, snap=None, hold_frames=False):
        self.runner, self.trauma, self.cas, self.cid = runner, trauma, cas, cid
        self.audio_mode, self.motor_on, self.wavs, self.support = audio, motor, wavs, support
        self.dummy_sec = dummy_sec
        self.tl, self.spk = Timeline(t0), Speaker()
        self.t0 = t0
        self.notify = notify or (lambda text: None)
        self.frames_sent, self.run_open, self._run_lock = {}, False, threading.Lock()
        self.snap = snap or (lambda key: None)          # IRIS: snap(key) = the proof frame of NOW (when a feed starts)
        self._snapped = set()
        self.hold_run = hold_run                         # True: the trauma run stays open after the motor verdict - the
                                                         # verdict decides (trauma needed: a 2nd angle joins it, 2026-10-22)
        self.t_audio = self.t_motor = self.t_ocular = None
        self.t_posture = self.t_motor_seen = None           # time.monotonic() / time.time() (see the docstring)
        self.verbal_marks = {}                           # (take, event) -> time.monotonic()
        self._feed_th = self._feed_stop = None           # the main feed (--trauma-main-feed), in the background
        # hold_frames (2026-11-04, the user): the trauma frames wait for the verbal result - release(send) after it:
        # sent to the DGX (verbal not NORMAL: the vision trauma) or dropped (verbal NORMAL: the answer is the trauma)
        self.hold_frames, self.released, self.held, self._drop = hold_frames, False, [], False
        self.frames_held = {}                            # label -> frames kept back (and then dropped / sent)
        self.kept = []                                   # release(): the frames it released [(label, frames)]

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _wait(self, event, what):
        if not event.wait(WAIT_MAX_S):
            print(f"[audio] !! waited {WAIT_MAX_S:g} s for {what} - going on", flush=True)
            return False
        return True

    def _frames(self, label, frames):
        """MotorFlow -> the trauma frames of this casualty (a segment of its run, to the DGX). hold_frames: kept until
        release() (the verbal result decides)."""
        with self._run_lock:
            if self._drop:                               # released as "dropped": frames after it are dropped too
                self.frames_held[label] = self.frames_held.get(label, 0) + len(frames)
                self.tl(f"trauma frames: {label} ({len(frames)}) dropped")
                return
            if self.hold_frames and not self.released:
                self.held.append((label, frames))
                self.frames_held[label] = self.frames_held.get(label, 0) + len(frames)
                self.tl(f"trauma frames: {label} ({len(frames)}) kept until the verbal result")
                return
        self._send(label, frames)

    def _send(self, label, frames):
        self.frames_sent[label] = len(frames)
        self.tl(f"trauma frames: {label} ({len(frames)}) to the DGX")
        if self.trauma is not None:
            with self._run_lock:
                self.trauma.add_frames(label, frames, source=f"{label}, {self.cid}")
                self.run_open = True

    def release(self, send, why=""):
        """The verbal result is in (hold_frames): the frames kept back go to the DGX (send) or are dropped; frames
        that come later go straight through (send) or are dropped too. -> the number of frames sent / dropped."""
        with self._run_lock:
            if self.released:
                return 0
            self.released, held, self.held = True, self.held, []
            self.kept = list(held)
            self._drop = not send                        # (later frames: dropped as well - see _frames)
        n = sum(len(f) for _, f in held)
        if send:
            for label, frames in held:
                self._send(label, frames)
        self.tl(f"trauma frames: {n} {'to the DGX' if send else 'dropped'}" + (f" ({why})" if why else ""))
        return n

    def _close_run(self, why):
        """The casualty's trauma run closes (-> the DGX's final verdict) once no more frames can come from the flow
        (hold_run: the caller closes it after the verdict, or after a 2nd angle)."""
        with self._run_lock:
            if self.trauma is not None and self.run_open and not self.hold_run:
                self.run_open = False
                self.trauma.close_casualty(f"{self.cid}: {why}")

    def _verbal_event(self, n):
        def on(name):
            self.verbal_marks[(n, name)] = time.monotonic()
            if name == "record_start":                   # the mics start: the verbal report's proof frame
                self.snap(f"verbal_{n}")
            self.tl(f"verbal {'take' if name.startswith('record') else 'prompt'} {n} "
                    f"{'starts' if name.endswith('start') else 'ends'}")
        return on

    def _ocular(self, label, until):
        if self.trauma is not None:
            if "ocular" not in self._snapped:            # the eyes' feed starts: the ocular report's proof frame
                self._snapped.add("ocular")
                self.snap("ocular")
            self.tl(f"ocular window opens ({label})")
            self.trauma.ocular_window(label, until, min_s=OCULAR_MIN_S)

    def _main_feed_start(self, mf):
        """--trauma-main-feed (2026-10-23, the user): the main angle's feed, in the background from the posture on
        (runner.main_feed: the camera, scored with the motor task's newest pose) -> its best frames to the DGX, a
        segment of this casualty's run like the posture's. Not with no Trauma_Thread."""
        if self.trauma is None or not hasattr(self.runner, "main_feed"):
            return
        self._feed_stop = threading.Event()
        latest = (lambda: mf.latest) if mf is not None else None

        def feed():
            try:
                self.runner.main_feed(latest, self._frames, self._feed_stop)
            except Exception as e:                       # never stops the flow
                print(f"[motor] !! main feed failed: {e!r}", flush=True)
        self._feed_th = threading.Thread(target=feed, name="main-feed", daemon=True)
        self._feed_th.start()
        self.tl("main feed starts")

    def _main_feed_end(self):
        """The casualty's verdict is next: the main feed ends now (its frames so far go to the DGX) - it never delays
        the flow."""
        if self._feed_th is not None:
            self._feed_stop.set()
            self._feed_th.join(15)
            self._feed_th = None

    # ---- the flow ------------------------------------------------------------------------------------------------
    def run(self):
        tl, spk, runner = self.tl, self.spk, self.runner
        verbal = None
        if self.audio_mode == "real":
            verbal = runner.verbal_open(self.cas, self.t0, wavs=self.wavs)
        elif self.audio_mode == "dummy":
            print("[audio] Audio task: dummy", flush=True)
            verbal = DummyVerbal(runner, self.dummy_sec)
        n_verbal = verbal.n_max if verbal is not None else 0
        mf = mf_open = p = r1 = r2 = motor_th = None
        self.motor, self._r2, self._r2_known = None, None, threading.Event()
        try:
            # 1 posture (the pose model is there: the motor task, or the face check of the audio task)
            if runner.motor_models is not None:
                mf = runner.motor_flow(self.cas, self.cid, support=self.support, on_frames=self._frames)
                tl("posture starts")
                self.snap("start")                         # the camera feed starts: motor, trauma, priority proofs
                self._main_feed_start(mf)                  # --trauma-main-feed: in the background, from now on
                with timings.timer("casualty", "flow: posture"):
                    p = mf.posture()
                self.t_posture = time.monotonic()
                tl(f"posture: {p['posture']}" + (f" ({p['support']})" if p.get("support") else ""))
            prompt_motor = bool(self.motor_on and p is not None and p["prompt"])
            n_motor = int(runner.mcfg["prompt"]["attempts"]) if prompt_motor else 0
            if mf is not None and not prompt_motor:
                self._close_run("posture frames only")    # no prompt: no obeyed frames will come

            # 2 motor prompt 1 (+ the ocular window: the prompt and its response)
            resp_s = float(runner.mcfg["timing"]["response_s"])
            if prompt_motor:
                r1 = mf.start_round(1)
            if mf is not None:                             # the motor verdict, in the background, the moment it is
                motor_th = threading.Thread(target=self._motor_final, args=(mf, p, r1, n_motor),   # known (posture /
                                            name="motor-verdict", daemon=True)                     # obeyed / the
                motor_th.start()                                                                    # movement check)
                mf_open, mf = mf, None                     # (that thread finishes and closes it)
            if prompt_motor:
                tl("motor prompt 1 starts")
                self._ocular("motor prompt 1", lambda: (r1.t_prompt_end + resp_s) if r1.prompt_end.is_set() else None)
                self._wait(r1.prompt_end, "motor prompt 1 to end")
                spk.ended(r1.t_prompt_end)
                tl("motor prompt 1 ends - response 1 watched in the background", r1.t_prompt_end)

            # 3 + 4 verbal prompt 1 (2 s after motor prompt 1), take 1 at once when it ends
            if verbal is not None:
                spk.wait()
                if not prompt_motor:                       # no motor prompt: the eyes while verbal prompt 1 plays
                    self._ocular("verbal prompt 1", lambda: self.verbal_marks.get((1, "prompt_end")))
                with timings.timer("casualty", "flow: verbal prompt 1 + take 1"):
                    st = verbal.take(1, on_event=self._verbal_event(1))
                spk.ended()
                self.t_audio = time.time()
                if st != "recorded":
                    tl(f"take 1: {st}")
            elif not prompt_motor and p is not None:        # no audio, no motor prompt: the eyes for OCULAR_MIN_S
                opened = time.monotonic()
                self._ocular("after the posture", lambda: opened)

            # motor round 1's result (judged long before, unless there was no take to wait for)
            if r1 is not None:                             # (the motor verdict thread logs its result)
                self._wait(r1.done, "motor response 1")
            motor_more = r1 is not None and self._round2(mf_open, r1, n_motor)
            verbal_more = verbal is not None and n_verbal >= 2 and not verbal.normal.is_set()

            # 5 motor round 2 (2 s after take 1); its verdict thread waits for it
            if motor_more:
                spk.wait()
                r2 = self._r2 = mf_open.start_round(2)
                self._r2_known.set()
                tl("motor prompt 2 starts")
                self._wait(r2.prompt_end, "motor prompt 2 to end")
                spk.ended(r2.t_prompt_end)
                tl("motor prompt 2 ends - response 2 watched in the background", r2.t_prompt_end)
            self._r2_known.set()

            # 6 verbal round 2 (2 s after motor prompt 2, else after take 1): take 1's result may not be in yet -
            #   started anyway, stopped the moment it comes back NORMAL
            if verbal_more:
                if not verbal.known(1):
                    tl("take 1's result not in yet - verbal round 2 starts anyway (stopped if take 1 is NORMAL)")
                if spk.wait(cancel=verbal.normal):
                    with timings.timer("casualty", "flow: verbal prompt 2 + take 2"):
                        st = verbal.take(2, cancel=verbal.normal, on_event=self._verbal_event(2))
                    spk.ended()
                    tl(f"verbal round 2: {st}")
                    if st == "recorded":
                        self.t_audio = time.time()
                else:
                    print("[audio] Attempt 2: not needed (attempt 1 is NORMAL)", flush=True)
                    tl("verbal round 2 not needed (take 1 is NORMAL)")

            if motor_th is not None:
                motor_th.join()
            self._close_run("motor verdict in")
        except Exception:
            traceback.print_exc()
            if getattr(verbal, "jobs", None) is not None:   # its processing thread ends after the recorded takes
                verbal.jobs.put(None)
            if self._feed_stop is not None:                 # the main feed stops too
                self._feed_stop.set()
            raise
        finally:
            self._r2_known.set()                           # (an error: the verdict thread goes on without round 2)
            if mf is not None:                             # an error before the motor verdict: the camera feed let go
                mf.close()
            if motor_th is not None:
                motor_th.join(60)
            self._close_run("casualty ended")

        # the verbal result (the takes still being processed)
        if verbal is not None:
            with timings.timer("casualty", "flow: waiting for the takes' processing"):
                verbal.close()
            tl("verbal result in")
        self._main_feed_end()                              # the verdict is next: the main feed ends (frames sent)
        return dict(motor=self.motor, posture=p, rounds=[r.n for r in (r1, r2) if r is not None])

    @staticmethod
    def _round2(mf, r1, n_motor):
        """Motor round 2? Round 1 was judged and not obeyed (no error, the camera still there) and the config has 2."""
        return (r1.done.is_set() and r1.error is None and r1.result is not None and r1.result["verdict"] != "OBEYED"
                and n_motor >= 2 and not mf.s.ended)

    def _motor_final(self, mf, p, r1, n_motor):
        """The motor verdict thread: waits for round 1 (and round 2 when the flow starts one: _r2_known) ->
        _motor_verdict -> self.motor; the trauma run closes (no more frames can come)."""
        try:
            r2 = None
            if r1 is not None:
                r1.done.wait()
                if self._round2(mf, r1, n_motor):          # the flow starts round 2 in its turn (after take 1)
                    self._r2_known.wait()
                    r2 = self._r2
            self.motor = self._motor_verdict(mf, p, r1, r2)
        except Exception as e:
            traceback.print_exc()
            print(f"[motor] !! the motor verdict failed: {e!r}", flush=True)
            try:                                            # still a verdict (and decision.json) for the casualty
                self.motor = self._finish(mf, "NOT_TESTABLE", f"pipeline error: {e!r}")
            except Exception:
                mf.close()
        finally:
            self._close_run("motor verdict in")

    def _finish(self, mf, result, why, seen=None):
        """seen: when the result was observed (time.monotonic()); None = now."""
        with timings.timer("casualty", "flow: motor verdict (recordings closed)"):
            m = mf.finish(result, why)
        self.t_motor = time.time()
        self.t_motor_seen = self.t_motor - (time.monotonic() - seen) if seen is not None else self.t_motor
        self.tl(f"motor verdict: {m['motor_alertness']}")
        print(f"[motor] motor: {m['motor_alertness']} ({m['reason']})"
              + (f"  FLAGS: {' | '.join(m['flags'])}" if m["flags"] else ""), flush=True)
        return m

    def _motor_verdict(self, mf, p, r1, r2):
        """posture / rounds -> the motor verdict (MotorFlow.finish) and its console line."""
        tl = self.tl
        seen = None                                          # when the result was observed (time.monotonic())
        if not self.motor_on:
            result, why = None, None
        elif p["result"] is not None:
            result, why, seen = p["result"], p["reason"], self.t_posture
        else:
            last = r2 or r1
            self._wait(last.done, f"motor response {last.n}")
            tl(f"motor response {last.n}: {(last.result or {}).get('verdict', 'ERROR')}")
            v = (last.result or {}).get("verdict")
            if last.error is not None:
                result, why = "NOT_TESTABLE", f"pipeline error: {last.error!r}"
            elif v == "OBEYED":
                ps = last.result["per_source"][last.result["decided_by"][0]]
                result, why = NORMAL, (f"obeyed prompt {last.n} (hold complete {ps['hold_complete_s']} s after "
                                       f"it)")
                if last.t_prompt_end is not None and isinstance(ps.get("hold_complete_s"), (int, float)):
                    seen = last.t_prompt_end + float(ps["hold_complete_s"])     # the arm held
            elif mf.s.ended and not mf.s.rounds:
                result, why = "NOT_TESTABLE", "camera feed ended before the prompt"
            else:
                if v == "ALREADY_IN_POSE":
                    mf.s.flag(f"{mf.s.test}: pose already held before the prompt - not a response; motion decides "
                              "(check by hand)")
                elif v == "NOT_ASSESSABLE":
                    mf.s.flag(f"{mf.s.test}: arms not visible enough to judge the prompt; motion decides")
                tl("movement check: judged now (the frames checked by then)")
                if last.t_prompt_end is not None:                # watched until the last response window's end
                    seen = last.t_prompt_end + float(self.runner.mcfg["timing"]["response_s"])
                with timings.timer("casualty", "flow: movement check"):
                    mo = mf.movement()["motion"]
                mf.s.path.append(f"motion={'moving' if mo['moving'] else 'still'}")
                if mo["moving"]:
                    result, why = "ABNORMAL", (f"did not obey; movement seen (peak {mo['peak_score']} at "
                                               f"{mo['peak_joint']}, round {mo['peak_round']})")
                elif mo["judged_frac"] < float(mf.s.cfg["motion"]["min_judged_frac"]):
                    result, why = "NOT_TESTABLE", (f"did not obey; motion could only be judged in "
                                                   f"{mo['judged_frac']:.0%} of the {mo['frames']} frames checked "
                                                   f"(camera moving / person lost)")
                else:
                    result, why = "ABSENT", (f"did not obey; no movement ({mo['frames']} frames checked, "
                                             f"{mo['dropped']} not in time)")
        if result is None:                                   # --skip-motor: the posture was for the trauma frames
            mf.finish("NOT_TESTABLE", "motor task skipped (--skip-motor): posture for the trauma frames only")
            tl("motor task skipped")
            return None
        return self._finish(mf, result, why, seen)
