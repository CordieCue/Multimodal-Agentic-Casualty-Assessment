#!/usr/bin/env python3
"""The casualty flow's ORDER and TIMING, offline (teleops 2026-10-21): casualty_flow.CasualtyFlow driven by stand-ins
with the step times measured on the rover (CASUALTY_FLOW_PLAN.md section 4, "now"), time compressed SCALE x. No
models, camera, Pico or speaker. Every case A-F of the plan's section 4 must give its verdict time (+-TOL s) and keep
the rules of section 8 (one sound at a time, 2 s between a prompt's / take's end and the next prompt, no prompt during
a take); C and B/A must stop take 2 when take 1 comes back NORMAL.

    python3 tests/casualty_flow_check.py          -> one line per case, PASS / FAIL, exit 1 on any FAIL"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import casualty_flow as CF  # noqa: E402

SCALE = 0.1                     # 1 plan second = 0.1 s here
TOL = 0.35                      # plan seconds
T = dict(posture=2.0, motor_prompt=5.59, response=5.0, verbal_prompt=6.43, take=9.4, process=16.5, obey_after=2.0,
         grace=2.0)
CF.GAP_S *= SCALE
CF.OCULAR_MIN_S *= SCALE


def sleep(s):
    time.sleep(s * SCALE)


class Log:
    def __init__(self):
        self.t0, self.ev, self.lock = time.monotonic(), [], threading.Lock()

    def __call__(self, what):
        with self.lock:
            self.ev.append((round((time.monotonic() - self.t0) / SCALE, 2), what))


class Round:
    def __init__(self, n):
        self.n, self.result, self.error, self.t_prompt_end = n, None, None, None
        self.prompt_end, self.done = threading.Event(), threading.Event()


class FakeSession:
    def __init__(self):
        self.ended, self.rounds, self.test, self.path, self.flags = False, [], "raise_arm", [], []
        self.cfg = {"motion": {"min_judged_frac": 0.3}}

    def flag(self, f):
        self.flags.append(f)


class FakeMotor:
    def __init__(self, case, log, on_frames):
        self.case, self.log, self.s, self.on_frames = case, log, FakeSession(), on_frames

    def posture(self):
        self.log("posture start")
        sleep(T["posture"])
        self.log("posture end")
        self.on_frames("posture", [{}, {}])
        lying = self.case["posture"] == "lying"
        return dict(posture=self.case["posture"], branch=self.case["posture"], support=None, people=30, frames=30,
                    prompt=lying, result=None if lying else "NORMAL", reason=None if lying else "standing")

    def start_round(self, n):
        rd = Round(n)
        self.s.rounds.append(n)

        def run():
            self.log(f"motor prompt {n} start")
            sleep(T["motor_prompt"])
            self.log(f"motor prompt {n} end")
            rd.t_prompt_end = time.monotonic()
            rd.prompt_end.set()
            obeyed = self.case["obeys"]
            sleep(T["obey_after"] if obeyed else T["response"])
            self.log(f"motor response {n} end")
            if obeyed:
                self.on_frames("obeyed", [{}, {}])
            rd.result = dict(verdict="OBEYED" if obeyed else "NOT_OBEYED",
                             per_source={"y": dict(hold_complete_s=1.0)}, decided_by=["y"])
            rd.done.set()
        threading.Thread(target=run, daemon=True).start()
        return rd

    def movement(self):
        sleep(T["grace"])
        self.log("movement judged")
        return {"motion": dict(moving=True, peak_score=2.0, peak_joint="wrist", peak_round=2, judged_frac=0.9,
                               frames=100, dropped=10)}

    def finish(self, result, why):
        self.log(f"motor verdict {result}")
        return dict(motor_alertness=result, reason=why, path=[], flags=[], folder=None, posture=self.case["posture"])

    def close(self):
        pass


class FakeVerbal:
    def __init__(self, case, log):
        self.case, self.log = case, log
        self.normal, self.n_max, self.processed = threading.Event(), 2, {}
        self.q, self.lock = [], threading.Lock()
        self.worker_free = time.monotonic()

    def take(self, n, cancel=None, on_event=None):
        def ev(name):
            if on_event:
                on_event(name)

        def wait(sec):                              # -> False: cancelled
            end = time.monotonic() + sec * SCALE
            while time.monotonic() < end:
                if cancel is not None and cancel.is_set():
                    return False
                time.sleep(0.002)
            return True
        if cancel is not None and cancel.is_set():
            return "cancelled"
        self.log(f"verbal prompt {n} start")
        ev("prompt_start")
        if not wait(T["verbal_prompt"]):
            self.log(f"verbal prompt {n} stopped")
            return "cancelled"
        self.log(f"verbal prompt {n} end")
        ev("prompt_end")
        self.log(f"take {n} start")
        ev("record_start")
        ok = wait(T["take"])
        self.log(f"take {n} {'end' if ok else 'stopped'}")
        ev("record_end")
        if not ok:
            return "cancelled"
        done = self.processed.setdefault(n, threading.Event())
        normal = self.case["normal"] and n == 1

        def process():
            with self.lock:                          # one take after the other
                if self.normal.is_set():
                    done.set()
                    return
                sleep(T["process"])
                self.log(f"take {n} result {'NORMAL' if normal else 'ABNORMAL'}")
                if normal:
                    self.normal.set()
                done.set()
        threading.Thread(target=process, daemon=True).start()
        return "recorded"

    def known(self, n):
        e = self.processed.get(n)
        return e is None or e.is_set()

    def close(self):
        for e in list(self.processed.values()):
            e.wait()
        self.log("verbal result in")


class FakeRunner:
    def __init__(self, case, log):
        self.case, self.log = case, log
        self.motor_models = object()
        self.mcfg = {"prompt": {"attempts": 2}, "timing": {"response_s": T["response"] * SCALE}}

    def motor_flow(self, cas, cid, support=None, on_frames=None):
        return FakeMotor(self.case, self.log, on_frames)

    def verbal_open(self, cas, t0, wavs=None):
        self.verbal = FakeVerbal(self.case, self.log)
        return self.verbal


class FakeTrauma:
    def __init__(self, log):
        self.log = log

    def add_frames(self, label, frames, source=""):
        self.log(f"frames {label}")

    def close_casualty(self, why):
        self.log("trauma run closed")

    def ocular_window(self, label, until, min_s=0.0):
        self.log(f"ocular opens ({label})")


CASES = {   # the plan's section 4: verdict "now" = the last result in (before "Recording completed.")
    "A standing, verbal NORMAL": (dict(posture="standing", obeys=None, normal=True), 34.3),
    "E standing, verbal not NORMAL": (dict(posture="standing", obeys=None, normal=False), 52.2),
    "B lying, obeyed, verbal NORMAL": (dict(posture="lying", obeys=True, normal=True), 41.9),
    "F lying, obeyed, verbal not NORMAL": (dict(posture="lying", obeys=True, normal=False), 59.8),
    "C lying, not obeyed, verbal NORMAL": (dict(posture="lying", obeys=False, normal=True), 41.9),
    "D lying, not obeyed, verbal not NORMAL": (dict(posture="lying", obeys=False, normal=False), 67.3),
}


def rules(ev):
    """CASUALTY_FLOW_PLAN.md section 8 on the event list -> [problems]."""
    bad, sounds = [], []                             # (start, end, what): prompts and takes
    opened = {}
    for t, w in ev:
        for kind in ("motor prompt", "verbal prompt", "take"):
            if w.startswith(kind + " ") and w.split()[-1] == "start":
                opened[w[:-6]] = t
            elif w.startswith(kind + " ") and w.split()[-1] in ("end", "stopped") and w[:w.rfind(" ")] in opened:
                sounds.append((opened.pop(w[:w.rfind(" ")]), t, w[:w.rfind(" ")]))
    sounds.sort()
    for (s1, e1, w1), (s2, e2, w2) in zip(sounds, sounds[1:]):
        if s2 < e1 - 0.05:
            bad.append(f"{w2} starts at {s2} during {w1} ({s1}-{e1})")
        elif "prompt" in w2 and s2 - e1 < 2.0 - 0.15 and not (w1.startswith("verbal prompt") and w2.startswith("take")):
            bad.append(f"{w2} starts {s2 - e1:.2f} s after {w1} ended (< 2 s)")
    return bad


def main():
    fails = 0
    for name, (case, want) in CASES.items():
        log = Log()
        runner = FakeRunner(case, log)
        flow = CF.CasualtyFlow(runner, FakeTrauma(log), "/tmp/x", "casualty_test", log.t0)
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            out = flow.run()
        ev = log.ev
        last = next(t for t, w in ev if w == "verbal result in")
        problems = rules(ev)
        if abs(last - want) > TOL:
            problems.append(f"verdict at {last:.1f} s, the plan says {want:.1f} s")
        if case["normal"] and not any("take 2 stopped" in w or "verbal prompt 2 stopped" in w for _, w in ev) \
                and any(w == "take 2 start" for _, w in ev):
            problems.append("take 2 not stopped although take 1 is NORMAL")
        if not case["normal"] and not any(w == "take 2 end" for _, w in ev):
            problems.append("no take 2 although take 1 is not NORMAL")
        if case["obeys"] is False and not any(w == "movement judged" for _, w in ev):
            problems.append("no movement check")
        if case["obeys"] is False:
            mv = next(t for t, w in ev if w == "movement judged")
            r2 = next(t for t, w in ev if w == "motor response 2 end")
            if mv - r2 > T["grace"] + TOL:
                problems.append(f"movement judged {mv - r2:.1f} s after response 2 (> {T['grace']} s)")
        if not any(w == "trauma run closed" for _, w in ev):
            problems.append("the trauma run was not closed")
        frames = [w for _, w in ev if w.startswith("frames ")]
        want_frames = ["frames posture"] + (["frames obeyed"] if case["obeys"] else [])
        if frames != want_frames:
            problems.append(f"trauma frames {frames}, expected {want_frames}")
        closed = next(t for t, w in ev if w == "trauma run closed")
        motor_v = next(t for t, w in ev if w.startswith("motor verdict"))
        if closed < motor_v - 0.05 or closed - motor_v > TOL:
            problems.append(f"trauma run closed at {closed}, the motor verdict at {motor_v}")
        print(f"{'PASS' if not problems else 'FAIL'}  {name:42s} verdict {last:5.1f} s (plan {want:4.1f})  "
              f"motor {out['motor'] and out['motor']['motor_alertness']}  rounds {out['rounds']}")
        for t, w in ev:
            print(f"        {t:6.2f}  {w}")
        for p in problems:
            print(f"   !! {p}")
        fails += bool(problems)
    print("ALL PASS" if not fails else f"{fails} case(s) FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
