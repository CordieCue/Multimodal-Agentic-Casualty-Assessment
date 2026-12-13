#!/usr/bin/env python3
"""Motion.settle (teleops 2026-10-21, the casualty flow): the movement check is judged at a deadline on the frames the
detector has checked by then - the rest of the queue is dropped, never waited for (CASUALTY_FLOW_PLAN.md rule 4).
The real detector (ParallelSlightMotionDetector) on 120 synthetic 720x1280 frames queued at once; in teleops_humble:
    sudo podman exec -w /opt/teleops teleops_humble python3 tests/motion_settle_check.py"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "triage" / "motor"), str(HERE / "triage")]
from ma.motion import Motion  # noqa: E402

N, WAIT = 120, 1.0
rng = np.random.default_rng(0)
base = rng.integers(0, 255, (1280, 720, 3), dtype=np.uint8)
pose = dict(box=np.array([200.0, 300.0, 520.0, 1100.0]),
            kps=np.array([[360.0, 400.0]] * 17) + rng.normal(0, 60, (17, 2)), conf=np.full(17, 0.9))
m = Motion(15.0, {}, threaded=True, parallel=True)
for i in range(N):
    m.update(np.roll(base, i % 3, axis=0), pose)          # a little movement, so the detector does real work
t0 = time.monotonic()
checked, dropped = m.settle(time.monotonic() + WAIT)
waited = time.monotonic() - t0
s = m.summary(0)
m.close()
ok = (0 < checked < N and dropped > 0 and s["frames"] == len(m.rows) and waited < WAIT + 0.6)
print(f"{'PASS' if ok else 'FAIL'}  {N} frames queued, settle({WAIT:g} s): {checked} checked, {dropped} dropped, "
      f"returned after {waited:.2f} s; summary over {s['frames']} frames, judged {s['judged_frac']:.0%}, "
      f"{np.mean(m.ms):.0f} ms per frame")
sys.exit(0 if ok else 1)
