#!/usr/bin/env python3
"""Proof that the parallel motion detector (triage/motor/ma/motion.py ParallelSlightMotionDetector) gives the SAME
numbers as the validated one (pose_eval motion2.SlightMotionDetector), and how much faster it is, on a casualty's
saved response (<casualty>/motor/04_response/frames.avi + track.npz).

    ./humble.sh run tests/motion_parallel_check.py /data/triage_runs/<casualty>/motor/04_response
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "triage" / "motor"), str(HERE / "triage" / "pose_eval")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ma.motion import ParallelSlightMotionDetector, motion_params  # noqa: E402
from pose_eval.motion2 import SlightMotionDetector  # noqa: E402


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    z = np.load(d / "track.npz", allow_pickle=True)
    fps = float(z["fps"])
    cap = cv2.VideoCapture(str(d / "frames.avi"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    n = min(len(frames), len(z["boxes"]))
    p = motion_params(fps)
    print(f"{d}: {n} frames at {fps:.1f} fps, {frames[0].shape[1]}x{frames[0].shape[0]}, baselines {p['ks']}")
    out = {}
    for name, cls in (("original (one after another)", SlightMotionDetector),
                      ("parallel (at the same time)", ParallelSlightMotionDetector)):
        det = cls(fps, dict(p))
        ms, rows = [], []
        for i in range(n):
            box = z["boxes"][i]
            box = None if not np.all(np.isfinite(box)) else box
            t = time.perf_counter()
            r = det.update(frames[i], box, z["keypoints"][i], z["confidences"][i])
            ms.append((time.perf_counter() - t) * 1000)
            rows.append((r.moving, round(r.score, 9), r.joint, r.k, r.judged))
        if hasattr(det, "close"):
            det.close()
        out[name] = rows
        busy = [m for m in ms if m > 5]
        print(f"  {name:<30} {np.mean(ms):7.1f} ms/frame (median {np.median(busy or ms):.1f}, max {max(ms):.1f}) "
              f" ->  {sum(ms) / 1000:.1f} s for the {n / fps:.1f} s of video")
    a, b = out.values()
    diff = [i for i in range(n) if a[i] != b[i]]
    print(f"  identical: {'YES' if not diff else 'NO'} ({n - len(diff)}/{n} frames the same"
          + (f"; first difference at frame {diff[0]}: {a[diff[0]]} vs {b[diff[0]]}" if diff else "") + ")")
    print(f"  verdict: moving={any(r[0] for r in a)} peak {max(r[1] for r in a):.2f} (original)  |  "
          f"moving={any(r[0] for r in b)} peak {max(r[1] for r in b):.2f} (parallel)")
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
