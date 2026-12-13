#!/usr/bin/env python3
"""Combined casualty triage: VERBAL test first, then MOTOR alertness, overlapped to take the least time.

  ./run.sh live C07  |  ./run.sh repeat  |  ./run.sh test VIDEO TAKE1.wav [TAKE2.wav]     (see README.md)
  python triage.py --camera 0 --id C07                    live: camera + speaker + Pico mic array
  python triage.py --video V.avi --verbal-wav A.wav [B.wav] --no-speaker     test without camera / mic / speaker
  --set verbal.record_s=12 --set motor.timing.response_s=6                      any setting of config.yaml

Timeline of one casualty (both start at t = 0):
  verbal thread   prompt 1 -> record 10 s -> process 1 --NORMAL--------------------------------> free
                                                       \\--else--> prompt 2 -> record 10 s -> free -> process 2
  camera (main)   posture 2 s (+ support) -> keeps tracking (baseline) ......................... wait for free
                  -> motor prompt 1 -> response --not obeyed--> motor prompt 2 -> response -> motion check
The motor prompt starts the moment the verbal test no longer needs the speaker / microphones ("free"), so the
two never overlap; verbal pass 2 is processed while the motor test runs.  Standing / unsupported sitting need
no motor prompt.  After the last recording "Recording completed." is spoken (config finish:), and once the
result is saved the optional finish.handoff_command hands control back to the AVIO pipeline.  Output: runs/<id>__<time>/  verbal/ (attempt_N/, verbal.json, triage.json)  motor/ (the motor
pipeline's step folders)  decision.json (both results + the timeline).
Self-contained package (triage_system/): verbal/ = pipeline_v1_standalone copy, motor/ = alertness_pipeline copy,
pose_eval/ = the tuned posture / motion / arm rules + YOLO weights; one settings file: config.yaml."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "motor"))

from ma import config as MC  # noqa: E402


def load_cfg(path, sets):
    """config.yaml (one file) + --set a.b.c=value overrides.  The motor section is merged over the motor defaults
    (motor/config.yaml), so a value missing here falls back to the default."""
    cfg = yaml.safe_load(open(path or HERE / "config.yaml"))
    for s in sets:
        k, v = s.split("=", 1)
        d = cfg
        ks = k.strip().split(".")
        for kk in ks[:-1]:
            if kk not in d or not isinstance(d[kk], dict):
                raise SystemExit(f"--set {k}: no section '{kk}' in config.yaml")
            d = d[kk]
        d[ks[-1]] = yaml.safe_load(v)
    if not Path(cfg["verbal"]["dir"]).is_absolute():
        cfg["verbal"]["dir"] = str((HERE / cfg["verbal"]["dir"]).resolve())
    if not Path(cfg["save"]["root"]).is_absolute():
        cfg["save"]["root"] = str((HERE / cfg["save"]["root"]).resolve())
    mcfg = MC._merge(MC.load(), cfg.get("motor") or {})
    return cfg, mcfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", help="live camera: V4L2 index, /dev/videoN, GStreamer pipeline or URL")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--cam-fps", type=float, default=None)
    ap.add_argument("--video", help="TEST: a video file played in real time instead of the camera")
    ap.add_argument("--verbal-wav", nargs="+", help="TEST: 8-channel take(s) instead of the Pico (pass 1, pass 2)")
    ap.add_argument("--no-speaker", action="store_true", help="TEST: do not play prompts (their time is waited)")
    ap.add_argument("--id", help="casualty id (default casualty_<time>)")
    ap.add_argument("--repeat", action="store_true", help="live: Enter = next casualty, q = quit")
    ap.add_argument("--config", help="settings file (default config.yaml here)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override, e.g. verbal.record_s=12 or motor.timing.response_s=6")
    ap.add_argument("--support", choices=("supported", "unsupported"), help="force the motor sitting-support answer")
    args = ap.parse_args()
    if not args.camera and not args.video:
        ap.error("give --camera (live) or --video (test)")

    cfg, mcfg = load_cfg(args.config, args.set)
    if args.no_speaker:
        mcfg["prompt"]["player"] = "none"
    root = Path(cfg["save"]["root"])
    root.mkdir(parents=True, exist_ok=True)

    from ma.audio import Prompt
    from ma.pipeline import Models, Session
    from ma.source import CameraSource, RealTimeFileSource
    from verbal_runner import Verbal

    t_load = time.time()
    motor_models = Models(mcfg, float(mcfg["processing"]["fps"]))
    verbal = Verbal(cfg["verbal"])
    print(f"all models ready in {time.time() - t_load:.1f} s", flush=True)

    fps = float(mcfg["processing"]["fps"])
    if args.camera:
        src = CameraSource(args.camera, fps, mcfg["processing"]["max_side"], args.width, args.height, args.cam_fps)
    else:
        src = RealTimeFileSource(args.video, fps, mcfg["processing"]["max_side"])

    def one(cid):
        cas = root / f"{cid}__{datetime.now():%Y%m%d_%H%M%S}"
        cas.mkdir(parents=True)
        timeline = []
        if hasattr(src, "restart"):
            src.restart()
        t0 = time.monotonic()

        def ev(name, t=None):
            timeline.append((name, round(time.monotonic() - t0 if t is None else t, 2)))

        ev("start")
        verbal.start(cas / "verbal", t0, speaker=not args.no_speaker, wavs=args.verbal_wav)
        s = Session(mcfg, motor_models, src, cid, speaker=not args.no_speaker, support_override=args.support,
                    gate=verbal.gate_open.is_set, out_dir=cas / "motor", events=lambda n, t: ev(n, t))
        motor = s.run()
        s.c.close()
        ev("motor_decided")
        verbal.gate_open.wait()                  # the verbal test makes no more prompts / recordings after this
        ev("recording_completed")
        fin = cfg.get("finish") or {}
        if fin.get("announce", True):
            done = Prompt(str(HERE / fin["audio"]), mcfg["prompt"]["player"], enabled=not args.no_speaker)
            if done.start():
                done.proc.wait()
                if not done.result()["played"]:
                    print(f"  'Recording completed' NOT played: {done.result()['error']}", flush=True)
            print("  >> Recording completed." + ("" if done.proc else "  (not played: no speaker)"), flush=True)
        if not verbal.done.is_set():
            print("  waiting for the verbal result ...", flush=True)
        verbal.done.wait()
        ev("verbal_decided")
        v = verbal.summary
        timeline = sorted(timeline + v["events"], key=lambda x: x[1])
        d = dict(casualty=cid, verbal_alertness=v["result"].get("verbal_alertness"),
                 injury_regions=v["result"].get("injury_regions"), injury_types=v["result"].get("injury_types"),
                 motor_alertness=motor["result"], motor_reason=motor["reason"], motor_path=motor["path"],
                 motor_flags=motor["flags"], verbal_attempts=[dict(attempt=a["attempt"],
                                                                   verbal_alertness=a["verbal_alertness"],
                                                                   transcript=a["transcript"],
                                                                   process_s=a["process_s"])
                                                              for a in v["attempts"]],
                 verbal_error=v["error"], total_s=round(time.monotonic() - t0, 2), timeline=timeline,
                 folder=str(cas))
        (cas / "decision.json").write_text(json.dumps(d, indent=2) + "\n")
        print(f"\n==> {cid}:  VERBAL {d['verbal_alertness']}  |  MOTOR {d['motor_alertness']} ({motor['reason']})")
        if d["verbal_alertness"] == "NORMAL":
            print(f"    injuries: {list(zip(d['injury_regions'], d['injury_types']))}")
        print(f"    total {d['total_s']} s   timeline: " + ", ".join(f"{n} {t}" for n, t in timeline))
        if motor["flags"] or v["error"]:
            print(f"    FLAGS: {' | '.join(motor['flags'])}{'  VERBAL ERROR ' + v['error'] if v['error'] else ''}")
        print(f"    -> {cas}", flush=True)
        cmd = fin.get("handoff_command")
        if cmd:
            cmd = cmd.replace("{decision}", str(cas / "decision.json")).replace("{id}", cid)
            r = subprocess.run(cmd, shell=True, timeout=60)
            print(f"    handoff to AVIO: {cmd}  (exit {r.returncode})", flush=True)
        return d

    try:
        while True:
            cid = args.id or f"casualty_{time.strftime('%H%M%S')}"
            if args.repeat:
                a = input(f"[Enter] assess {cid}, or type an id, q = quit: ").strip()
                if a.lower() == "q":
                    break
                cid = a or cid
            one(cid)
            if not args.repeat:
                break
    finally:
        src.close()


if __name__ == "__main__":
    main()
