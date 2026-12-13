#!/usr/bin/env python3
"""One folder per run, never overwritten: ~/teleops/data/recordings/<YYYY-MM-DD_HH-MM-SS>/ holds every
recording of that run under a proper name, numbered in the order the recordings START, and run.json
about the run (what was typed, the launcher, the mode, every file, each casualty's results, the exit).

    <run>/run.json
    <run>/01_camera_feed.mp4                          the camera, the whole run (all models)
    <run>/02_casualty_225825_audio_take1.wav          a Pico take: 8 ch, 24 bit, 16 kHz (audio models)
    <run>/04_casualty_225825_motor_01_posture.mp4     a motor step: the frames YOLO11m-pose saw
    <run>/images/audio_feed/casualty_225825_0001.jpg  raw frames used (audio_feed, trauma_clips, camfeed)
    <run>/images/sent_to_dgx/<segment>_f<frame>.jpg   every image the trauma server published
    <run>/verbal/<casualty>/attempt_<n>/...           (2026-10-22) the processed verbal takes: each stage's wav,
                                                      transcript, triage, LLM answer; + verbal.json, triage.json
                                                      (verbal_runner._to_run_folder: hard links to the casualty
                                                      folder's raw/verbal; the raw take = NN_..._audio_take<n>.wav)
    <run>/ocular/<casualty>/angle<n>/...              the ocular windows (Trauma_Thread, when it runs on its own;
                                                      in the casualty flow they stay in the casualty folder)
    ~/teleops/stdout/debug_<stamp>.txt                EVERY console line of the run, debug or not, as
                                                      "<component> [HH:MM:SS] <message>" (colorize.py + ui.sh)

The launcher (run_lib.sh, on the host) makes the folder and closes it:
    python3 run_store.py new --cmd "<what was typed>" --launcher <name> --summary "<the header line>"
        -> prints data/recordings/<stamp>; exported as TELEOPS_RUN_DIR (humble.sh / the model server
           pass it into the program)
    python3 run_store.py program <folder> <prog> [args]      which program ran, with what
    python3 run_store.py end <folder> <prog> <exit code>
The program (teleops_humble) adds to it: reserve(), images(), convert() + finish(), add_casualty(), add(),
note().
Started by hand (no launcher): the folder is made on first use."""
import argparse
import contextlib
import fcntl
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "data" / "recordings"
VIDEO_CODEC = "mp4v"                    # .mp4 (the container's OpenCV has no H.264 encoder)
IMAGE_DIRS = {"audio": "audio_feed", "trauma": "trauma_clips", "camfeed": "camfeed"}
EXIT_MEANING = {0: "finished", 130: "stopped (Ctrl-C)", 2: "setup error (see the console)", 129: "terminal closed"}
_lock = threading.Lock()
_jobs = []
_dir = {"path": None}


def _now(offset=None):
    """Local time; in the container (UTC) the host's offset from run.json, so every time reads alike."""
    if not offset or offset == time.strftime("%z"):
        return time.strftime("%Y-%m-%d %H:%M:%S %z")
    s = (1 if offset[0] == "+" else -1) * (int(offset[1:3]) * 3600 + int(offset[3:5]) * 60)
    return time.strftime("%Y-%m-%d %H:%M:%S ", time.gmtime(time.time() + s)) + offset


# ---------------------------------------------------------------- the folder + run.json
def new(cmd="", launcher="", summary=""):
    """A new run folder (host local time in its name) with its run.json -> the folder."""
    BASE.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    d, k = BASE / stamp, 1
    while True:
        try:
            d.mkdir()
            break
        except FileExistsError:                          # two runs in the same second
            k += 1
            d = BASE / f"{stamp}_{k}"
    _write(d, dict(folder=str(d.relative_to(HERE)), started=_now(), finished=None, utc_offset=time.strftime("%z"),
                   command=cmd.strip(), launcher=launcher, summary=summary,
                   console=f"stdout/debug_{d.name}.txt", programs=[],
                   files=[], images=[], casualties=[], notes={}, exit={}))
    (HERE / "stdout").mkdir(exist_ok=True)                # the debug log: made here (the host user), so the
    (HERE / "stdout" / f"debug_{d.name}.txt").touch()    # container (root) and the launcher both append
    return d


def folder():
    """This run's folder: TELEOPS_RUN_DIR (set by the launcher), else a new one (started by hand)."""
    if _dir["path"] is None:
        p = os.environ.get("TELEOPS_RUN_DIR", "")
        p = (HERE / p) if p and not os.path.isabs(p) else Path(p) if p else None
        if p is None or not (p / "run.json").exists():
            p = new(cmd=" ".join(sys.argv), launcher="(none: started by hand)")
            os.environ["TELEOPS_RUN_DIR"] = str(p.relative_to(HERE))
        _dir["path"] = p
    return _dir["path"]


def reset():
    """The model server: the next run has its own folder (TELEOPS_RUN_DIR is read again)."""
    _dir["path"] = None


def _write(d, data):
    tmp = d / "run.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n")
    os.replace(tmp, d / "run.json")


@contextlib.contextmanager
def _edit(d=None):
    """run.json, read-modify-write under a lock (the Audio + Trauma programs may share a run)."""
    d = Path(d) if d else folder()
    with open(d / ".run.json.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            data = json.loads((d / "run.json").read_text())
        except (OSError, ValueError):
            data = dict(folder=str(d), files=[], images=[], casualties=[], notes={}, exit={})
        yield data
        _write(d, data)


# ---------------------------------------------------------------- recordings
def _label(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_")


def casualty_name(c):
    """casualty_225825__20261019_225825 (a casualty folder) -> casualty_225825."""
    return str(c).split("__")[0] if c else ""


def reserve(ext, what, model, casualty=""):
    """-> the path of the next recording, NN_<casualty>_<what>.<ext>; its number is taken NOW."""
    d = folder()
    cas = casualty_name(casualty)
    with _lock:
        n = 1 + max([int(m.group(1)) for f in os.listdir(d) for m in [re.match(r"(\d+)_", f)] if m], default=0)
        while True:
            path = d / f"{n:02d}_{_label('_'.join(x for x in (cas, what) if x))}.{ext}"
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))   # claims the number
                break
            except FileExistsError:                                          # another program took it
                n += 1
        with _edit(d) as data:
            data.setdefault("files", []).append(dict(n=n, file=path.name, what=what, model=model,
                                                     casualty=cas, started=_now(data.get("utc_offset"))))
    return str(path)


def images(who):
    """The folder for one kind of raw frames: images/<audio_feed|trauma_orbit|camfeed|sent_to_dgx>/."""
    name = IMAGE_DIRS.get(who, _label(who))
    p = folder() / "images" / name
    if not p.is_dir():
        p.mkdir(parents=True, exist_ok=True)
        with _lock, _edit() as data:
            if f"images/{name}" not in data.setdefault("images", []):
                data["images"].append(f"images/{name}")
    return p


def convert(src, dst):
    """The video file src (e.g. a motor step's frames.avi) -> dst (.mp4), in a background thread."""
    def run():
        import cv2
        cap, w = cv2.VideoCapture(str(src)), None
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if w is None:
                    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*VIDEO_CODEC), fps,
                                        (frame.shape[1], frame.shape[0]))
                w.write(frame)
        finally:
            cap.release()
            if w is not None:
                w.release()
    t = threading.Thread(target=run, name="recording-mp4", daemon=True)
    t.start()
    with _lock:
        _jobs.append(t)


def finish(timeout=60.0):
    """Wait for the conversions still running (call before os._exit)."""
    end = time.time() + timeout
    with _lock:
        jobs, _jobs[:] = list(_jobs), []
    for t in jobs:
        t.join(max(0.0, end - time.time()))


# ---------------------------------------------------------------- results
def add(key, item):
    """Append item to the list run.json[key] (e.g. "trauma_runs")."""
    with _lock, _edit() as data:
        data.setdefault(key, []).append(item)


def add_casualty(c):
    """One casualty's results (verbal / injuries / transcripts / motor / orbit) into run.json."""
    add("casualties", c)


def update_casualty(casualty, **fields):
    """Later results of a casualty already in run.json (the ocular vote over all its angles)."""
    with _lock, _edit() as data:
        for c in data.get("casualties", []):
            if c.get("casualty") == casualty:
                c.update(fields)


def note(key, value):
    """Any other fact about the run (e.g. the trauma orbit runs) into run.json "notes"."""
    with _lock, _edit() as data:
        data.setdefault("notes", {})[key] = value


def main():
    ap = argparse.ArgumentParser(description="the run folders in ~/teleops/data/recordings/")
    sub = ap.add_subparsers(dest="action", required=True)
    a = sub.add_parser("new")
    a.add_argument("--cmd", dest="command", default="")
    a.add_argument("--launcher", default="")
    a.add_argument("--summary", default="")
    a = sub.add_parser("program")
    a.add_argument("folder")
    a.add_argument("prog")
    a.add_argument("args", nargs=argparse.REMAINDER)
    a = sub.add_parser("end")
    a.add_argument("folder")
    a.add_argument("prog")
    a.add_argument("code", type=int)
    a = ap.parse_args()
    if a.action == "new":
        print(new(a.command, a.launcher, a.summary).relative_to(HERE))
        return 0
    d = Path(a.folder) if os.path.isabs(a.folder) else HERE / a.folder
    with _edit(d) as data:
        if a.action == "program":
            data.setdefault("programs", []).append(dict(program=a.prog, args=a.args, started=_now()))
        else:
            data.setdefault("exit", {})[a.prog] = dict(code=a.code, meaning=EXIT_MEANING.get(a.code, "error"),
                                                       at=_now())
            data["finished"] = _now()
    return 0


if __name__ == "__main__":
    sys.exit(main())
