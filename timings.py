#!/usr/bin/env python3
"""How long every task / sub-task of a run took, and inside a chain of models each model's inference time
(teleops 2026-10-21).

While the program runs, every measurement is one JSON line in <run folder>/timings.jsonl (run_store.py's
folder, the same one the recordings go to). At the END of the run the launcher (run_lib.sh run_end, on the
host) appends a TIMINGS section to ~/teleops/stdout/debug_<stamp>.txt:

    python3 timings.py report <run folder> [program]          the section, on stdout

Recording (any thread; never raises: a failed write only loses that measurement):
    timings.add("audio", "record (Pico)", 8.02)                         one sub-task
    with timings.timer("casualty", "motor task"): ...                    the same, measured
    timings.add("audio", "process", 1.3, model="SepFormer")             a model inside the sub-task
    timings.add_many("motor", "per frame", [0.031, ...], model="YOLO11m-pose")   many calls, one line
    timings.set_casualty(cid)                                           the casualty of what follows

The report: per task, each sub-task (n, total, mean, min, max in seconds) with its models indented under
it; then each casualty's own times in order."""
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

FILE = "timings.jsonl"
_lock = threading.Lock()
_ctx = {"casualty": None}


def _prog():
    p = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else ""
    return p or os.environ.get("TELEOPS_SOURCE", "")


def _path():
    import run_store
    if not os.environ.get("TELEOPS_RUN_DIR") and run_store._dir["path"] is None:
        raise RuntimeError("no run folder")          # ./rover.sh load, a test: nothing is recorded (and no
    return Path(run_store.folder()) / FILE           # folder is made for it)


def set_casualty(cid):
    """What is recorded from now on belongs to this casualty (None: to none)."""
    _ctx["casualty"] = cid


def _write(rec, at=None):
    """at: when the measured thing ended (wall clock), for a measurement recorded later (the motor's steps are
    recorded at the end of its task); default now."""
    try:
        rec.update(ts=round(at if at is not None else time.time(), 3), prog=_prog())
        line = json.dumps(rec, default=str) + "\n"
        with _lock:
            with open(_path(), "a") as f:
                f.write(line)
    except Exception:
        pass


def add(task, step, seconds, model=None, casualty=None, note=None, at=None):
    """One measurement: `task` / `step` (a model inside it: model=...) took `seconds` (ended at `at`, default now)."""
    if seconds is None:
        return
    _write(dict(task=task, step=step, model=model, casualty=casualty or _ctx["casualty"],
                n=1, s=round(float(seconds), 4), min=round(float(seconds), 4), max=round(float(seconds), 4),
                note=note), at)


def add_many(task, step, values, model=None, casualty=None, note=None):
    """Many calls of the same thing (a model on every frame) as one line: n, total, min, max, median."""
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return
    _write(dict(task=task, step=step, model=model, casualty=casualty or _ctx["casualty"],
                n=len(v), s=round(sum(v), 4), min=round(v[0], 4), max=round(v[-1], 4),
                median=round(v[len(v) // 2], 4), note=note))


@contextlib.contextmanager
def timer(task, step, model=None, casualty=None, note=None):
    """with timer("casualty", "motor task"): ...  (recorded also when the block raises)"""
    t = time.perf_counter()
    try:
        yield
    finally:
        add(task, step, time.perf_counter() - t, model=model, casualty=casualty, note=note)


def gpu_sync():
    """Wait for the GPU before reading the clock (CUDA runs asynchronously); nothing without torch / CUDA."""
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


# ---------------------------------------------------------------- the report (on the host, after the run)
def _row(label, recs, width):
    n = sum(r["n"] for r in recs)
    tot = sum(r["s"] for r in recs)
    lo = min(r["min"] for r in recs)
    hi = max(r["max"] for r in recs)
    return f"{label[:width]:<{width}} {n:>5} {tot:>9.2f} {tot / n:>9.3f} {lo:>9.3f} {hi:>9.3f}"


def report(run_dir, prog=None):
    """The TIMINGS section for <run_dir>/timings.jsonl (only `prog`'s lines when given) -> text ("" if none)."""
    p = Path(run_dir) / FILE
    recs = []
    try:
        for line in p.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if prog and r.get("prog") and r["prog"] != prog:
                continue
            recs.append(r)
    except OSError:
        return ""
    if not recs:
        return ""
    W = 52
    bar = "=" * (W + 56)                             # = the width of a row
    head = f"{'task / sub-task / model':<{W}} {'n':>5} {'total s':>9} {'mean s':>9} {'min s':>9} {'max s':>9}"
    out = ["", bar, f"TIMINGS  {prog or 'all programs'}  (run {Path(run_dir).name}; {len(recs)} measurement(s); "
                    "seconds; a model row = that model's inference inside the sub-task above it)", bar, head,
           "-" * len(bar)]
    tasks = {}                                       # task -> step -> model -> [recs], in first-seen order
    for r in recs:
        tasks.setdefault(r["task"], {}).setdefault(r["step"], {}).setdefault(r.get("model"), []).append(r)
    for task, steps in tasks.items():
        out.append(task)
        for step, models in steps.items():
            if None in models:
                out.append(_row(f"  {step}", models[None], W))
            else:
                out.append(f"  {step}")
            for model, rs in models.items():
                if model is not None:
                    out.append(_row(f"    {model}", rs, W))
    cas = {}                                         # each casualty's own lines, in time order
    for r in recs:
        if r.get("casualty"):
            cas.setdefault(r["casualty"], []).append(r)
    if cas:
        out += ["-" * len(bar), "per casualty (in order; s = total of that line, n > 1 = calls summed)"]
        for c, rs in cas.items():
            out.append(f"  {c}")
            for r in sorted(rs, key=lambda r: r.get("ts", 0)):
                what = f"{r['task']} / {r['step']}" + (f" / {r['model']}" if r.get("model") else "")
                t = time.strftime("%H:%M:%S", time.localtime(r.get("ts", 0)))
                out.append(f"    {t}  {what[:W + 8]:<{W + 8}} {r['s']:>9.2f}" + (f"  (n {r['n']})" if r["n"] > 1 else ""))
    out.append(bar)
    return "\n".join(out) + "\n"


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 2 or a[0] != "report":
        print("usage: python3 timings.py report <run folder> [program]", file=sys.stderr)
        return 2
    d = Path(a[1])
    if not d.is_absolute() and not d.exists():
        d = Path(__file__).resolve().parent / d       # data/recordings/<stamp> relative to ~/teleops
    prog = Path(a[2]).stem if len(a) > 2 and a[2] else None
    sys.stdout.write(report(d, prog))
    return 0


if __name__ == "__main__":
    sys.exit(main())
