#!/usr/bin/env python3
"""Every casualty of a run in ONE folder (2026-11-06, the user: "all the recordings + a copy of the reports in the
same folder, for every casualty, the ids in the correct order").

    ~/teleops/data/casualties/<run>/                       <run> = the run folder's name (data/recordings/<run>)
        RUN_SUMMARY.txt                                    one line per casualty, in order
        console.txt  run.json  timings.jsonl               the run's terminal output and records
        NN_camera_feed*.mp4                                the whole run's camera video (5-min parts)
        01_casualty-1_g3-71_11-42-50/                      NN (order in the run) _ casualty-<the report's id>
            SUMMARY.txt                                       _ g3-<the GCS label> _ <local time of the HOLD>
            recordings/      the run's videos + audio takes of this casualty, verbal/ (takes, transcripts), images/
            assessment/      the casualty's triage folder (decision.json, README.txt, every step, raw/)
            reports_nx/      its ICD reports (*.json) + images/ (what the NX keeps)
            reports_gcs/     its GCS report g3-<N>.json + images/ (what uxv-transmit sends)

Only COPIES: nothing is moved or changed where it was (other programs read those places). A hard link when the
file system allows it (no second copy on disk), else a real copy. Run again = only what is new or changed.
Called by Audio_Thread after every casualty and at the end of the run; by hand:

    python3 collect_casualties.py                  # the latest run
    python3 collect_casualties.py <run>            # e.g. 2026-11-06_11-41-55 (or data/recordings/<run>)
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "casualties"


def _gcs_dir():
    """~/reports + ~/images: /gcs in the container (humble.sh), the home folder on the host."""
    g = os.environ.get("TELEOPS_GCS_DIR")
    if g and (Path(g) / "reports").is_dir():
        return Path(g)
    return Path.home()


def _same(src, dst):
    try:
        a, b = src.stat(), dst.stat()
    except OSError:
        return False
    return (a.st_ino == b.st_ino and a.st_dev == b.st_dev) or (a.st_size == b.st_size and
                                                             int(a.st_mtime) == int(b.st_mtime))


def _put(src, dst, n):
    """One file -> dst (hard link, else copy); n["files"] counts the new ones."""
    if not src.is_file() or _same(src, dst):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}")
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    n["files"] += 1


def _tree(src, dst, n):
    if src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file():
                _put(p, dst / p.relative_to(src), n)


def _local(epoch, offset):
    """epoch -> "HH-MM-SS" in the run's own time zone (run.json utc_offset, e.g. "-0600")."""
    m = re.fullmatch(r"([+-])(\d\d)(\d\d)", offset or "+0000")
    s = (1 if m.group(1) == "+" else -1) * (int(m.group(2)) * 3600 + int(m.group(3)) * 60) if m else 0
    return time.strftime("%H-%M-%S", time.gmtime(epoch + s))


def _icd_entries():
    try:
        idx = json.loads((DATA / "icd" / "index.json").read_text())
    except (OSError, ValueError):
        return {}
    rows = idx.get("casualties", idx) if isinstance(idx, dict) else {}
    return {str(k): v for k, v in rows.items() if isinstance(v, dict) and v.get("started")}


def _summary(cas, decision, folder, label, loc):
    d = decision or {}
    a = d.get("audio") or {}
    pr = d.get("evacuation_priority") or {}
    lines = [f"casualty {cas.get('casualty_id', '?')}  ·  GCS {label}  ·  NX report folder {folder}  ·  "
             f"{d.get('casualty') or cas.get('cid')}",
             f"location: {loc['latitude']:.7f}, {loc['longitude']:.7f}" if loc else "location: NONE",
             f"posture: {(d.get('posture') or {}).get('label') or (d.get('posture') or {}).get('posture') or '-'}",
             f"motor: {d.get('motor_alertness')}  ({d.get('motor_reason')})",
             f"verbal: {d.get('verbal_alertness')}  injuries: {d.get('injury_regions')} {d.get('injury_types')}"]
    for i, t in enumerate(a.get("attempts") or [], 1):
        lines.append(f"  take {i}: {t.get('verbal_alertness')}  \"{t.get('transcript') or ''}\"")
    lines += [f"ocular: {d.get('ocular_alertness')}",
              f"priority: {pr.get('value')} {pr.get('level') or ''}  ({pr.get('rule') or ''})",
              f"assessed in {d.get('total_s')} s"]
    return "\n".join(lines) + "\n"


def collect(run=None, quiet=False):
    """The run's casualties -> OUT/<run>/NN_.../ -> (that folder, how many casualties, new files)."""
    rec = DATA / "recordings"
    if run is None:
        runs = sorted((p for p in rec.iterdir() if (p / "run.json").is_file()), key=lambda p: p.stat().st_mtime)
        if not runs:
            raise SystemExit("no run folder in data/recordings")
        rdir = runs[-1]
    else:
        rdir = rec / Path(str(run)).name
    rj = json.loads((rdir / "run.json").read_text())
    off = rj.get("utc_offset")
    out = OUT / rdir.name
    n = {"files": 0}
    icd = _icd_entries()
    gcs = _gcs_dir()
    # the run's casualties, in the order they started: from the triage folders the run's files name
    cids = []
    for p in sorted(rdir.glob("*_casualty_*")):
        m = re.search(r"(casualty_\d{6})", p.name)
        if m and m.group(1) not in cids:
            cids.append(m.group(1))
    for c in rj.get("casualties") or []:
        if c.get("casualty") and c["casualty"] not in cids:
            cids.append(c["casualty"])
    by_cid = {c.get("casualty"): c for c in rj.get("casualties") or []}
    trauma = {}                                   # the DGX trauma run -> its casualty (run.json trauma_runs)
    for t in rj.get("trauma_runs") or []:
        m = re.search(r"(casualty_\d{6})", str(t.get("stopped_by") or ""))
        if m and t.get("run"):
            trauma[t["run"]] = m.group(1)
    t0 = time.mktime(time.strptime(rj["started"][:19], "%Y-%m-%d %H:%M:%S")) if rj.get("started") else 0
    rows = []
    for i, cid in enumerate(cids, 1):
        hhmmss = cid[-6:]
        tri = sorted(DATA.glob(f"triage_runs/{cid}__*"))
        tri = tri[-1] if tri else None
        # the NX report folder: the index entry that started at this casualty's (UTC) time, in this run's hours
        folder, cas = None, {}
        for k, v in icd.items():
            if time.strftime("%H%M%S", time.gmtime(v["started"])) == hhmmss and (not t0 or v["started"] > t0 - 86400):
                if folder is None or v["started"] > cas.get("started", 0):
                    folder, cas = k, v
        label = f"g3-{folder}" if folder else "g3-none"
        epoch = cas.get("started")
        when = _local(epoch, off) if epoch else hhmmss
        name = f"{i:02d}_casualty-{cas.get('casualty_id', i)}_{label}_{when}"
        d = out / name
        for p in sorted(rdir.glob(f"*_{cid}_*")):
            _put(p, d / "recordings" / p.name, n)
        _tree(rdir / "verbal" / cid, d / "recordings" / "verbal", n)
        for p in sorted((rdir / "images").rglob("*")) if (rdir / "images").is_dir() else []:
            rel = str(p.relative_to(rdir / "images"))
            if p.is_file() and (cid in rel or any(r in rel and c == cid for r, c in trauma.items())):
                _put(p, d / "recordings" / "images" / p.relative_to(rdir / "images"), n)
        if tri:
            _tree(tri, d / "assessment", n)
        if folder:
            _tree(DATA / "icd" / "reports" / folder, d / "reports_nx", n)
            _tree(DATA / "icd" / "images" / folder, d / "reports_nx" / "images", n)
            _put(gcs / "reports" / f"{label}.json", d / "reports_gcs" / f"{label}.json", n)
            _tree(gcs / "images" / label, d / "reports_gcs" / "images", n)
        decision = None
        if tri and (tri / "decision.json").is_file():
            try:
                decision = json.loads((tri / "decision.json").read_text())
            except ValueError:
                pass
        s = _summary(dict(cas, cid=cid), decision, folder, label, cas.get("location"))
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "SUMMARY.txt").is_file() or (d / "SUMMARY.txt").read_text() != s:
            (d / "SUMMARY.txt").write_text(s)
        c = by_cid.get(cid) or {}
        dd = decision or {}
        rows.append(f"{name}  ·  motor {dd.get('motor_alertness', c.get('motor_alertness'))}  ·  verbal "
                    f"{dd.get('verbal_alertness', c.get('verbal_alertness'))} {c.get('injury_regions') or ''}  ·  "
                    f"ocular {dd.get('ocular_alertness', c.get('ocular_alertness'))}  ·  priority "
                    f"{c.get('evacuation_priority', (dd.get('evacuation_priority') or {}).get('value'))}")
    out.mkdir(parents=True, exist_ok=True)
    for f in ("run.json", "timings.jsonl"):
        _put(rdir / f, out / f, n)
    for p in sorted(rdir.glob("*_camera_feed*.mp4")):    # the whole-run camera video (checks.RECORD_FEED, 11-06)
        _put(p, out / p.name, n)
    con = rj.get("console")
    if con:
        _put(HERE / con, out / "console.txt", n)
    head = (f"run {rdir.name}  ·  {rj.get('command') or ''}\nstarted {rj.get('started')}  ·  finished "
            f"{rj.get('finished') or '(still running)'}  ·  {len(rows)} casualt{'y' if len(rows) == 1 else 'ies'}\n\n")
    text = head + "\n".join(rows) + "\n"
    if not (out / "RUN_SUMMARY.txt").is_file() or (out / "RUN_SUMMARY.txt").read_text() != text:
        (out / "RUN_SUMMARY.txt").write_text(text)
    if not quiet:
        print(f"{out}: {len(rows)} casualt{'y' if len(rows) == 1 else 'ies'}, {n['files']} new file(s)")
    return out, len(rows), n["files"]


def collect_now(quiet=True):
    """Audio_Thread: this run (TELEOPS_RUN_DIR) -> its casualties folder; never raises. -> the folder or None."""
    try:
        run = os.environ.get("TELEOPS_RUN_DIR")
        return collect(run, quiet=quiet)[0] if run else None
    except Exception as e:
        print(f"[report] !! casualty folders not saved: {(str(e).strip().splitlines() or [type(e).__name__])[0][:90]}",
              flush=True)
        return None


if __name__ == "__main__":
    collect(sys.argv[1] if len(sys.argv) > 1 else None)
