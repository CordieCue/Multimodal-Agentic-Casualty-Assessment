"""The casualty's folder, easy to read (teleops 2026-10-21; the user: "save the files with easier to understand names
... improve the saving structure of the casualty").

    <casualty>/README.txt            START HERE: the results, what happened second by second, what every file is
    <casualty>/gate3_submission.md   the requests for the Command Post, one per field, in the order to send them
    <casualty>/final_report.json     the FINAL REPORT: the rover's results + the DGX's trauma verdict + the ICD bodies
    <casualty>/icd_assessment.json   the bodies for the Command Post (POST /api/assessment), not sent yet
    <casualty>/decision.json         the whole verdict record (every result, the timeline)
    <casualty>/1_posture/ 2_motor_prompt_1/ 3_eyes_during_motor_prompt_1/ 4_verbal_prompt_1/ ...
                                     one folder per step, numbered in the order the steps happened, every file named
                                     for what it is (a verbal prompt: each stage's audio up to WHISPER_INPUT.wav, then
                                     WHISPER_OUTPUT.txt and LLM_OUTPUT.json)
    <casualty>/raw/motor  raw/verbal  raw/ocular
                                     the programs' own records, unchanged: the motor team's step folders (their
                                     replay.py / render.py read them there), the verbal chain's stage files, the eye
                                     windows. Not needed to read the casualty.

The step folders hold HARD LINKS to the files in raw/: no extra space (a copy where a link cannot be made).
Audio_Thread calls organize() at the casualty's verdict and again when the FINAL REPORT is in; it never raises.
Older casualty folders (motor/ verbal/ ocular/ at the top) are converted once with
    python3 casualty_folder.py convert [/data/triage_runs] [--dry-run]
(their program folders move under raw/, the paths inside their JSON files follow, then organize())."""
import json
import os
import shutil
import time
import traceback
from pathlib import Path

SEP = "  ·  "
KIND_ORDER = {"posture": 0, "motor": 1, "verbal": 2, "eyes": 3, "movement": 4, "angle": 5}
OLD_ORDER = {"verbal": 0, "posture": 10, "motor": 20, "movement": 30, "eyes": 40, "angle": 50}   # no timeline
# a verbal take's files in raw/verbal/attempt_<n> -> (readable name, what it is), in the order the audio flows; the
# readable names are numbered in that order, so file k is what stage k+1 gets
CHAIN = [
    ("recording.wav", "answer_as_recorded_8_mics.wav", "the casualty's answer as the 8 mics recorded it: the chain's input"),
    ("1_wpe.wav", "after_WPE_dereverberation.wav", "the room's echo removed (one mic shown); goes into the beamformer"),
    ("gate.json", "direction_gate.json", "was there sound from the casualty's direction? (closed: nothing to transcribe)"),
    ("2_gsc.wav", "after_GSC_beamformer.wav", "the mic array pointed at the casualty; goes into SepFormer"),
    ("3_mvdr.wav", "after_MVDR_beamformer.wav", "the second beamformer"),
    ("3_sepformer.wav", "after_SepFormer_speech.wav", "SepFormer kept only the speech; its mask steers the last beamformer"),
    ("4_sepformer.wav", "after_SepFormer_speech.wav", "SepFormer kept only the speech; its mask steers the last beamformer"),
    ("5_mvdr_final.wav", "after_final_MVDR.wav", "the last beamformer, with SepFormer's speech mask"),
    ("output.wav", "WHISPER_INPUT.wav", "EXACTLY what Whisper heard (the last stage, at the 0.9 peak Whisper scales it to)"),
    ("transcript.txt", "WHISPER_OUTPUT.txt", "what Whisper wrote; goes into the LLM"),
    ("llm_answer.json", "LLM_OUTPUT.json", "the LLM's answer (verbal alertness, injuries) and each of its 2 steps' raw reply"),
]


def _load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def _write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def _link(src, dst):
    """dst = a hard link to src (a copy across file systems); an old dst is replaced. -> True when dst exists."""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        return False
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    # in teleops_humble ~/teleops is mounted twice (/opt/teleops and /data = its data/): the same file through the
    # other mount links where a cross-mount link is refused
    alt = str(src.resolve()).replace("/opt/teleops/data/", "/data/", 1)
    for s_ in dict.fromkeys([str(src), alt]):
        try:
            os.link(s_, dst)
            return True
        except OSError:
            continue
    shutil.copy2(src, dst)
    return True


def _local(ts):
    """a wall time as the rover's local time (the container runs on UTC: TELEOPS_UTC_OFFSET, e.g. +0530)"""
    off = os.environ.get("TELEOPS_UTC_OFFSET", "")
    if len(off) == 5 and off[0] in "+-" and off[1:].isdigit():
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts + (1 if off[0] == "+" else -1)
                                                                * (int(off[1:3]) * 3600 + int(off[3:5]) * 60)))
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def W(x):
    """a value as the console shows it: CAPITALS, NOT TESTABLE with a space"""
    return str(x).strip().upper().replace("_", " ").replace("NON-TESTABLE", "NOT TESTABLE") if x not in (None, "") else "-"


# ---------------------------------------------------------------- the steps, in the order they happened
def _steps(cas, d, crops):
    raw, tl = cas / "raw", d.get("timeline") or []

    def at(*prefixes):
        return next((e["t"] for e in tl for p in prefixes if str(e.get("step", "")).startswith(p)), None)
    m, steps = raw / "motor", []
    if (m / "01_posture").is_dir():
        steps.append(dict(kind="posture", n=0, t=at("posture starts"), name="posture"))
    for n in (1, 2, 3):
        tag = "" if n == 1 else f"_{n}"
        if (m / f"04_response{tag}").is_dir():
            steps.append(dict(kind="motor", n=n, t=at(f"motor prompt {n} starts"), name=f"motor_prompt_{n}"
                              if tl else "motor_prompts"))
        if (raw / "verbal" / f"attempt_{n}").is_dir():
            steps.append(dict(kind="verbal", n=n, t=at(f"verbal prompt {n} starts", f"verbal round {n}"),
                              name=f"verbal_prompt_{n}"))
    oc = raw / "ocular"
    wins = [w for w in sorted(oc.iterdir()) if w.is_dir() and w.name != "crops"
            and any((w / f).exists() for f in ("ocular.json", "window.mp4", "clip.mp4"))] if oc.is_dir() else []
    if not wins and oc.is_dir() and ((oc / "prompt.mp4").exists() or (oc / "crops").is_dir()):
        wins = [(oc, "verbal_prompt_1")]                  # the first ocular design (2026-10-21 04:32): verbal prompt 1
    for w in wins:
        w, label = w if isinstance(w, tuple) else (w, w.name)
        steps.append(dict(kind="eyes", n=label, path=w, t=at(f"ocular window opens ({label.replace('_', ' ')})"),
                          name="eyes_" + ("during_" if label.startswith(("motor", "verbal")) else "") + label))
    if (m / "05_motion").is_dir():
        steps.append(dict(kind="movement", n=0, t=at("movement check"), name="movement_check"))
    for c in crops or []:                                 # the angle clips (--verbal-first): their own step
        if str(c.get("label", "")).startswith("angle"):
            steps.append(dict(kind="angle", n=c["label"], t=None, name=c["label"].replace(" ", "_") + "_trauma"))
    for s in steps:
        s["sort"] = (s["t"] if s["t"] is not None else
                     OLD_ORDER[s["kind"]] + (s["n"] if isinstance(s["n"], int) else 0) * 0.1 + (1000 if tl else 0))
    steps.sort(key=lambda s: (s["sort"], KIND_ORDER[s["kind"]]))
    for i, s in enumerate(steps, 1):
        s["folder"] = f"{i}_{s['name']}"
    return steps


def _crops(dst, crops, label):
    """the images that went to the DGX for this step -> sent_to_DGX_<k>.jpg; -> [(file, what)]"""
    files = [f for c in crops or [] if c.get("label") == label for f in c.get("files", [])]
    out = []
    for k, f in enumerate(files, 1):
        if _link(f, dst / f"sent_to_DGX_{k}.jpg"):
            out.append((f"sent_to_DGX_{k}.jpg", "a frame sent to the DGX for the trauma check (cropped to the person)"))
    return out


# ---------------------------------------------------------------- one builder per kind of step
def _posture(cas, dst, s, d, crops):
    m = cas / "raw" / "motor"
    files = []
    if _link(m / "01_posture" / "frames.avi", dst / "posture_video.avi"):
        files.append(("posture_video.avi", "the 2 s (or more) the pose model judged the posture on"))
    r, sup = _load(m / "01_posture" / "result.json") or {}, _load(m / "02_support" / "result.json")
    res = dict(posture=r.get("posture"), confidence=(r.get("decision") or {}).get("confidence"),
               windows_watched=len(r.get("windows") or []), decided_on=r.get("decided_on"),
               sitting_support=sup and sup.get("support"), support_decided_by=sup and sup.get("decided_by"))
    _write_json(dst / "result.json", res)
    files.append(("result.json", "STANDING / SITTING / LYING / NONE (nobody), and for sitting whether the casualty is "
                                 "propped up (supported -> the motor prompt follows)"))
    files += _crops(dst, crops, "posture")
    text = f"posture {W(res['posture'])}" + (f", {res['sitting_support']}" if res["sitting_support"] else "")
    return files, text


def _prompt_text(cas):
    try:
        import yaml
        c = yaml.safe_load((cas / "raw" / "motor" / "config_used.yaml").read_text())
        return (c.get(c["prompt"].get("test", "raise_arm")) or {}).get("text")
    except Exception:
        return None


def _motor(cas, dst, s, d, crops):
    m, n = cas / "raw" / "motor", s["n"]
    tag = "" if n == 1 else f"_{n}"
    pr = _load(m / f"03_prompt{tag}" / "result.json") or {}
    res = _load(m / f"04_response{tag}" / "result.json") or {}
    files = []
    lines = [f"Motor prompt {n}: \"{_prompt_text(cas) or '(the raise-arm prompt)'}\""]
    for a in pr.get("attempts") or []:
        lines.append(f"  prompt {a.get('attempt')}: at {a.get('t_cmd')} s, {a.get('audio_s')} s long, "
                     + ("played on the speaker" if a.get("played") or a.get("started") else
                        "NOT played (no speaker: an 'Act in 5' countdown stood in)")
                     + (f"; the casualty had until {a.get('deadline')} s to act" if a.get("deadline") else ""))
    (dst / "prompt.txt").write_text("\n".join(lines) + "\n")
    files.append(("prompt.txt", "what the speaker said, when, and whether it played"))
    if _link(m / f"04_response{tag}" / "frames.avi", dst / "response_video.avi"):
        files.append(("response_video.avi", "the camera from the prompt's start to the end of the time to act (what "
                                            "the pose model judged)"))
    ps = (res.get("per_source") or {}).get((res.get("decided_by") or [None])[0]) or {}
    out = dict(verdict=res.get("verdict"), arm=ps.get("arms") or None, hold_complete_s=ps.get("hold_complete_s"),
               longest_hold_s=ps.get("longest_hold_s"), arm_up_before_the_prompt=ps.get("baseline_in_pose"),
               ended_by=res.get("ended_by"), frames=res.get("frames"), time_to_act_s=res.get("response_s"))
    _write_json(dst / "result.json", out)
    files.append(("result.json", "OBEYED (an arm up and held 1 s) / NOT OBEYED / ALREADY IN POSE (up before the "
                                 "prompt) / NOT ASSESSABLE"))
    if out["verdict"] == "OBEYED":
        files += _crops(dst, crops, "obeyed")
    return files, f"response {n}: {W(out['verdict'])}"


def _verbal(cas, dst, s, d, crops):
    v, n = cas / "raw" / "verbal", s["n"]
    a = v / f"attempt_{n}"
    vj = _load(v / "verbal.json") or {}
    att = next((x for x in vj.get("attempts") or [] if x.get("attempt") == n), None)
    ev = {e[0]: e[1] for e in vj.get("events") or [] if isinstance(e, (list, tuple)) and len(e) == 2}
    lines = [f"Verbal prompt {n}: \"{vj.get('prompt') or '(the verbal prompt)'}\""]
    for name, what in ((f"verbal_prompt_{n}_start", "the prompt started"), (f"verbal_prompt_{n}_end", "the prompt ended"),
                       (f"verbal_prompt_{n}_stopped", "the prompt was STOPPED: an earlier take is NORMAL"),
                       (f"verbal_prompt_{n}_not_needed", "NOT played: an earlier take is NORMAL"),
                       (f"verbal_record_{n}_start", "the recording started (Pico, 8 mics)"),
                       (f"verbal_record_{n}_end", "the recording ended"),
                       (f"verbal_record_{n}_stopped", "the recording was STOPPED: an earlier take is NORMAL")):
        if name in ev:
            lines.append(f"  {ev[name]:6.1f} s  {what}")
    kept = vj.get("kept_attempt") == n
    if att:
        lines.append(f"  result: {W(att.get('verbal_alertness'))}" + ("  (the KEPT take)" if kept else "")
                     + f", processed in {att.get('process_s')} s")
    elif a.is_dir() and not any(a.iterdir()):
        lines.append("  not processed (recorded after an earlier NORMAL take, or stopped)")
    (dst / "prompt.txt").write_text("\n".join(lines) + "\n")
    files = [("prompt.txt", "what the speaker said, when the prompt and the recording ran, the result")]
    k, seen = 0, set()
    for raw_name, name, what in CHAIN:
        src = a / raw_name
        if raw_name == "recording.wav" and not src.is_file() and att and str(att.get("source", "pico")) != "pico":
            src = Path(att["source"])                     # a test: the recorded take that was fed in
            what += " (a recorded take fed in: --verbal-wav)"
        if name in seen or not src.is_file():
            continue
        k += 1
        seen.add(name)
        if _link(src, dst / f"{k}_{name}"):
            files.append((f"{k}_{name}", what))
    if not (a / "llm_answer.json").is_file() and (a / "triage.json").is_file():   # (no raw replies saved)
        k += 1
        _link(a / "triage.json", dst / f"{k}_LLM_OUTPUT.json")
        files.append((f"{k}_LLM_OUTPUT.json", "the LLM's answer: verbal alertness + injuries"))
    last = max((int(x.name.split("_")[-1]) for x in v.glob("attempt_*") if x.name.split("_")[-1].isdigit()), default=n)
    errs = sorted(v.glob(f"error_{n}.txt")) + ([v / "error.txt"] if n == last and (v / "error.txt").is_file() else [])
    for e in errs:                                        # error.txt: the take loop stopped (at the last take started)
        if _link(e, dst / "ERROR.txt"):
            files.append(("ERROR.txt", "what went wrong with this take"))
    text = f"take {n}: " + (W(att.get("verbal_alertness")) + (" (kept)" if kept else "") if att else "not processed")
    if att and att.get("transcript") is not None:
        text += f" - \"{att.get('transcript') or '(nothing heard)'}\""
    return files, text


def _eyes(cas, dst, s, d, crops):
    w = s.get("path") or cas / "raw" / "ocular" / s["n"]
    files = []
    for vid in ("window.mp4", "clip.mp4", "prompt.mp4"):
        if _link(w / vid, dst / "eyes_video.mp4"):
            files.append(("eyes_video.mp4", "the window the eye model read (half size)"))
            break
    r = _load(w / "ocular.json") or {}
    out = {k: r.get(k) for k in ("decision", "reason", "frames_classified", "frames_with_face", "open_pct",
                                 "closed_pct", "non-testable_pct", "ms_per_frame", "window_s")}
    _write_json(dst / "result.json", out)
    files.append(("result.json", "this window's eyes: OPEN / CLOSED / NOT TESTABLE, how many frames had a face"))
    crops_dir = w / "crops"
    if crops_dir.is_dir() and any(crops_dir.iterdir()):
        (dst / "eye_crops").mkdir(exist_ok=True)
        for f in sorted(crops_dir.iterdir()):
            _link(f, dst / "eye_crops" / f.name)
        files.append(("eye_crops/", "every face crop the eye model saw, named <frame>_<label>.jpg"))
    return files, f"eyes ({s['n'].replace('_', ' ')}): {W(out.get('decision'))}"


def _movement(cas, dst, s, d, crops):
    r = _load(cas / "raw" / "motor" / "05_motion" / "result.json") or {}
    mo = r.get("motion") or {}
    out = dict(moving=mo.get("moving"), peak_score=mo.get("peak_score"), peak_joint=mo.get("peak_joint"),
               peak_round=mo.get("peak_round"), judged_frac=mo.get("judged_frac"), frames_checked=mo.get("frames"),
               frames_not_checked_in_time=mo.get("dropped"), judged=r.get("judged"),
               rounds=[{k: x.get(k) for k in ("round", "moving", "peak_score", "peak_joint", "frames", "dropped")}
                       for x in mo.get("rounds") or []])
    _write_json(dst / "result.json", out)
    files = [("result.json", "no prompt obeyed: did the casualty move at all? (moving -> motor ABNORMAL, still -> "
                             "ABSENT; a score above 1 is a movement)")]
    return files, f"movement check: {'MOVING' if out['moving'] else 'STILL'}"


def _angle(cas, dst, s, d, crops):
    return _crops(dst, crops, s["n"]), f"{s['n']}: images to the DGX"


BUILD = {"posture": _posture, "motor": _motor, "verbal": _verbal, "eyes": _eyes, "movement": _movement,
         "angle": _angle}


# ---------------------------------------------------------------- README.txt
def _readme(cas, d, steps, built):
    fin = _load(cas / "final_report.json") or {}
    icd = _load(cas / "icd_assessment.json") or {}
    pr = d.get("evacuation_priority") or {}
    audio, motor, oc = d.get("audio") or {}, d.get("motor") or {}, d.get("ocular") or {}
    kept = next((a for a in audio.get("attempts") or [] if a.get("attempt") == audio.get("kept_attempt")), None)
    import re
    nice = lambda r: re.sub(r"(?<=[a-z])(?=[A-Z])", "-", str(r))       # noqa: E731  (TorsoFront -> Torso-Front)
    named = [f"{nice(r)} {W(t)}" for r, t in zip(d.get("injury_regions") or [], d.get("injury_types") or [])
             if r not in ("No Region", "No Injury", "N/A")] if isinstance(d.get("injury_regions"), list) else []
    dg = fin.get("dgx") or {}
    trauma = (", ".join(f"{i['region']} {W(i['type'])}" for i in dg.get("injuries") or []) or "NO INJURY" if dg else
              "not in yet: final_report.json is written when the DGX's verdict comes" if d.get("flow") else
              "not in this folder (before 2026-10-21's FINAL REPORT): the DGX's own results folder has it")
    # the take files are written by the take itself; decision.json later - say it when they disagree (2026-10-21
    # 07:33: a casualty finishing in the model server after the next run began got that run's take in decision.json)
    vj = _load(cas / "raw" / "verbal" / "verbal.json") or {}
    own = {a.get("attempt"): a.get("transcript") for a in vj.get("attempts") or []}
    notes = [f"NOTE: decision.json says take {a.get('attempt')} was \"{a.get('transcript')}\", but the take's own files "
             f"say \"{own[a.get('attempt')]}\" - the take files are this casualty's (decision.json was written later, "
             f"when another casualty's takes had replaced them in the model server)"
             for a in audio.get("attempts") or [] if a.get("attempt") in own and own[a.get("attempt")] != a.get("transcript")]
    try:                                                  # <cid>__<YYYYmmdd_HHMMSS>: the container's clock at HOLD (the trigger)
        when = _local(time.mktime(time.strptime(cas.name.rsplit("__", 1)[-1][:15], "%Y%m%d_%H%M%S")))
    except (ValueError, OverflowError):
        when = _local(cas.stat().st_mtime)
    num = icd.get("casualty_id") or fin.get("casualty_id")
    L = [f"CASUALTY{f' {num}' if num is not None else ''}{SEP}"
         f"{d.get('casualty') or cas.name.split('__')[0]}{SEP}{when}"
         + (f"{SEP}assessed in {d.get('total_s')} s" if d.get("total_s") is not None else
            f"{SEP}no decision.json: the casualty was cut short" if not d else ""), "=" * 100, "", "RESULTS",
         f"  Ocular (eyes)         {W(d.get('ocular_alertness')):<14} {oc.get('reason') or ''}",
         f"  Verbal (speech)       {W(d.get('verbal_alertness')):<14} "
         + (f"take {kept.get('attempt')} kept: \"{kept.get('transcript') or '(nothing heard)'}\"" if kept else ""),
         f"  Motor (movement)      {W(d.get('motor_alertness')):<14} {d.get('motor_reason') or ''}",
         f"  Posture               {W((motor or {}).get('posture'))}",
         f"  Evacuation priority   {pr.get('value', '-')} {pr.get('level', '')}" + (f"  ({pr.get('rule')})" if pr.get("rule") else ""),
         f"  Injuries named        {', '.join(named) if named else 'none'}",
         f"  Trauma (DGX)          {trauma}",
         ] + ([f"  ICD bodies            {len(icd.get('packets') or [])} in icd_assessment.json (for the Command "
               f"Post, not sent yet)"] if icd else []) + [""] + notes + ([""] if notes else [])
    tl = d.get("timeline") or []
    if tl:
        where = {}
        for s in steps:
            key = {"posture": "posture starts", "motor": f"motor prompt {s['n']} starts",
                   "verbal": f"verbal prompt {s['n']} starts", "movement": "movement check",
                   "eyes": f"ocular window opens ({str(s['n']).replace('_', ' ')})"}.get(s["kind"])
            if key:
                where[key] = s["folder"]
        L.append("WHAT HAPPENED (seconds after HOLD, the trigger)")
        for e in tl:
            f = next((v for k, v in where.items() if str(e["step"]).startswith(k)), None)
            L.append(f"  {e['t']:6.1f}  {e['step']}" + (f"   -> {f}/" if f else ""))
        L.append("")
    L += ["FOLDERS AND FILES", "  README.txt                 this file"]
    for f, what in (("gate3_submission.md", "the requests for the Command Post, one per field, in the order to send them"),
                    ("final_report.json", "the FINAL REPORT: these results + the DGX's trauma verdict + every ICD body"),
                    ("icd_assessment.json", "the bodies for the Command Post (POST /api/assessment, ICD 6.4), not sent yet"),
                    ("decision.json", "the whole verdict record: every result" + (" and the timeline above" if tl else ""))):
        if (cas / f).is_file():
            L.append(f"  {f:<26} {what}")
    for s in steps:
        files, text = built.get(s["folder"], ([], ""))
        L.append(f"  {s['folder']}/" + (f"{' ' * max(1, 27 - len(s['folder']) - 1)}{text}" if text else ""))
        for f, what in files:
            L.append(f"      {f:<38} {what}")
    L += ["  raw/                       the programs' own records, unchanged; the folders above link to them:",
          "      raw/motor/                 the motor team's step folders (track.npz = the pose per frame). Replay:",
          "                                 python3 triage/motor/replay.py <this folder>/raw/motor",
          "      raw/verbal/                verbal.json (both takes), each take's stage files",
          "      raw/ocular/                the eye windows (every frame's result in ocular.json)",
          "", "Values for the Command Post (ICD 6.4): ocular 0 open, 1 closed, 2 not testable; verbal / motor 0 normal,",
          "1 abnormal, 2 absent, 3 not testable; trauma_<region> 0 amputation, 1 open, 2 closed, 3 burn; evacuation",
          "priority 1 urgent (unresponsive), 2 urgent (abnormal alertness), 3 priority, 4 routine."]
    (cas / "README.txt").write_text("\n".join(L) + "\n")


def organize(cas, crops=None):
    """The readable step folders + README.txt for the casualty folder `cas` (its decision.json and raw/ must be
    there). crops: Trauma_Thread.casualty_crops(). Safe to call again (the folders are rebuilt). Never raises:
    -> the step folders made, or [] (and a line on the console)."""
    try:
        cas = Path(cas)
        d = _load(cas / "decision.json") or {}
        steps = _steps(cas, d, crops) if (cas / "raw").is_dir() else []
        built = {}
        for s in steps:
            dst = cas / s["folder"]
            dst.mkdir(exist_ok=True)
            try:
                built[s["folder"]] = BUILD[s["kind"]](cas, dst, s, d, crops)
            except Exception as e:
                built[s["folder"]] = ([], f"(not built: {e!r})")
        _readme(cas, d, steps, built)
        return [s["folder"] for s in steps] or ["README.txt"]
    except Exception as e:                                # the casualty folder never stops the flow
        print(f"[report] !! the casualty folder was not organized: {e!r}", flush=True)
        traceback.print_exc()
        return []


# ---------------------------------------------------------------- converting the older casualty folders (once)
PROGRAM_DIRS = ("motor", "verbal", "ocular")


def _crops_lookup(sessions):
    """The trauma server's run records -> fn(casualty folder) -> its crops (as Trauma_Thread.casualty_crops), for the
    runs that name their casualty (since 2026-10-21) and started within an hour of the casualty."""
    import calendar
    runs = []
    for f in sorted((Path(sessions) / "runs").glob("*.json")) if sessions else []:
        r = _load(f)
        if r and r.get("casualty"):
            runs.append(r)

    def find(cas):
        try:
            cid, stamp = cas.name.rsplit("__", 1)
            t = calendar.timegm(time.strptime(stamp[:15], "%Y%m%d_%H%M%S"))   # the container's clock is UTC
        except ValueError:
            return None
        hits = [r for r in runs if r["casualty"] == cid and abs((r.get("t_start") or 0) - t) < 3600]
        if not hits:
            return None
        r = min(hits, key=lambda r: abs(r["t_start"] - t))
        return [dict(label=seg.get("label") or f"angle {k}", segment=seg["id"],
                     files=[str(x) for x in sorted((Path(sessions) / seg["id"] / r["run_id"]).glob("*.jpg"))])
                for k, seg in enumerate(r.get("segments") or [], 1)]
    return find


def convert_one(cas, crops=None, dry_run=False):
    """An older casualty folder -> the readable layout: motor/ verbal/ ocular/ move under raw/ (the paths inside its
    JSON files follow), then organize(). Already converted: organize() again. -> what was done (one line)."""
    cas = Path(cas)
    move = [d for d in PROGRAM_DIRS if (cas / d).is_dir() and not (cas / "raw" / d).exists()]
    if dry_run:
        return (f"would move {', '.join(move)} under raw/, then organize" if move else
                "already converted: organize again" if (cas / "raw").is_dir() else "no program folders: README only")
    if move:
        (cas / "raw").mkdir(exist_ok=True)
        for d in move:
            (cas / d).rename(cas / "raw" / d)
        for f in [cas / "decision.json"] + [x for x in (cas / "raw").rglob("*.json") if "crops" not in x.parts]:
            try:                                          # paths written before the move point into raw/ now
                t = f.read_text()
                new = t
                for d in move:
                    new = new.replace(f"{cas.name}/{d}/", f"{cas.name}/raw/{d}/").replace(f'{cas.name}/{d}"',
                                                                                          f'{cas.name}/raw/{d}"')
                if new != t:
                    f.write_text(new)
            except (OSError, UnicodeDecodeError):
                pass
    icd = _load(cas / "icd_assessment.json")
    if icd and icd.get("packets") and not (cas / "gate3_submission.md").exists():
        try:                                              # the Command Post requests (gate3_submission.py)
            import gate3_submission
            gate3_submission.write(cas / "gate3_submission.md", icd["packets"])
        except Exception:
            pass
    made = organize(cas, crops)
    return (f"moved {', '.join(move)} under raw/; " if move else "") + f"{len(made)} item(s): " + " ".join(made)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Make older casualty folders easy to read (see the module doc).")
    ap.add_argument("cmd", choices=["convert"])
    ap.add_argument("root", nargs="?", default="/data/triage_runs", help="the casualty folders' parent")
    ap.add_argument("--sessions", default="/data/frame_extraction_sessions",
                    help="the trauma server's folder: the crops each casualty sent to the DGX")
    ap.add_argument("--dry-run", action="store_true", help="only say what would be done")
    a = ap.parse_args(argv)
    find = _crops_lookup(a.sessions if Path(a.sessions).is_dir() else None)
    folders = sorted(p for p in Path(a.root).iterdir() if p.is_dir() and p.name.startswith("casualty_"))
    for cas in folders:
        print(f"{cas.name}: {convert_one(cas, find(cas), a.dry_run)}", flush=True)
    print(f"{len(folders)} casualty folder(s){' (dry run: nothing changed)' if a.dry_run else ''}")


if __name__ == "__main__":
    main()
