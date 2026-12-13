#!/usr/bin/env python3
"""The pipeline's console, readable. Every line gets its component as a badge
(white text on the component's colour); messages: RED = error, YELLOW = fallback / warning,
GREEN = a model's prediction, else plain. Only PROGRESS is shown; the specifics (paths, settings,
per-frame / per-window details, the launcher's command, ...) only with --debug (TELEOPS_DEBUG=1),
marked  DEBUG  <component> message.
Two harmless blocks are folded: PyTorch's "compute capability 8.7" warning and ROS's
"rcutils ... serdata" notice (Humble reading a Jazzy topic).
Countdowns (countdown.py: "@@CD <tag> <id> <label> <n>" / "@@CD-END <tag> <id> <text>") are drawn in place
on one line (8 -> 7 -> ...). The cursor is hidden while this runs (no blinking next to a countdown) and
shown again on Ctrl-C and at the end.
The status box (2026-10-22): top right, grey-blue with black text, redrawn every BOX_EVERY_S (0.1 s; CPU / GPU
as the mean of the last BOX_MEAN_S) - the rover's mode (2026-10-24: "@@STAT mode=", checks.subscribe_mode), the camera's fps and
the pipeline's VRAM (the program's hidden "@@STAT fps=.. vram=.." lines, checks.CameraWatchdog), GPU / CPU load
and RAM (read here). Lines are wrapped short of it; it is wiped before every new line, so the scrollback keeps
no copies. Needs a terminal >= BOX_MIN_COLS wide; TELEOPS_STATBOX=0 turns it off.
humble.sh runs a program as   python3 prog.py ... 2>&1 | python3 colorize.py   (TELEOPS_COLOR=1).
No colours when the output is not a terminal (or NO_COLOR is set); Ctrl-C belongs to the program."""
import difflib
import os
import re
import shutil
import signal
import sys
import textwrap
import threading
import time

COLOR = (os.isatty(1) or os.environ.get("TELEOPS_FORCE_COLOR") == "1") and not os.environ.get("NO_COLOR")
TTY = os.isatty(1)
HIDE, SHOW = "\033[?25l", "\033[?25h"


def cursor(show):
    if TTY:
        sys.stdout.write(SHOW if show else HIDE)
        sys.stdout.flush()


# the program handles Ctrl-C; we read to EOF - and give the cursor back
signal.signal(signal.SIGINT, lambda *_: cursor(True))
SOURCE = os.environ.get("TELEOPS_SOURCE", "")          # Audio_Thread | Trauma_Thread (set by the wrappers)
DEBUG = os.environ.get("TELEOPS_DEBUG") == "1"
WIDTH = 14                                           # badge width
HERE = os.path.dirname(os.path.abspath(__file__))


def clock():
    """HH:MM:SS in the rover's local time (the container runs on UTC: TELEOPS_UTC_OFFSET, e.g. +0530)."""
    off = os.environ.get("TELEOPS_UTC_OFFSET", "")
    if len(off) == 5 and off != time.strftime("%z"):
        s = (1 if off[0] == "+" else -1) * (int(off[1:3]) * 3600 + int(off[3:5]) * 60)
        return time.strftime("%H:%M:%S", time.gmtime(time.time() + s))
    return time.strftime("%H:%M:%S")


# ~/teleops/stdout/debug_<run stamp>.txt (run_store.py): EVERY line the program prints, debug or not, as
# "<component> [HH:MM:SS] <message>"
_log = {"f": None, "tried": False, "cd": None}
_MAIN = {"on": False}                                # main(): the program's raw lines are logged there


def log(comp, msg, debug=False):
    if not _log["tried"]:
        _log["tried"] = True
        d = os.environ.get("TELEOPS_RUN_DIR", "").rstrip("/")
        if d:
            try:
                os.makedirs(os.path.join(HERE, "stdout"), exist_ok=True)
                _log["f"] = open(os.path.join(HERE, "stdout", f"debug_{os.path.basename(d)}.txt"), "a",
                                 buffering=1, errors="replace")
            except OSError:
                pass
    if _log["f"]:
        try:
            _log["f"].write(f"{comp:<13} [{clock()}] {'DEBUG ' if debug else ''}{plain(msg)}\n")
        except (OSError, ValueError):
            pass


def log_raw(line):
    """A raw program line into the debug file: a countdown as its first tick + its end, JSON| unmarked."""
    s = line.rstrip("\n")
    if s.startswith("@@CD"):
        p = s.split()
        if len(p) >= 4 and (p[0] == "@@CD-END" or _log["cd"] != p[2]):
            _log["cd"] = None if p[0] == "@@CD-END" else p[2]
            log(CD_COMP.get(p[1], "System"), " ".join(p[3:]))
        return
    if s.strip():
        comp, msg, _ = split(s)
        log(comp, msg[5:] if msg.startswith("JSON|") else msg)

# component: (name, light RGB background)
COMP = {
    "Launcher": (96, 125, 139), "Audio_Thread": (100, 149, 237), "Trauma_Thread": (186, 104, 200),
    "Motor": (77, 182, 172), "Triage": (121, 134, 203), "Speaker": (240, 98, 146),
    "Mode": (79, 195, 247), "Camera": (161, 136, 127), "Bridge": (144, 164, 174),
    "Smoke": (255, 138, 101), "Camfeed": (171, 71, 188), "System": (158, 158, 158),
    "Loader": (0, 151, 167), "Occular": (255, 112, 67), "RC": (255, 167, 38),
    "Report": (255, 143, 0), "Priority": (229, 57, 53),
}
TAGS = {"[extract]": "Trauma_Thread", "[audio]": "Audio_Thread", "[motor]": "Motor",
        "[triage]": "Triage", "[prompt]": "Speaker", "[mode]": "Mode", "[camera]": "Camera",
        "[bridge]": "Bridge", "[smoke]": "Smoke", "[smoke_ros]": "Smoke", "[camfeed]": "Camfeed",
        "[gpu]": "System", "[ros]": "System", "[verbal]": "Audio_Thread", "[loader]": "Loader",
        "[warm]": "Loader", "[rc]": "RC", "[ocular]": "Occular", "[report]": "Report", "[priority]": "Priority",
        "[flow]": "Audio_Thread"}                    # [flow]: the casualty flow's timeline (casualty_flow.py)
RED, YEL, GRN = (255, 107, 107), (255, 214, 102), (129, 230, 129)

ERR = re.compile(r"\bERROR\b|STOP:|Traceback|Exception|FAILED|\bError\b|core dumped|Aborted|\berror: ")
WARN = re.compile(r"!!|WARNING|FAILSAFE|fallback|FALLBACK|\bFLAG\b|no speaker|not played|behind")
# a model predicted something
TRANSCRIPT = re.compile(r"^Transcript \d+: ")         # what the casualty said: yellow, whatever it says
PRED = re.compile(r"attempt \d+: .*->|^motor: |==> VERBAL|RESULT |response: |"     # green: ONLY predictions
                  r"^Attempt \d+: (?!not needed)|^Posture: |^verbal: |^Trauma: |^YOLO detects face as |^Ocular: |^Trauma report ")   # and decisions
# the specifics: only with --debug
DETAIL = {
    "Trauma_Thread": r"^serving |^casualty angles: |^casualty frames: |^-- REGION|with no open run|"
                     r"^person: |^capture stopped|^DGX viewer: |^trauma frames: the motor task|"
                     r"^===== GLOBAL (?:START|STOP)\s+\S+\s+\((?!key[,)]|http:|rc:)|^>>> \S+_s\d+: ",
    "Audio_Thread": r"^face check|^--trauma:|^--audio-dummy:|^--(?:bypass|test): running the tasks now|^--bypass-audio:|^--skip-audio:|^feed: |^audio task = DUMMY|"
                    r"^==> \[\d|^==> wrote|^==> loading|^verbal models loaded|^==> speaking prompt|"
                    r"^\+\d+\.\ds |"                  # the casualty flow's timeline ([flow] +12.3s ...)
                    r"^--flip: |^listening on /mavros/state|^mode [A-Z][A-Z_]+\s|^mode Travel -> Stand-By|"
                    r"^YOLO detects face as|^YOLO does not detect face|^Angle \d+: \d+ trauma frame",
    "Triage": r"^>> Recording completed|models ready in",
    "Camera": r"ROS shut down",
    "Motor": r"^  casualty_|^models loaded \+ warmed up|^no person box for the trauma frames",
    "Bridge": r".", "System": r".",
    "Loader": r": already loaded$|^Models \(\d+\):$|^(?:audio|motor|ocular|trauma)\s+\S.*\(\d+ MB\)$|^Loading .*\.\.\.$",
    "Occular": r"^angle \d+: |^eye classifier on |^(?:motor|verbal) prompt \d+: |^after the posture: |^details: ",
    "Report": r"^ICD: |^\{|^Submission sequence: |^Casualty folder: |^ICD reports in |^Ocular: .*every angle$",
}
DETAIL = {k: re.compile(v) for k, v in DETAIL.items()}


BRIEF = [                                            # normal mode: the progress part of a line only
    (re.compile(r"\s+-> /\S+$"), ""),                                    # casualty header: its folder
    (re.compile(r" \| trauma done .*?\(must \w+\)"), ""),                # decision internals
    (re.compile(r"\s+\(\d+s, /[^)]*\)$"), ""),                            # decision: time + json path
    (re.compile(r" \(person in .*$"), ""),                                 # crops: selection stats
]


# normal mode: the technical lines in plain words. (regex, replacement or fn, style); style "head" =
# a blank line before + bold (a new section), "pred" = a model's result (green)
NICE_VERBAL = {"BYPASSED": "skipped", "DUMMY": "dummy", "NORMAL": "NORMAL", "ABNORMAL": "ABNORMAL"}


def W(label):
    """a predicted value as the console shows it: CAPITALS, 'NOT TESTABLE' with a space"""
    return label.strip().upper().replace("_", " ").replace("NON-TESTABLE", "NOT TESTABLE")


def _decision(m):
    v, mo, d, rest = m.group(1), m.group(2), m.group(3), m.group(4)
    out = (f"Decision: {'TRAUMA ANGLES' if d == 'TRAUMA' else 'NO TRAUMA NEEDED'}  ·  verbal {W(v)}  ·  motor "
           f"{'SKIPPED' if mo == 'None' else W(mo)}")
    return out + ("  ·  forced by --trauma" if "forced" in rest else "")


def _assessed(m):
    return f"Decision: ASSESSED  ·  {m.group(1)} s  ·  {m.group(2)} trauma frame(s) to the DGX"


def _motor(m):
    inner = re.sub(r"\s*\(.*$", "", m.group(2))                  # the reason without its numbers
    return f"Motor result: {W(m.group(1))}  ·  {inner}"


def region(name):
    """the triage LLM's region (TorsoFront) as the console shows it (Torso-Front)"""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "-", name.strip())


def _verbal(m):
    lists = re.findall(r"\[([^]]*)\]", m.group(2))
    regs = re.findall(r"'([^']+)'", lists[0]) if lists else []
    types = re.findall(r"'([^']+)'", lists[1]) if len(lists) > 1 else []
    inj = [f"{region(r)} {W(types[i]) if i < len(types) else ''}".strip() for i, r in enumerate(regs)
           if r not in ("No Region", "No Injury", "N/A")]
    return f"Verbal result: {W(m.group(1))}  ·  injuries named: {', '.join(inj) if inj else 'NONE'}"


def _attempt(m):
    value, rest = (m.group(2).split(" - ", 1) + [""])[:2]
    return f"Take {m.group(1)}: {W(value)}" + (f"  ·  {rest}" if rest else "")


def _camera(m):
    kind, name = m.group(1), m.group(2)
    src = {"ros": "fcb_jazzy", "fcb": "direct"}.get(kind, f"{kind} {name.split('/')[-1]}")
    return f"Camera: {src}  ·  {m.group(3)}×{m.group(4)}  ·  {m.group(5)} fps"


def _mode_change(m):
    """'mode Stand-By -> Travel  (casualty assessed)' -> 'Mode: TRAVEL'; a reason only when it says something"""
    to, why = m.group(2), m.group(3)
    if (to == "Travel" and why in ("casualty assessed", "casualty done", "no trauma")) or \
            (to == "Change" and why.startswith("drive to angle")):         # (the Pilot line says where)
        return f"Mode: {to.upper()}"
    return f"Mode: {to.upper()}  ·  {why}"


def _motor_prompt(m):
    """'(no speaker) PROMPT: Can you hear me? Please raise one arm ...' -> 'Motor prompt: raise one arm'"""
    t = m.group(1)
    for key in ("raise both hands", "raise one arm", "cross your arms", "both arms"):
        if key in t.lower():
            return f"Motor prompt: {key}"
    return f"Prompt: {t}"


def _ocular(m):
    return f"Ocular: {W(m.group(1))}  ·  {m.group(2)}"


REWRITE = [
    (r"^mode starting mode (\S+)$", r"Rover mode: \1  ·  MAVROS up", None),      # the first /mavros/state
    (r"^mode (?:!! )?WARNING: /mavros/state: silent for (\d+)s.*$",
     r"MAVROS silent for \1 s  ·  the rover's modes are not seen (the keys H / G / M work meanwhile)", None),
    (r"^mode /mavros/state: receiving(?: again)?$", "MAVROS up again", None),
    (r"^mode (?:!! )?WARNING: mavros is up but NOT connected to the autopilot.*$",
     "MAVROS lost the Cube (connected: false) - the USB cable, or the Cube rebooting", None),
    (r"^mode autopilot connected$", "MAVROS connected to the Cube again", None),
    (r"^mode /mavros/state: receiving - (.*)$", r"MAVROS up again  ·  \1", None),
    (r"^Travel: waiting for (\S+).*$", r"Travel  ·  waiting for \1", None),
    (r"^mode (?:!! )?WARNING: /mavros/state: nothing received.*$",
     "No MAVROS  ·  the keys H / G / M drive the modes, nothing is sent to the rover", None),
    (r"^mode Change -> Stand-By\s+\(angle (\d+) of \S+\)$", r"Angle \1", "head"),
    (r"^mode (\S+) -> (\S+)\s+\((.*)\)$", _mode_change, None),
    (r"^terminal: (L = .*)$", r"Keys: \1", None),
    (r"^Recorded \(attempt (\d+)\)$", r"Take \1 recorded", None),
    (r"^Trauma: needed - (?:a 2nd angle after the verdict|the DGX judges the frames) \(verbal NORMAL, but no injury described\)$",
     "Trauma: NEEDED  ·  verbal NORMAL, no injury named", "pred"),
    (r"^Trauma: needed - (?:a 2nd angle after the verdict|the DGX judges the frames) \(verbal (.+)\)$",
     lambda m: f"Trauma: NEEDED  ·  verbal {W(m.group(1))}", "pred"),
    (r"^camera: (\w+) \(\w+\) via (\S+) (\d+)x(\d+) ~(\d+) fps$",
     lambda m: f"Camera: {'fcb_jazzy' if m.group(1) == 'ros' else 'direct'}  ·  {m.group(3)}×{m.group(4)}  ·  "
               f"{m.group(5)} fps", None),
    (r"^Ocular: (\S+)\s+·\s+(.*)$", _ocular, "pred"),
    (r"^-- FRAMES (.+?) -> \S+\s+\(.+?\)\s+(\d+) frame\(s\).*$",
     lambda m: f"Trauma frames: {W(m.group(1))}  ·  {m.group(2)} frame(s) to the DGX", None),
    (r"^run (\S+) CLOSED - every segment published$", "Trauma run closed  ·  the DGX judges it", None),
    (r"^\(no speaker\) PROMPT: (.*)$", _motor_prompt, None),
    (r"^>>> PILOT: trauma needed, but Trauma_Thread is off here.*$", "Trauma needed - Trauma_Thread is off, so no angles", None),
    (r"^===== casualty #(\d+) \((\S+)\): (.+?) =====.*$", r"Casualty \1", "head"),
    (r"^verbal: (.+?)\s{2,}injuries: (.*)$", _verbal, "pred"),
    (r"^motor: (\w+) \((.*)\)$", _motor, "pred"),
    (r"^Attempt (\d+): not needed \(attempt 1 is NORMAL\)$", r"Take \1: NOT NEEDED  ·  take 1 is NORMAL", None),
    (r"^Attempt (\d+): not needed \(attempt 1 is NORMAL\) - (.+)$", r"Take \1: NOT NEEDED  ·  take 1 is NORMAL", None),
    (r"^Attempt (\d+): (.+)$", _attempt, "pred"),
    (r"^Trauma: not needed \(verbal NORMAL, no injury described\)$",          # 2026-11-04: no vision trauma
     "Trauma: NOT NEEDED  ·  verbal NORMAL, no injury", "pred"),
    (r"^Trauma: not needed \(injuries described: (.*)\)$",
     lambda m: "Trauma: NOT NEEDED  ·  injuries described: " + ", ".join(region(r) for r in m.group(1).split(",")), "pred"),
    (r"^Trauma: needed - angles \(verbal NORMAL, but no injury described\)$",
     "Trauma: NEEDED  ·  verbal NORMAL, no injury described", "pred"),
    (r"^Trauma: needed - angles \(verbal (.+)\)$", lambda m: f"Trauma: NEEDED  ·  verbal {W(m.group(1))}", "pred"),
    (r"^Posture: (\w+)( \(uncertain\))?$", lambda m: f"Posture: {W(m.group(1))}" + ("  ·  uncertain" if m.group(2)
                                                                                   else ""), "pred"),
    (r"^YOLO detects face as \((\d+), (\d+)\)$", r"Face: FOUND  ·  at (\1, \2)", "pred"),
    (r"^YOLO does not detect face\s*(?:\((.*)\))?$", lambda m: "Face: NOT FOUND" + (f"  ·  {m.group(1)}" if m.group(1)
                                                                                     else ""), None),
    (r"^Ocular: (\S+)\s+\((.*)\)$", lambda m: f"Ocular: {W(m.group(1))}  ·  {m.group(2)}", "pred"),
    (r"^==> VERBAL (.+?) \| MOTOR (\S+) -> (TRAUMA|finished)(.*)$", _decision, "headpred"),
    (r"^==> ASSESSED in (\d+) s: .*\| trauma frames (\d+)(?:\s+\(.*\))?$", _assessed, "headpred"),
    (r"^audio task SKIPPED.*$", "Audio task skipped", None),
    (r"^--(?:bypass|test): running the tasks now(.*)$", r"Running the tasks now\1", None),
    (r"^>>> PILOT: (.*)$", r"Pilot: \1", None),
    # --manual: a capture (key / web button / RC mode change) opens the casualty, n / Next casualty closes it
    (r"^===== GLOBAL START\s+(\S+)\s+\((?:key|http:\S+|rc:\S+)\) =====$", r"Casualty started  ·  \1", "head"),
    (r"^===== GLOBAL STOP\s+(\S+)\s+\((?:key|http:\S+|rc:\S+), (\d+) segments\) =====$",
     r"Casualty closed  ·  \2 capture(s) - the DGX gives the verdict", None),
    (r"^-- CAPTURE (\d+) -> \S+\s+\((?:key|http:(\S+)|rc:(\S+))\)(?:\s+(\d+) frame\(s\).*)?$",
     lambda m: f"Capture {m.group(1)} taken" + (f"  ·  {m.group(4)} frame(s)" if m.group(4) else "")
     + (f"  ·  web button ({m.group(2)})" if m.group(2) else "")
     + (f"  ·  RC mode -> {m.group(3)}" if m.group(3) else ""), None),
    # the casualty angles: a run per casualty, a segment per angle
    (r"^===== GLOBAL START\s+(\S+)\s+\((.+)\) =====$", r"Trauma run opened  ·  \1", "head"),
    (r"^===== GLOBAL STOP\s+(\S+)\s+\((.+), (\d+) segments\) =====$", r"Trauma run closing  ·  \3 segment(s)", None),
    (r"^run (\S+) CLOSED - every segment published$", "Trauma run closed  ·  every segment sent - the DGX runs the inference", None),
    (r"^-- FRAMES (\w+) -> \S+\s+\(.+?\)\s+(\d+) frame\(s\), (\d+) with a person box.*$",
     lambda m: f"Trauma frames: {W(m.group(1))}  ·  {m.group(2)} frame(s) to the DGX  ·  {m.group(3)} with a person box",
     None),
    (r"^trauma frames: the motor task's .*$", "Trauma frames: from the motor task  ·  no gallery models", None),
    (r"^-- ANGLE (\d+) -> \S+\s+\((.+?)\)\s+(\d+) frame\(s\).*$", r"Angle \1: \3 frame(s)  ·  to the gallery", None),
    (r"^angle 1: (\S+) clip recording beside the tasks$", r"Angle 1: \1 clip recording", None),
    (r"^>>> \S+_s(\d+): (\d+) raw frame\(s\) published.*$", r"Segment \1: raw frame sent", None),
    (r"^>>> \S+_s(\d+): (\d+) crop\(s\) published.*$", r"Segment \1: \2 crop(s) sent", None),
    (r"^--skip-trauma: .*$", "Trauma_Thread off - decisions are only logged", None),
    (r"^camera: (\w+) (\S+) (\d+)x(\d+) ~(\d+) fps$", _camera, None),
    (r"^Ctrl-C: stop (?:capturing|listening), closing the open (?:run|casualty).*$", "Stopping ...", None),
    (r"^second Ctrl-C .*$", "Stopped now  (queued segments not sent)", None),
    (r"^selection is behind: (\d+) segment\(s\) waiting.*$", r"\1 segment(s) waiting to be processed", None),
    (r"^\(no speaker\) PROMPT: (.*)$", r"Prompt: \1", None),
    (r"^no speaker connected: prompts are PRINTED.*$", "No speaker - the prompts are printed", None),
    (r"^casualty closed - finishing the last angles' crops.*$", "Casualty closed - finishing the last angles", None),
    (r"^still SERVING crops on \S+\. Ctrl-C again to exit\.$", "Crops still served  ·  Ctrl-C again to exit", None),
    (r"^exiting - finishing the queued segments first.*$", "Finishing the last segments  ·  Ctrl-C again: stop now", None),
    (r"^exit\.$", "Done", None),
]
REWRITE = [(re.compile(rx), rep, st) for rx, rep, st in REWRITE]


PROMPT = re.compile(r'^Prompt (\d+): "(.*)"$')
PROMPT_OF = {"Motor": "Motor prompt", "Audio_Thread": "Verbal prompt"}   # who printed 'Prompt n: "..."'


def rewrite(msg, comp=None):
    """normal mode -> (plain message, style or None). A spoken prompt keeps its words, named by its task:
    'Motor prompt 1: "..."' / 'Verbal prompt 1: "..."' (2026-10-22, the user: with no speaker they must be
    printed; was 'Verbal prompt n' for both, without the words)."""
    m = PROMPT.match(msg)
    if m:
        return f'{PROMPT_OF.get(comp, "Prompt")} {m.group(1)}: "{m.group(2)}"', None
    for rx, rep, st in REWRITE:
        m = rx.match(msg)
        if m:
            return (rep(m) if callable(rep) else m.expand(rep)), st
    return msg, None


def screen_cols():
    """the terminal's full width (0 = unknown)"""
    try:
        c = int(os.environ.get("TELEOPS_COLS") or 0)
    except ValueError:
        c = 0
    return c or shutil.get_terminal_size(fallback=(0, 0)).columns


def box_fits(cols=None):
    """is there a status box in this terminal (drawn by the colorize.py that reads the program)?"""
    return BOX_WANTED and (cols if cols is not None else screen_cols()) >= BOX_MIN_COLS


def term_cols():
    """the width for text: the full width, less the status box's columns when there is one"""
    c = screen_cols()
    return c - BOX_W - 1 if box_fits(c) else c


def wrap(msg, indent):
    """the message in lines that fit the terminal (none when it is unknown / too narrow). With the status box a
    long word is broken too: a line under the box would lose its end when the box is wiped."""
    room = term_cols() - indent - 1
    if room < 30 or len(msg) <= room:
        return [msg]
    return textwrap.wrap(msg, room, break_long_words=box_fits(), break_on_hyphens=False) or [msg]


def brief(msg):
    if DEBUG:
        return msg
    for rx, rep in BRIEF:
        msg = rx.sub(rep, msg)
    return msg


def esc(*rgb, bg=False):
    return f"\033[{48 if bg else 38};2;{rgb[0]};{rgb[1]};{rgb[2]}m" if COLOR else ""


def reset():
    return "\033[0m" if COLOR else ""


MARK = re.compile(r"\[\[(\w+):(.*?)\]\]")
PAINT = {"red": RED, "yellow": YEL, "green": GRN, "blue": (100, 170, 255), "orange": (255, 160, 80),
         "magenta": (220, 130, 255), "grey": (150, 150, 150)}


def plain(msg):
    """the markup out: the text only (the debug .txt, no-colour terminals)"""
    return MARK.sub(lambda m: m.group(2), msg)


def marked_lines(msg, indent):
    """a [[colour:text]] message -> its wrapped lines, each painted (the markup survives the wrap)"""
    segs, i = [], 0
    for m in MARK.finditer(msg):
        segs += [(msg[i:m.start()], None), (m.group(2), m.group(1))]
        i = m.end()
    segs.append((msg[i:], None))
    text = "".join(t for t, _ in segs)
    cols = [c for t, c in segs for _ in t]
    out, pos = [], 0
    for ln in wrap(text, indent):
        start = text.find(ln, pos)
        start = pos if start < 0 else start
        pos = start + len(ln)
        line, run, cur = "", "", cols[start] if ln else None
        for j, ch in enumerate(ln + "\0"):
            c = cols[start + j] if j < len(ln) else "end"
            if c != cur:
                line += (f"\033[1m{run}{reset()}" if cur == "bold" else f"{esc(*PAINT[cur])}{run}{reset()}"
                         if cur in PAINT else run) if COLOR else run
                run, cur = "", c
            run += ch
        out.append(line)
    return out


def fmt_msg(msg, kind):
    col = {"err": RED, "warn": YEL, "pred": GRN}.get(kind)
    return f"{esc(*col)}{msg}{reset()}" if col else msg


MARKUP = ("Report", "Priority")                      # components whose lines carry [[colour:text]] markup


# a sub-component's badge starts (2 characters) in its parent's colour
PARENT = {"Motor": "Audio_Thread", "Occular": "Trauma_Thread"}


def badge(comp):
    if not COLOR:
        return f"[{comp}]"
    text, white = f" {comp:<{WIDTH}}", "\033[1;38;2;255;255;255m"
    if comp in PARENT:                                   # 2 characters of the parent, then the name shifted by 2
        return (f"{esc(*COMP[PARENT[comp]], bg=True)}  "
                f"{esc(*COMP[comp], bg=True)}{white} {comp:<{WIDTH - 2}}{reset()}")
    return f"{esc(*COMP[comp], bg=True)}{white}{text}{reset()}"


# ---------------------------------------------------------------- the status box (top right)
BOX_BG, BOX_TITLE_BG, BOX_FG = (144, 164, 174), (120, 144, 156), (0, 0, 0)   # grey-blue, darker title, black
BOX_W, BOX_MIN_COLS, BOX_MIN_ROWS = 26, 100, 12      # its width; the smallest terminal that gets one
BOX_WANTED = TTY and COLOR and os.environ.get("TELEOPS_STATBOX", "1") != "0"
GPU_LOAD = ("/sys/devices/platform/gpu.0/load", "/sys/devices/gpu.0/load",       # Jetson: per mille
            "/sys/devices/platform/bus@0/17000000.gpu/load")
STAT_STALE_S = 3.0                                   # no @@STAT for this long: the program's values are unknown
BOX_EVERY_S = 0.1                                    # redrawn this often (2026-10-22, the user: 0.1 s; was 1 s)
BOX_MEAN_S = 1.0                                     # CPU / GPU: the mean over this long (0.1 s alone jumps about)
_box = {"on": False, "drawn": None, "cpu": None, "cpu_hist": [], "gpu": None, "gpu_hist": [], "ram": None,
        "stat": {}, "stat_ts": {}}
_tty = threading.RLock()                             # the box thread and the program's lines take turns


def stat_line(line):
    """'@@STAT fps=59.8 vram=3221225472' (the camera watchdog, every second) / '@@STAT mode=HOLD' (the rover's mode,
    ~1 Hz: checks.subscribe_mode) -> the box's values, each with its own time (stale after STAT_STALE_S: '-')"""
    now = time.time()
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        if k != "mode":
            try:
                v = float(v)
            except ValueError:
                continue
        _box["stat"][k], _box["stat_ts"][k] = v, now


def _recent(hist, now):
    """hist (a list of (time, ...)) cut to the last BOX_MEAN_S (keeping one older sample as the start)"""
    while len(hist) > 2 and now - hist[1][0] >= BOX_MEAN_S:
        hist.pop(0)


def _sample():
    """CPU (all cores) and GPU load over the last BOX_MEAN_S, and RAM, from /proc and /sys"""
    now = time.monotonic()
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        h = _box["cpu_hist"]
        h.append((now, sum(v) - v[3] - v[4], sum(v)))         # idle and iowait are not busy
        _recent(h, now)
        (_, b0, t0), (_, b1, t1) = h[0], h[-1]
        _box["cpu"] = 100.0 * (b1 - b0) / (t1 - t0) if t1 > t0 else _box["cpu"]
    except (OSError, ValueError, IndexError):
        _box["cpu"] = None
    load = None
    for path in GPU_LOAD:
        try:
            with open(path) as f:
                load = int(f.read().strip()) / 10.0
            break
        except (OSError, ValueError):
            continue
    h = _box["gpu_hist"]
    if load is None:
        h.clear()
    else:
        h.append((now, load))
        _recent(h, now)
    _box["gpu"] = sum(x for _, x in h) / len(h) if h else None
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for ln in f:
                k, _, v = ln.partition(":")
                mem[k] = int(v.split()[0]) * 1024
        _box["ram"] = (mem["MemTotal"] - mem["MemAvailable"], mem["MemTotal"])
    except (OSError, ValueError, KeyError, IndexError):
        _box["ram"] = None


def box_rows():
    """the box's lines: (text, title?)"""
    now = time.time()
    fps, vram, mode = (_box["stat"].get(k) if now - _box["stat_ts"].get(k, 0.0) < STAT_STALE_S else None
                       for k in ("fps", "vram", "mode"))
    gb = 1024 ** 3
    rows = [("Mode", mode or "-"),
            ("Camera", "-" if fps is None else "no frames" if fps <= 0 else f"{fps:.1f} fps"),
            ("GPU", "-" if _box["gpu"] is None else f"{_box['gpu']:.0f} %"),
            ("CPU", "-" if _box["cpu"] is None else f"{_box['cpu']:.0f} %"),
            ("VRAM", "-" if vram is None else f"{vram / gb:.1f} GB"),
            ("RAM", "-" if _box["ram"] is None else f"{_box['ram'][0] / gb:.1f} / {_box['ram'][1] / gb:.1f} GB")]
    inner = BOX_W - 2
    out = [(f" {'STATUS':<{inner - 8}}{clock():>8} ", True)]
    out += [(f" {k:<7}{v:>{inner - 7}} ", False) for k, v in rows]
    return out


def box_erase():
    """the box off the screen (its own columns only), before a line is written: no copy in the scrollback"""
    if _box["drawn"]:
        n, col = _box["drawn"]
        sys.stdout.write("\0337" + "".join(f"\033[{r};{col}H\033[0m\033[K" for r in range(1, n + 1)) + "\0338")
        _box["drawn"] = None


def box_draw():
    """the box at the top right of the screen; the cursor goes back where it was"""
    if not _box["on"]:
        return
    size = shutil.get_terminal_size(fallback=(0, 0))
    cols = screen_cols()
    if not box_fits(cols) or size.lines < BOX_MIN_ROWS:
        return
    col = cols - BOX_W                                 # its last column is cols - 1: the edge stays free
    if _box["drawn"] and _box["drawn"][1] != col:      # the terminal was resized: off its old place first
        box_erase()
    parts = ["\0337"]
    for r, (text, title) in enumerate(box_rows(), 1):
        parts.append(f"\033[{r};{col}H{esc(*(BOX_TITLE_BG if title else BOX_BG), bg=True)}{esc(*BOX_FG)}"
                     f"{chr(27) + '[1m' if title else ''}{text}\033[0m")
    parts.append("\0338")
    sys.stdout.write("".join(parts))
    _box["drawn"] = (len(parts) - 2, col)


class _Writing:
    """with _Writing(): ... - a write to the terminal: the box off before, back on after"""

    def __enter__(self):
        _tty.acquire()
        box_erase()

    def __exit__(self, *exc):
        try:
            box_draw()
            sys.stdout.flush()
        finally:
            _tty.release()


def box_start():
    """the box on (main() only, not the warm client's say()): redrawn every BOX_EVERY_S, over itself (no wipe:
    no flicker; only a line written below wipes it first)"""
    if not BOX_WANTED:
        return
    _box["on"] = True

    def tick():
        while True:
            _sample()
            with _tty:
                box_draw()
                sys.stdout.flush()
            time.sleep(BOX_EVERY_S)
    threading.Thread(target=tick, name="status-box", daemon=True).start()


CD_COMP = {"audio": "Audio_Thread", "motor": "Motor", "trauma": "Trauma_Thread"}
_cd = {"id": None}                                   # the countdown drawn on the current (open) line


def _cd_close():
    if _cd["id"] is not None:
        sys.stdout.write("\n")
        _cd["id"] = None


def countdown(line):
    """'@@CD tag id label n' / '@@CD-END tag id text' -> the countdown's line, redrawn in place."""
    parts = line.split()
    end = parts[0] == "@@CD-END"
    if len(parts) < 4:
        return
    tag, cid = parts[1], parts[2]
    comp = CD_COMP.get(tag, "System")
    msg = " ".join(parts[3:]) if end else f"{' '.join(parts[3:-1])} {parts[-1]}"
    if not TTY:                                      # a log: the first tick and the end only
        if end or _cd.get("seen") != cid:
            _cd["seen"] = cid
            out(comp, msg, "err" if end and ERR.search(msg) else None)    # an end is an event: plain
        return
    with _Writing():
        if _cd["id"] == cid:
            sys.stdout.write("\r\033[2K")          # the same countdown: redraw its line
        else:
            _cd_close()
        stamp = f" [{clock()}]" if DEBUG else ""
        sys.stdout.write(f"{badge(comp)}{stamp} {fmt_msg(msg, 'err') if end and ERR.search(msg) else msg}")
        if end:
            sys.stdout.write("\n")
            _cd["id"] = None
        else:
            _cd["id"] = cid


_said = set()                                        # lines shown once per casualty


def out(comp, msg, kind=None, detail=False):
    if not _MAIN["on"]:                              # a message from outside the program (the Loader)
        log(comp, msg, detail)
    stamp = f" [{clock()}]" if DEBUG else ""         # --debug: the time after the component
    if detail:
        if not DEBUG:
            return
        _cd_close()
        head = (f"\033[48;2;255;255;255m\033[38;2;0;0;0m DEBUG {reset()} {esc(*COMP[comp])}{comp}{reset()}"
                if COLOR else f"DEBUG {comp}")
        indent = len(" DEBUG ") + 1 + len(comp) + 1 if COLOR else len(f"DEBUG {comp} ")
        indent += len(stamp)
        lines, bold = wrap(msg, indent), False
    else:
        style = None
        if not DEBUG and comp not in MARKUP:          # the Report / Priority lines are written as they show
            msg, style = rewrite(brief(msg), comp)
            if style and "pred" in style and kind not in ("err", "warn"):
                kind = "pred"
            if msg.startswith(("Casualty ", "Angle ")):  # a new casualty / angle: its lines are new again
                _said.clear()
            elif msg.startswith("Trauma: NEEDED"):      # said ONCE per casualty, whatever the reason (each take says
                if "Trauma: NEEDED" in _said:           # it; 2026-10-22, the user: no decision shown twice)
                    return
                _said.add("Trauma: NEEDED")
        head = badge(comp)
        indent = (WIDTH + 2 if COLOR else len(f"[{comp}] ")) + len(stamp)
        lines, bold = wrap(msg, indent), bool(style and "head" in style) and COLOR
    if MARK.search(msg):                              # coloured parts: painted here, wrapped with padding
        lines, kind, bold = marked_lines(msg, indent), None, False
    head = head + stamp
    with _Writing():
        _cd_close()
        for i, part in enumerate(lines):
            text = fmt_msg(part, kind)
            if bold:
                text = f"\033[1m{text}{reset()}"
            sys.stdout.write(f"{head if i == 0 else ' ' * indent} {text}\n" if i == 0 else f"{' ' * indent}{text}\n")


def split(line):
    """-> (component, message, tagged)"""
    s = line.rstrip("\n")
    for tag, comp in TAGS.items():
        if s.startswith(tag):
            msg = s[len(tag):].strip()
            if tag in ("[mode]", "[smoke]", "[smoke_ros]") and SOURCE in COMP:   # which thread said it
                return SOURCE, ("mode " + msg) if tag == "[mode]" else msg, True
            return comp, msg, True
    st = s.strip()
    if s.startswith("  casualty_") or st.startswith("models loaded + warmed up"):
        return "Motor", s if s.startswith("  casualty_") else st, False
    if st.startswith(("Act in", "ACT NOW")):
        return "Speaker", st, True
    if st.startswith("Listening"):
        return "Audio_Thread", st, True
    if st.startswith("==>") or st.startswith("verbal models loaded"):
        return "Audio_Thread", st, not st.startswith(("==> loading", "verbal models loaded"))
    return "System", st, False


# two threads printing at once can glue their lines together: split again at the next tag
GLUED = re.compile(r"(?<=\S)(?=\[(?:audio|extract|motor|triage|prompt|mode|camera|bridge|smoke|smoke_ros|camfeed|flow)\] )"
                   r"|(?<=\S)(?=\s{2}casualty_\w+: )|(?<=\S)(?=@@(?:CD|STAT) |@@GAP)")


def lines():
    for raw in iter(sys.stdin.readline, ""):
        parts = GLUED.split(raw.rstrip("\n"))
        for p in parts:
            yield p + "\n"


def main():
    fold, said, tb = None, set(), False
    usage, flags = False, set()
    _MAIN["on"] = True
    for line in lines():
        if line.startswith("@@STAT "):               # the status box's values: never shown, never logged
            stat_line(line)
            continue
        if line.startswith("@@GAP"):                 # a casualty's end: ONE empty line (2026-10-22, the user)
            with _Writing():
                _cd_close()
                sys.stdout.write("\n")
            if _log["f"]:
                _log["f"].write("\n")
            continue
        log_raw(line)                                # stdout/debug_<stamp>.txt: everything, debug or not
        if fold:
            if fold(line):
                fold = None
            continue
        if "UserWarning: Found GPU" in line and "compute capability" in line:
            fold = lambda l: "_warn_unsupported_code" in l          # noqa: E731
            if "torch" not in said:
                out("System", "PyTorch: Orin is CC 8.7, runs the sm_80 kernels (its warning is harmless)",
                    detail=True)
                said.add("torch")
            continue
        if line.startswith(">>> [rcutils|"):
            fold = lambda l: l.startswith("<<<")                     # noqa: E731
            if "rcutils" not in said:
                out("System", "ROS Humble <-> Jazzy serdata notice (harmless; frames still arrive)", detail=True)
                said.add("rcutils")
            continue
        if not line.strip():
            continue
        if line.startswith("@@CD"):
            countdown(line)
            continue
        if line.startswith("Traceback (most recent call last)"):
            tb = True
        if tb:                                                       # a traceback: all of it, red
            out("System", line.rstrip("\n"), "err")
            if not line.startswith((" ", "Traceback")):
                tb = False
            continue
        st = line.strip()
        if st.startswith("usage: ") or (usage and line.startswith(" ") and st.startswith(("[", "-"))):
            usage = True                                             # argparse's usage block: specifics
            flags.update(re.findall(r"--[\w-]+", st))
            out(SOURCE if SOURCE in COMP else "System", st, detail=True)
            continue
        usage = False
        m = re.search(r"error: (?:unrecognized arguments|argument [^:]+): ?(.*)", st)
        if m:                                                        # a bad flag: say which, and the closest
            bad = [b for b in m.group(1).split() if b.startswith("--")]
            hints = [f"{b} -> did you mean {c[0]}?" for b in bad
                     for c in [difflib.get_close_matches(b, sorted(flags), n=1, cutoff=0.6)] if c]
            msg = ("unrecognized flag " + " ".join(bad)) if bad else st.split("error: ", 1)[-1]
            out(SOURCE if SOURCE in COMP else "System",
                msg + ("   (" + "; ".join(hints) + ")" if hints else ""), "err")
            continue
        comp, msg, tagged = split(line)
        if msg.startswith("JSON|"):                                  # the LLM's answer, formatted: as it is
            out(comp, msg[5:], None)
            continue
        kind = ("warn" if TRANSCRIPT.search(msg) else "err" if ERR.search(msg) else "pred" if PRED.search(msg)
                else "warn" if WARN.search(msg) else None)
        if comp in MARKUP:                                           # coloured by their markup, not by a regex
            kind = "warn" if msg.startswith("!! ") else None
        if msg.startswith("!! "):
            msg = msg[3:]
        detail = (comp in DETAIL and DETAIL[comp].search(msg)) or (not tagged and kind != "err")
        if comp == "Motor" and msg.startswith("motor: ") and "  FLAGS:" in msg:   # the result; flags = specifics
            msg, flags = msg.split("  FLAGS:", 1)
            out(comp, msg, "pred")
            out(comp, "FLAGS:" + flags, "warn", detail=True)
            continue
        if kind == "err":
            detail = False                                           # errors always show
        out(comp, msg, kind, detail=bool(detail))


if __name__ == "__main__":
    cursor(False)
    box_start()
    try:
        main()
    finally:
        with _tty:
            _box["on"] = False
            box_erase()
            _cd_close()
            sys.stdout.flush()
        cursor(True)
