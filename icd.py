"""The challenge command post's Gate 3 report format (teleops 2026-10-21), from docs/ICD.pdf (Interface Control
Document, Systems, Phase 3 Rev 4, July 2026) section 6.4 and docs/DTC.pdf (Systems Competition Rules, Finals,
2026-09-11) section 9.8.2.3 / Appendix 10.1.

Every Gate 3 inference becomes the JSON body of one POST /api/assessment (one field per request, linked by
casualty_id). Nothing is POSTed here.

    {"casualty_id": <int 0-99>, "team": <str>, "system": <str>, "type": <str>, "value": <int>, "time_ago": <int>,
     "latitude": <float>, "longitude": <float>}

2026-11-01 (the user): + the casualty's location - latitude / longitude as the ICD's POST /api/location has
them (no level: not needed in Gate 3) (DTC 9.8.2.3: Gate 3 needs "casualty ID, and location"): the point 2.5 m ahead of the rover along the Pixhawk's
heading, read when the pipeline is triggered (location.py). None (no GPS fix / heading, a bench test): those two
keys are left out.

The reports (2026-10-22 / 23, the user): one per prediction, exactly that body and nothing else, named
<order>_<type>.json (<order> = the sending order, gate3_submission.ORDER).
- ONE report per field per casualty: Gate 3 takes no second report of a field and no revision. The first value of a
  field is its report; a later one (e.g. the DGX's injury on a region the casualty already named) is not made - it
  goes to `skipped` instead.
- 2026-11-01 (the user): the NX's reports stay ON THE NX - written as they are made, in IRIS's layout:
      ICD_DIR/reports/<folder>/<order>_<type>.json   the report
      ICD_DIR/images/<folder>/<order>_<type>.jpg     its proof image (the camera frame of the moment that report's
                                                     sensors started their feed; none: a "NO CAMERA FRAME" picture)
      ICD_DIR/index.json                             <folder> -> its rover run, casualty_id, started, location
  ICD_DIR = ~/teleops/data/icd. <folder> = the casualty's number on this NX: 1 + the highest folder there, given as
  its Stand-By begins, going on across runs. The DGX's trauma reports (from the frames) are written on the DGX
  only, in the same layout, under the SAME folder number (it comes with the frames: the run record). Nothing is
  served to the DGX (no port 9865) and nothing comes back from it.
- casualty_id in the bodies: the mission's (/mission/assess_target), else this run's number, 1, 2, 3 ...
- time_ago: whole seconds from the observation (the packet's assessed_at: the arm held / the response window's end /
  the posture; the end of the kept take; the last eye frame with a face; the last trauma frame sent) to the moment
  the report is made. Sent later: add the seconds since then.
- Posting (--post) comes later, once the Ground Control System's settings are known.

2026-11-02 (the user): THE GCS = the other team's GCS GUI. Its transmitter on this
rover (uxv-transmit, ~/uxv) sends ~/reports/*.json and ~/images/<id>/* to the GCS; the GCS finds the challenge casualty ID
from the LOCATION (the course point within 2 m) and POSTs /api/assessment itself. write_gcs() writes the casualty's
file there (humble.sh mounts ~/reports and ~/images at GCS_DIR): ONE JSON per casualty, the fields side by side,
in the format agreed with the GUI's side -
    {"casualty_id": "g3-<folder>", "location": {"latitude", "longitude"}, "location_source", "time_of_report",
     "category", "evacuation_priority", "alertness_motor", "alertness_verbal", "alertness_ocular", "trauma_<region>"}
  casualty_id: only our label (no "_": the GUI splits <system>_<id> at the last one); no system / team / gate / challenge
  id (the transmitter / the GCS add them). category = from OUR evacuation priority (the GCS derives its evacuation
  field from it: priority 1/2 -> category 0 = urgent, 3 -> 3 = priority, 4 -> 2 = routine).
  Written first when the casualty's priority is known (an earlier one would make the GCS send ITS priority), then
  again only with MORE fields (a field never changes: one per field), so the GCS never sends a field twice. No
  location: not written (the GCS cannot match a challenge ID; it would hold it; 2026-11-06 the user: no report without
  a location - --fake-gps gives one). Its image (one, the priority's proof
  frame = the casualty at the start; else the first proof frame there is) goes first: the GCS sends the FIRST image
  of a casualty to the challenge server. Then add_gcs_images(): the casualty's trauma frames (the person crops the DGX gets:
  posture, obeyed, angle k) beside it as t<k>_<label>_<frame>.jpg - for the vision trauma ON THE GCS (2026-11-02,
  the user: the GCS combines our report with the trauma; not sent to the challenge server by the GCS, it keeps them).

Rules that matter for the poster (DTC 9.8.2.3): each field may be reported ONCE per casualty_id; reports cannot be
revised; an image (POST /api/casualty_image, multipart - not here) is needed for any points."""
import json
import os
import re
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ICD_DIR = HERE / "data" / "icd"                    # the NX's reports (2026-11-01): reports/, images/, index.json
NO_FRAME = HERE / "no_camera_frame.jpg"            # a report without a proof frame gets this picture (as IRIS did)
LOCATION_KEYS = ("latitude", "longitude")
ENDPOINT = "/api/assessment"
TEAM = os.environ.get("DTC_TEAM", "CordieCue")  # public default; override for a registered team
SYSTEM = os.environ.get("DTC_SYSTEM", "mark_1")    # the UxS name: <= 10 characters, letters / digits / _ (ICD 2) -
                                                   # the GCS GUI's name for this rover (UGV0 -> mark_1, 2026-11-02)

OCULAR = {"OPEN": 0, "CLOSED": 1, "NOT_TESTABLE": 2}
VERBAL = {"NORMAL": 0, "ABNORMAL": 1, "ABSENT": 2, "NOT_TESTABLE": 3}
MOTOR = {"NORMAL": 0, "ABNORMAL": 1, "ABSENT": 2, "NOT_TESTABLE": 3}
INJURY = {"Amputation": 0, "Open": 1, "Closed": 2, "Burn": 3}
PRIORITY = {1: "URGENT - rapid evacuation", 2: "URGENT - surgery within 24 h", 3: "PRIORITY - delayed treatment",
            4: "ROUTINE - low priority"}
REGION = {   # the triage LLM's (Head, TorsoFront, ...) and the DGX's (Torso-Front, ...) names -> the ICD type
    "head": "trauma_head", "torsofront": "trauma_torso_front", "torsoback": "trauma_torso_back",
    "armright": "trauma_arm_right", "armleft": "trauma_arm_left", "legright": "trauma_leg_right",
    "legleft": "trauma_leg_left",
}
VALUES = {"evacuation_priority": {1, 2, 3, 4}, "alertness_ocular": set(OCULAR.values()),
          "alertness_verbal": set(VERBAL.values()), "alertness_motor": set(MOTOR.values()),
          **{t: set(INJURY.values()) for t in REGION.values()}}


def norm(label):
    """A pipeline label -> the ICD's word: "NOT TESTABLE" / "NOT_TESTABLE" -> NOT_TESTABLE. The verbal model's
    "ABSENT/NOT TESTABLE" (nothing heard after the 2 prompts) is ABSENT: DTC Table 13, verbal ABSENT = "no
    vocalization after 2 speech prompts"; NOT TESTABLE is only for an injured mouth / jaw / throat."""
    s = str(label or "").strip().upper().replace(" ", "_")
    return "ABSENT" if s == "ABSENT/NOT_TESTABLE" else s


def region_type(region):
    """'TorsoFront' / 'Torso-Front' / 'torso_front' -> 'trauma_torso_front' (None: not a body region)"""
    return REGION.get(re.sub(r"[^a-z]", "", str(region).lower()))


def body(casualty_id, type_, value):
    """One POST /api/assessment request body (time_ago 0: filled in when it is sent)."""
    return {"casualty_id": int(casualty_id), "team": TEAM, "system": SYSTEM, "type": type_, "value": int(value),
            "time_ago": 0}


def packet(casualty_id, type_, value, assessed_at=None, source=""):
    """A body + when the assessment was made (wall clock; time_ago = send time - assessed_at) + where it came from."""
    return {"endpoint": ENDPOINT, "body": body(casualty_id, type_, value),
            "assessed_at": round(assessed_at if assessed_at is not None else time.time(), 3), "source": source}


def problems(b):
    """An ICD body -> what the Command Post would reject (422) - empty when it is valid."""
    out = [f"missing {k}" for k in ("casualty_id", "team", "system", "type", "value") if k not in b]
    cid = b.get("casualty_id")
    if not isinstance(cid, int) or not 0 <= cid <= 99:
        out.append(f"casualty_id {cid!r} not an int 0-99")
    if b.get("type") not in VALUES:
        out.append(f"type {b.get('type')!r} unknown")
    elif b.get("value") not in VALUES[b["type"]]:
        out.append(f"value {b.get('value')!r} not allowed for {b['type']}")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,10}", str(b.get("system", ""))):
        out.append(f"system {b.get('system')!r} must be 1-10 letters / digits / _")
    if not isinstance(b.get("time_ago", 0), int) or b.get("time_ago", 0) < 0:
        out.append("time_ago must be a non-negative int")
    if any(k in b for k in LOCATION_KEYS):          # the location: both or none
        lat, lon = b.get("latitude"), b.get("longitude")
        if not isinstance(lat, float) or not -90 <= lat <= 90:
            out.append(f"latitude {lat!r} not a float -90..90")
        if not isinstance(lon, float) or not -180 <= lon <= 180:
            out.append(f"longitude {lon!r} not a float -180..180")
        if "level" in b:
            out.append("level is not sent (not needed in Gate 3)")
    return out


def for_sending(p, now=None):
    """The body to POST now: time_ago = whole seconds since the assessment."""
    b = dict(p["body"])
    b["time_ago"] = max(0, int(round((now or time.time()) - p.get("assessed_at", now or time.time()))))
    return b


# ---- this run's reports, in RAM (the whole run; forgotten when it ends) -------------------------------------------
_mem = {}                                          # casualty_id -> {name: (the JSON text, made at)}
_img = {}                                          # (casualty_id, name) -> its proof image, JPEG bytes
_mem_lock = threading.Lock()
RUN = {"id": None, "started": None}                # this run: server.py / IRIS tell a restarted rover by its id
_started = {}                                      # casualty_id -> when its Stand-By began
_cas = {}                                          # casualty_id -> {"folder": its number on this NX, "location": {} | None}
GCS_DIR = Path(os.environ.get("TELEOPS_GCS_DIR", "/gcs"))   # humble.sh: ~/reports -> GCS_DIR/reports, ~/images -> images
GCS_PREFIX = "g3-"                                 # our label for the GCS: g3-<folder> (unique on this NX, no "_")
CATEGORY_OF_PRIORITY = {1: 0, 2: 0, 3: 3, 4: 2}    # ours (ICD 1-4) -> the category the GCS derives the same from
LOCATION_SOURCE = "rover_heading_2.5m"             # (never "fake" / "spoof": the GCS would give it a TEST id)
_gcs = {}                                          # casualty_id -> {"text": the last JSON written, "t": time_of_report}
skipped = []                                       # a 2nd report of a field, not made: (casualty_id, type, value, source)


def new_run():
    """A new run: a new id (its start + this process), nothing of an earlier run kept or served."""
    t = time.time()
    with _mem_lock:
        _mem.clear()
        _img.clear()
        _started.clear()
        _cas.clear()
        _gcs.clear()
        skipped.clear()
        RUN.update(id=time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{os.getpid()}", started=round(t, 3))


def clean_gcs():
    """The GCS outbox emptied COMPLETELY at the start of every run (2026-11-07, the user: "whenever the pipeline starts
    clear the reports and images folder on the NX, nothing should be in there"; until then only our g3-* files):
    EVERYTHING inside GCS_DIR/reports and GCS_DIR/images (= ~/reports, ~/images) - any team's files, hidden files and
    folders; the two folders themselves stay (the transmitter and the mounts use them). Symlinks are removed, never
    followed. Called ONCE at the start of a run (AudioController), never at its end (the transmitter may not have
    sent them yet). Our reports stay in ICD_DIR and the casualty folders (data/casualties). -> (files in reports/,
    entries in images/) removed; (0, 0) without the GCS folders."""
    import shutil
    counts = []
    for d in (GCS_DIR / "reports", GCS_DIR / "images"):
        n = 0
        if d.is_dir():
            for p in list(d.iterdir()):
                try:
                    if p.is_dir() and not p.is_symlink():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                    n += 1
                except OSError as e:
                    print(f"[report] !! the GCS outbox: {d.name}/{p.name} not removed ({e.strerror})", flush=True)
        counts.append(n)
    with _mem_lock:
        _gcs.clear()
    return counts[0], counts[1]


def forget():
    """The start or the end of a run: no report of another run is kept or served."""
    new_run()


def _next_folder():
    """1 + the highest numbered folder in ICD_DIR/reports (1: none yet)."""
    d = ICD_DIR / "reports"
    nums = [int(x.name) for x in d.iterdir() if x.is_dir() and x.name.isdigit()] if d.is_dir() else []
    return max(nums, default=0) + 1


def _index_add(folder, entry):
    """ICD_DIR/index.json: {"casualties": {"<folder>": entry}} (written whole, atomically)."""
    p = ICD_DIR / "index.json"
    try:
        idx = json.loads(p.read_text()) if p.is_file() else {}
    except ValueError:
        idx = {}
    idx.setdefault("casualties", {})[str(folder)] = entry
    tmp = p.with_name(f".index.json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(idx, indent=1) + "\n")
    os.replace(tmp, p)


def casualty_started(casualty_id, at=None, location=None):
    """A casualty's Stand-By began (Audio_Thread, as it gets its id): its folder on this NX (the next free number) and
    its location (location.now(): read when the pipeline was triggered; None: none). The same id again in this run
    (a 2nd Stand-By of that casualty) keeps its first folder, time and location. -> casualty_meta(casualty_id)."""
    if RUN["id"] is None:
        new_run()
    cid = int(casualty_id)
    with _mem_lock:
        t = _started.setdefault(cid, round(time.time() if at is None else at, 3))
        if cid not in _cas:
            folder = _next_folder()
            (ICD_DIR / "reports" / str(folder)).mkdir(parents=True, exist_ok=False)
            (ICD_DIR / "images" / str(folder)).mkdir(parents=True, exist_ok=True)
            _cas[cid] = {"folder": folder, "location": dict(location) if location else None}
            _index_add(folder, dict(run=RUN["id"], system=SYSTEM, team=TEAM, casualty_id=cid, started=t,
                                    location=_cas[cid]["location"]))
    return casualty_meta(cid)


_tf_lock = threading.Lock()


def save_trauma_frames(casualty_id, label, frames, sent):
    """The casualty's trauma frames, kept on the NX beside its reports (2026-11-04, the user) - sent to the DGX or not
    (verbal NORMAL: kept back, the answer is the trauma): ICD_DIR/images/<folder>/trauma/t<k>_<label>_<i>.jpg as the
    trauma task picked them (full camera frame or its crop, as given), + trauma/frames.json [{file, label, sent,
    wall, box}]. -> the number saved. Never raises (the reports never wait for it)."""
    try:
        import cv2
        c = _cas.get(int(casualty_id)) or {}
        if c.get("folder") is None or not frames:
            return 0
        d = ICD_DIR / "images" / str(c["folder"]) / "trauma"
        with _tf_lock:
            d.mkdir(parents=True, exist_ok=True)
            idx = d / "frames.json"
            rows = json.loads(idx.read_text()) if idx.is_file() else []
            k = 1 + len({r["label"] for r in rows})
            name = re.sub(r"[^A-Za-z0-9]+", "_", str(label)).strip("_").lower() or "frames"
            n = 0
            for i, f in enumerate(frames, 1):
                img = f.get("bgr")
                if img is None:
                    continue
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if not ok:
                    continue
                fn = f"t{k}_{name}_{i:02d}.jpg"
                (d / fn).write_bytes(buf.tobytes())
                box = f.get("box")
                rows.append(dict(file=fn, label=str(label), sent=bool(sent), wall=f.get("wall"),
                                 box=[float(v) for v in box] if box is not None else None))
                n += 1
            tmp = d / ".frames.json.tmp"
            tmp.write_text(json.dumps(rows, indent=1) + "\n")
            os.replace(tmp, idx)
        return n
    except Exception as e:
        print(f"[report] !! trauma frames not saved ({label}): {(str(e).strip().splitlines() or [type(e).__name__])[0][:80]}",
              flush=True)
        return 0


def set_location(casualty_id, location):
    """A location that came AFTER the casualty's start (2026-11-03: without MAVROS the Cube's reader starts ~6 s into
    a run, so a HOLD before that had none; Audio_Thread tries again while the rover is still at that HOLD). Set once
    and only where there is none: a casualty's location never changes. -> set now?"""
    if not location:
        return False
    with _mem_lock:
        c = _cas.get(int(casualty_id))
        if c is None or c.get("location"):
            return False
        c["location"] = dict(location)
    return True


def casualty_meta(casualty_id):
    """What the DGX needs to write its trauma reports exactly as these (they go with the frames, the run record):
    {folder, team, system} + the location's latitude / longitude when there is one."""
    c = _cas.get(int(casualty_id)) or {}
    return dict(folder=c.get("folder"), team=TEAM, system=SYSTEM,
                **{k: v for k, v in (c.get("location") or {}).items() if k in LOCATION_KEYS})   # (not its source)


def _save(folder, name, text, jpg):
    """One report + its image on disk, never over an existing file (one report per field) -> written or not."""
    path = ICD_DIR / "reports" / str(folder) / f"{name}.json"
    if path.exists():
        return False
    tmp = path.with_name(f".{name}.json.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)
    img = ICD_DIR / "images" / str(folder) / f"{name}.jpg"
    if not img.exists():
        if jpg:
            img.write_bytes(jpg)
        elif NO_FRAME.is_file():
            img.write_bytes(NO_FRAME.read_bytes())
    return True


def write_reports(casualty_id, packets, now=None, image=None):
    """The casualty's reports: each packet's body, exactly as the ICD has it, with time_ago = whole seconds from its
    observation (assessed_at) to now. ONE report per field: a field this casualty has already is not made again,
    whatever its value (-> `skipped`). Kept in RAM with its proof image (image(packet) -> JPEG bytes or None; the
    image is made first, so a report is never saved without the image it will have); written on disk at once in its
    casualty's folder (casualty_started; a casualty never started gets its folder now), with the casualty's location.
    -> [(name, body, problems)] made now."""
    from gate3_submission import ORDER
    now = time.time() if now is None else now
    cid = int(casualty_id)
    imgs = []
    for p in packets or []:
        jpg = None
        if image is not None:
            try:
                jpg = image(p)
            except Exception:
                jpg = None
        imgs.append(bytes(jpg) if jpg else None)
    made = []
    if RUN["id"] is None:
        new_run()
    if cid not in _cas:                            # (a report before its Stand-By was listed: its folder now)
        casualty_started(cid)
    loc = _cas[cid]["location"] or {}
    folder = _cas[cid]["folder"]
    with _mem_lock:
        mem = _mem.setdefault(cid, {})
        have = {json.loads(text)["type"] for text, _ in mem.values()}
        for p, jpg in zip(packets or [], imgs):
            b = for_sending(p, now)
            t = b["type"]
            if t in have:                              # Gate 3: one report per field - the first stays
                skipped.append((cid, t, b["value"], p.get("source", "")))
                continue
            order = ORDER.index(t) + 1 if t in ORDER else 99
            name = f"{order:02d}_{t}"
            body = {k: b[k] for k in ("casualty_id", "team", "system", "type", "value", "time_ago")}
            body.update({k: loc[k] for k in LOCATION_KEYS if k in loc})
            text = json.dumps(body, indent=4) + "\n"
            mem[name] = (text, now)
            if jpg:
                _img[(cid, name)] = jpg
            have.add(t)
            bad = problems(body)
            try:
                if not _save(folder, name, text, jpg):
                    bad = bad + [f"reports/{folder}/{name}.json exists already - not written again"]
            except OSError as e:
                bad = bad + [f"not written on disk ({e.strerror or e})"]
            made.append((name, body, bad))
    return made


def _replace(dst, data, tmp_dir):
    """Atomic: the temp file is in tmp_dir (the same mount; never where the transmitter reads), then os.replace."""
    tmp = tmp_dir / f".{dst.name}.tmp{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def write_gcs(casualty_id):
    """The casualty's ONE report for the GCS GUI (its transmitter sends it): written once its priority is known, then
    again only when it has more fields. -> (state, text): ("written" | "updated", its label + fields) ·
    ("wait", why) · ("same", label) · ("error", why: not written)."""
    cid = int(casualty_id)
    with _mem_lock:
        c = dict(_cas.get(cid) or {})
        fields, first = {}, None
        for text, made in (_mem.get(cid) or {}).values():
            b = json.loads(text)
            fields[b["type"]] = b["value"]
            at = made - int(b.get("time_ago") or 0)
            first = at if first is None else min(first, at)
        img = None
        for name in sorted(_mem.get(cid) or {}, key=lambda n: (not n.endswith("evacuation_priority"), n)):
            if _img.get((cid, name)):
                img = _img[(cid, name)]
                break
        prev = dict(_gcs.get(cid) or {})
    if not c:
        return "wait", "no casualty"
    if "evacuation_priority" not in fields:
        return "wait", "the priority is not known yet"
    label = f"{GCS_PREFIX}{c['folder']}"
    loc = c.get("location")
    if not loc:
        if prev.get("why") != "no location":
            with _mem_lock:
                _gcs.setdefault(cid, {})["why"] = "no location"
            return "error", f"casualty {label} has no location (the GCS finds the challenge casualty ID from it)"
        return "wait", "no location"
    rep, imgs = GCS_DIR / "reports", GCS_DIR / "images"
    if not (rep.is_dir() and imgs.is_dir()):
        if prev.get("why") != "no dir":
            with _mem_lock:
                _gcs.setdefault(cid, {})["why"] = "no dir"
            return "error", f"the GCS folders are not there ({GCS_DIR}/reports, /images: humble.sh mounts them)"
        return "wait", "no GCS folders"
    t = prev.get("t") or round(first if first is not None else time.time(), 3)
    prio = int(fields["evacuation_priority"])
    report = {"casualty_id": label,
              "location": {"latitude": float(loc["latitude"]), "longitude": float(loc["longitude"])},
              "location_source": loc.get("source") or LOCATION_SOURCE,   # fake_gps: --fake-gps (2026-11-06)
              "time_of_report": t,
              "category": CATEGORY_OF_PRIORITY[prio], "evacuation_priority": prio}
    for k in ("alertness_motor", "alertness_verbal", "alertness_ocular"):
        if k in fields:
            report[k] = int(fields[k])
    for k in sorted(fields):
        if k.startswith("trauma_"):
            report[k] = int(fields[k])
    text = json.dumps(report, indent=1) + "\n"
    if text == prev.get("text"):
        return "same", label
    if img and not prev.get("img"):                       # the image first (one; sent once by its name)
        d = imgs / label
        d.mkdir(exist_ok=True)
        _replace(d / f"{label}.jpg", bytes(img), imgs)    # (temp in images/ itself: the transmitter reads only subfolders)
    _replace(rep / f"{label}.json", text.encode(), rep)   # (temp ".<name>.tmp<pid>": not *.json)
    with _mem_lock:
        _gcs[cid] = {"text": text, "t": t, "img": bool(img) or prev.get("img", False)}
    names = [k.replace("alertness_", "").replace("evacuation_", "").replace("_", " ") for k in report
             if k.startswith(("alertness_", "trauma_")) or k == "evacuation_priority"]
    return ("updated" if prev.get("text") else "written"), (f"{label} ({', '.join(names)})"
                                                            + ("" if img or prev.get("img") else ", no image")
                                                            + (", FAKE LOCATION" if loc.get("source") else ""))


def add_gcs_images(casualty_id, items):
    """The casualty's trauma frames -> ~/images/<label>/ beside its report's image, each once:
    items = [(k, label, path)] (k: the segment's number, label: posture | obeyed | angle k). Only after its report
    was written (its own image must be the casualty's FIRST, the one the GCS sends to the challenge server). -> how many now."""
    cid = int(casualty_id)
    with _mem_lock:
        g = _gcs.get(cid) or {}
        c = _cas.get(cid) or {}
        if not g.get("text") or not c:
            return 0
        done = g.setdefault("frames", set())
    label = f"{GCS_PREFIX}{c['folder']}"
    imgs = GCS_DIR / "images"
    d = imgs / label
    n = 0
    for k, what, path in items:
        p = Path(path)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"t{int(k)}_{what}_{p.name}")[:64]
        if name in done or not p.is_file():
            continue
        d.mkdir(exist_ok=True)
        _replace(d / name, p.read_bytes(), imgs)
        with _mem_lock:
            done.add(name)
        n += 1
    return n


def reported(casualty_id, type_):
    """Has this casualty a report of this field already?"""
    with _mem_lock:
        return any(json.loads(text)["type"] == type_ for text, _ in _mem.get(int(casualty_id), {}).values())


# ---- the reports on the network: server.py and IRIS on the DGX pull them -------------------------------------------
REPORTS_PORT = 9865                                # the default (it does not change; --server-port overrides it)
_served = {}
_fetched = set()                                   # (casualty_id, name): its JSON was taken (IRIS / server.py)
SERVE = {"port": REPORTS_PORT}                     # this run's (Audio_Thread: --server-port)


def listing():
    """GET /reports: this run, every casualty started so far ("casualties": IRIS gives each its global id as it
    starts) and every report so far (sending order within a casualty)."""
    with _mem_lock:
        rows = [dict(casualty_id=cid, casualty=f"casualty_{cid}", file=f"{name}.json",
                     path=f"/reports/casualty_{cid}/{name}.json",
                     image=f"/reports/casualty_{cid}/{name}.jpg" if (cid, name) in _img else None,
                     made=at, mtime=at, size=len(text.encode()))
                for cid in sorted(_mem) for name, (text, at) in sorted(_mem[cid].items())]
        run = dict(RUN)
        started = [dict(casualty_id=cid, started=t) for cid, t in sorted(_started.items(), key=lambda kv: kv[1])]
    return {"rover": dict(system=SYSTEM, team=TEAM, run=run["id"], started=run["started"]), "casualties": started,
            "reports": rows}


def serve_reports():
    """This run's reports on the network, read-only, from RAM, on SERVE["port"] (9865; --server-port), all
    interfaces (the DGX pulls them), once per process:
        GET /reports                              -> {"rover": {system, team, run, started},
                                                      "reports": [{casualty_id, file, path, image, made, size}]}
        GET /reports/casualty_<id>/<name>.json    -> the report, exactly as made
        GET /reports/casualty_<id>/<name>.jpg     -> its proof image (404: none)
    Port in use (another pipeline): a warning; the reports are made all the same. -> the URL or None."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(SERVE["port"])
    if port in _served:
        return _served[port]
    if RUN["id"] is None:
        new_run()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                  # quiet: the pipeline's console is for its own lines
            pass

        def _send(self, code, data, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/reports":
                return self._send(200, json.dumps(listing()).encode())
            m = re.fullmatch(r"/reports/casualty_(\d+)/([A-Za-z0-9_]+)\.(json|jpg)", path)
            got = None
            if m:
                cid, name = int(m.group(1)), m.group(2)
                with _mem_lock:
                    got = (_mem.get(cid, {}).get(name) or (None,))[0] if m.group(3) == "json" else _img.get((cid, name))
                    if got is not None and m.group(3) == "json":
                        _fetched.add((cid, name))
            if got is None:
                return self._send(404, b'"not found"')
            if m.group(3) == "json":
                return self._send(200, got.encode())
            return self._send(200, got, "image/jpeg")

    try:
        srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as e:
        print(f"[report] !! the reports are not served: port {port} is taken ({e.strerror})", flush=True)
        return None
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="reports-http", daemon=True).start()
    _served[port] = url = f"http://127.0.0.1:{port}/reports"   # (this machine's; its LAN address is never guessed)
    try:                                           # the model server (--load): the run's end frees the port and
        import warm_cache                          # forgets its reports
        warm_cache.track(srv, lambda h: (h.shutdown(), h.server_close(), _served.clear(), forget()))
    except Exception:
        pass
    print(f"[report] ICD reports on port {port}  ·  server.py on the DGX shows them", flush=True)
    return url


def untaken():
    """The reports made but not taken by any client yet (IRIS / server.py on the DGX): [(casualty_id, name)]."""
    with _mem_lock:
        return [(cid, name) for cid in sorted(_mem) for name in sorted(_mem[cid]) if (cid, name) not in _fetched]


def wait_taken(seconds):
    """At a run's end (2026-10-31, the user): the reports live only in this RAM, so the ones nobody has taken yet are
    served up to `seconds` more (Ctrl-C: at once). Not served (no port): nothing waits. -> the number never taken."""
    if not _served or not untaken():
        return 0
    end = time.time() + seconds
    try:
        while untaken() and time.time() < end:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    return len(untaken())


def merge(*lists):
    """Packets from several sources (the rover's, the DGX's) -> one list, as the Command Post takes them: each field
    ONCE (the first) - Gate 3 takes no second report of a field."""
    seen, out = set(), []
    for p in (p for lst in lists for p in (lst or [])):
        t = p["body"]["type"]
        if t not in seen:
            seen.add(t)
            out.append(p)
    return out


# ---- the Report / Priority console colours: [[colour:text]] markup, painted by colorize.py (plain without colours)
COLOR = {   # a field's value -> its colour: red = urgent / bad, yellow = degraded, blue = normal / routine
    "evacuation_priority": {1: "red", 2: "red", 3: "yellow", 4: "blue"},
    "alertness_ocular": {0: "blue", 1: "red", 2: "grey"},
    "alertness_verbal": {0: "blue", 1: "yellow", 2: "red", 3: "grey"},
    "alertness_motor": {0: "blue", 1: "yellow", 2: "red", 3: "grey"},
    "trauma": {0: "red", 1: "orange", 2: "yellow", 3: "magenta"},
}


def mark(color, text):
    return f"[[{color}:{text}]]" if color else str(text)


def colored(type_, value, text):
    """text in the colour of (type, value): trauma_* share one palette."""
    pal = COLOR["trauma"] if str(type_).startswith("trauma_") else COLOR.get(type_, {})
    return mark(pal.get(value), text)
