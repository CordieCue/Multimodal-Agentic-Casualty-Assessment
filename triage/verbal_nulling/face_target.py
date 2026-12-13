#!/usr/bin/env python3
"""The casualty's face, from the camera alone, as the pipeline's target.

    camera frame (upright; 1920 x 1080 since the 2026-10-24 mount, 1080 x 1920 before)
      -> YOLO11m-pose: the people in it; the casualty is the one nearest the camera and near the
         picture's centre: score = 2 x box bottom + box width - distance from the centre (see
         rank_people).  The box bottom (where the feet are) says how near a person is whatever their
         posture; box height does not (a casualty sitting on the ground is short, a bystander standing
         behind is tall), which is why height is not used
      -> the face pixel: the mean of the nose, eyes and ears the model is sure of
         (none seen: the middle of the shoulders, flagged)
      -> a ray through the camera's intrinsics; the lens sits at the array's centre, so the
         ray is the array's too, and no range is needed: the target is TARGET_DIST m along it
      -> (x, y, z) m in the array's axes (x right, y up, z forward): azimuth, elevation

    .venv/bin/python face_target.py                              # one frame from the FCB camera
    .venv/bin/python face_target.py --image frame.jpg            # an upright frame
    .venv/bin/python face_target.py --image raw.jpg --rotate cw90   # a raw 1920 x 1080 camera frame
    .venv/bin/python face_target.py --out DIR                    # + frame.jpg, face.jpg (marked), face.json
    .venv/bin/python audioPipe.py --locate --sec 10 --ignore 2   # the pipeline: locate, record, steer

The intrinsics are the FCB's at 1x zoom (the LiDAR-camera calibration of 2026-10-21); a
zoomed camera gives wrong angles without saying so.  Since the new array mount (2026-10-24) the
camera is upright: the raw V4L2 frame is the upright picture (CAMERA_ROTATE, UPRIGHT = "none"; the
smoke run that day put the face at -5.7/+2.3 deg and the voice at -8.2/-1.5 deg).  Before, it was
mounted turned 90 deg and the raw frame turned clockwise was upright ("cw90", checked live on
2026-10-22).  The camera and the array must agree on left and right: a one-talker take at a
known side says so.
"""

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "pretrained_models" / "yolo11m-pose.pt"   # teleops' motor model
TELEOPS_WEIGHTS = Path("~/teleops/triage/pose_eval/weights/yolo11m-pose.pt").expanduser()
CAMERA = "/dev/video0"          # the FCB board over V4L2 (UYVY 1920 x 1080); ONE program on it at a time
CAMERA_SIZE = (1920, 1080)      # the raw frame, sideways: the FCB is mounted turned 90 deg
CAMERA_ROTATE = "cw90"          # (2026-10-31: mounted sideways again -> "cw90", like before 10-24; "none" 10-24..10-31)
                                # raw V4L2 frame -> the upright picture. Since the new array mount (2026-10-24) the camera
                                # is upright: its raw 1920 x 1080 frame IS the upright picture. Before: "cw90" (mounted
                                # turned 90 deg, a 1080 x 1920 portrait picture)
UPRIGHT = "cw90"                # (2026-10-31: "cw90" again; teleops sets TELEOPS_UPRIGHT to its camera's actual turn)
                                # the upright picture IS the intrinsics' raw frame turned this way (fixed by the mount;
                                # "cw90" before 2026-10-24)
CAMERA_WARMUP = 6               # frames dropped before the one used (the exposure settles)
ROS_CONTAINER = "fcb_jazzy"     # the ROS camera driver's container: it holds /dev/video0 whenever it runs
STOP_ROS_DRIVER = True          # stop it before opening the camera (podman is passwordless for rover1); False = use its topic
ROS_TOPIC = "/fcb_driver/image_raw/compressed"
ROS_FRAME = HERE / ".ros_frame.jpg"      # where ros_grab.py (run inside the container) leaves the frame
ROS_SETUP = "source /opt/ros/jazzy/setup.bash && source /opt/fcb_ws/install/setup.bash"
RAW_W, RAW_H = 1920, 1080       # the intrinsics' frame
FX, FY, CX, CY = 1790.8068, 1788.0803, 936.3481, 503.4954   # ~/teleops/lidar_xyz/EXTRINSICS.yaml, 1x zoom
DISTORTION = (0.015052, -0.023393, -0.001567, -0.001637, 0.0)   # k1 k2 p1 p2 k3
TARGET_DIST = 2.0               # m along the ray; the range hardly matters to the steering beyond 1 m
FACE_KPS = {0: "nose", 1: "left_eye", 2: "right_eye", 3: "left_ear", 4: "right_ear"}   # COCO-17
SHOULDER_KPS = (5, 6)
KP_CONF = 0.5                   # a keypoint counts from this confidence
PRESENCE_KPS = 10               # a person = a box with at least this many keypoints at KP_CONF
DET_CONF, IMGSZ, MAX_SIDE = 0.25, 640, 1280
ROTATE_CODES = {"none": None, "cw90": 0, "ccw90": 2, "180": 1}   # cv2.ROTATE_*


def upright():
    """This run's UPRIGHT: teleops' --cw90 sets TELEOPS_UPRIGHT (its camera frames turned 90 deg cw), else UPRIGHT."""
    import os
    return os.environ.get("TELEOPS_UPRIGHT") or UPRIGHT
BOTTOM_WEIGHT = 2.0             # the casualty score: BOTTOM_WEIGHT * box bottom (share of the frame height: lower in
WIDTH_WEIGHT = 1.0              # the picture = nearer, whatever the posture) + WIDTH_WEIGHT * box width (share of the
                                # frame width) - distance of the face from the centre (share of the half-diagonal).
                                # Box height is NOT used: a casualty sitting or lying near the camera has a short box,
                                # a bystander standing further back a tall one (rover frames 193523, 194055).
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


# -- the frame ---------------------------------------------------------------------------

def ros_running():
    import subprocess
    try:
        out = subprocess.run(["sudo", "-n", "podman", "ps", "--format", "{{.Names}}"], capture_output=True,
                             text=True, timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return False
    return ROS_CONTAINER in out


def stop_ros_driver(wait_s=8.0):
    """Stop the ROS camera driver's container so the camera is free; True when it is stopped (or was not running)."""
    import subprocess
    if not ros_running():
        return True
    print(f"==> camera: stopping the ROS camera driver ({ROS_CONTAINER}) to free {CAMERA}", flush=True)
    try:
        subprocess.run(["sudo", "-n", "podman", "stop", "-t", "5", ROS_CONTAINER], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    t0 = time.time()
    while time.time() - t0 < wait_s and ros_running():
        time.sleep(0.5)
    time.sleep(1.0)                                                     # the device node settles
    return not ros_running()


def ros_frame():
    """One raw JPEG frame from the ROS camera driver's topic, through its container."""
    import subprocess
    ROS_FRAME.unlink(missing_ok=True)
    cmd = ["sudo", "-n", "podman", "exec", ROS_CONTAINER, "bash", "-c",
           f"{ROS_SETUP} && python3 {HERE / 'ros_grab.py'} {ROS_FRAME} {ROS_TOPIC}"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or not ROS_FRAME.exists():
        raise RuntimeError(f"no frame from {ROS_CONTAINER}'s {ROS_TOPIC}: {(r.stderr or r.stdout).strip()[-200:]}")
    return ROS_FRAME


def grab_frame(source="camera", rotate=None):
    """One BGR frame (H, W, 3), upright.  source: "camera" or /dev/videoN (the FCB over V4L2; when the
    ROS driver holds it, its topic through the container instead), "ros" (that topic directly), an
    image path, or an http URL of a JPEG.  rotate turns it first; default CAMERA_ROTATE for the camera
    and the topic (both give the raw sideways frame), none else."""
    import cv2
    camera = source in (None, "", "camera") or str(source).startswith("/dev/video")
    if source == "ros":
        bgr = cv2.imread(str(ros_frame()))
        if bgr is None:
            raise RuntimeError("the frame from the ROS topic is not a readable image")
        camera = True                                                   # a raw frame, like the camera's
    elif camera:
        dev = CAMERA if source in (None, "", "camera") else str(source)
        if STOP_ROS_DRIVER and ros_running():
            stop_ros_driver()
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            if ros_running():                                           # still up (could not be stopped): use its frames
                return grab_frame("ros", rotate)
            raise RuntimeError(f"cannot open the camera {dev} (held by teleops? fuser -v {dev})")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            bgr = None
            for _ in range(CAMERA_WARMUP + 1):
                ok, frame = cap.read()
                if ok and frame is not None:
                    bgr = frame
            if bgr is None:
                raise RuntimeError(f"the camera {dev} gives no frames")
        finally:
            cap.release()
    elif str(source).startswith(("http://", "https://")):
        with urllib.request.urlopen(str(source), timeout=5) as r:
            bgr = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"{source} did not give an image")
    else:
        bgr = cv2.imread(str(Path(source).expanduser()))
        if bgr is None:
            raise RuntimeError(f"cannot read the image {source}")
    rotate = (CAMERA_ROTATE if camera else "none") if rotate is None else rotate
    if rotate not in ROTATE_CODES:
        raise ValueError(f"rotate {rotate!r}: one of {', '.join(ROTATE_CODES)}")
    code = ROTATE_CODES[rotate]
    return bgr if code is None else cv2.rotate(bgr, code)


# -- pixel -> direction -------------------------------------------------------------------

def ray(u, v, frame_wh, rotate=None):
    """A pixel of the upright frame (w x h, any scale) -> a unit vector in the array's axes.

    The pixel goes back to the intrinsics' raw 1920 x 1080 frame (the upright picture is
    that frame turned by ``rotate``, UPRIGHT for every upright picture whatever its source),
    is undistorted to the sensor's normalised axes (x along the raw image's rows, y along its
    columns, z forward), and those axes are turned into the upright picture's (x right,
    y down) and then the array's (x right, y up).
    """
    import cv2
    rotate = upright() if rotate is None else rotate
    w, h = frame_wh
    raw_wh = (RAW_H, RAW_W) if rotate in ("cw90", "ccw90") else (RAW_W, RAW_H)
    u, v = u * raw_wh[0] / w, v * raw_wh[1] / h                     # to the intrinsics' scale
    if rotate == "cw90":
        ur, vr = v, RAW_H - 1 - u
    elif rotate == "ccw90":
        ur, vr = RAW_W - 1 - v, u
    elif rotate == "180":
        ur, vr = RAW_W - 1 - u, RAW_H - 1 - v
    else:
        ur, vr = u, v
    K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
    n = cv2.undistortPoints(np.array([[[ur, vr]]], float), K, np.array(DISTORTION)).reshape(2)
    xs, ys = float(n[0]), float(n[1])                               # the sensor's optical axes
    x_right, y_down = {"cw90": (-ys, xs), "ccw90": (ys, -xs), "180": (-xs, -ys), "none": (xs, ys)}[rotate]
    d = np.array([x_right, -y_down, 1.0])
    return d / np.linalg.norm(d)


def direction_of(unit):
    """Azimuth and elevation (deg) of a unit vector in the array's axes."""
    x, y, z = (float(c) for c in unit)
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))


# -- the person and the face ----------------------------------------------------------------

class FaceFinder:
    """YOLO11m-pose on an upright frame -> the people in it, nearest the frame's centre first."""

    def __init__(self, weights=WEIGHTS, device=None):
        from ultralytics import YOLO
        import torch
        weights = Path(weights).expanduser()
        if not weights.exists() and TELEOPS_WEIGHTS.exists():
            weights = TELEOPS_WEIGHTS
        self.weights = str(weights)
        self.model = YOLO(self.weights, task="pose")
        self.device = (0 if torch.cuda.is_available() else "cpu") if device is None else device

    def __call__(self, bgr):
        """(H, W, 3) BGR -> [{box, conf, n_keypoints, keypoints, centre_dist, face_px, face_from, face_keypoints}]"""
        import cv2
        h, w = bgr.shape[:2]
        s = min(1.0, MAX_SIDE / max(h, w))
        img = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        r = self.model.predict(img, classes=[0], conf=DET_CONF, imgsz=IMGSZ, device=self.device,
                               verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        boxes = r.boxes.xyxy.cpu().numpy() / s
        confs = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((len(boxes), 17, 3))
        people = []
        for b, c, k in zip(boxes, confs, kps):
            k = k.copy()
            k[:, :2] /= s
            face = face_of(k)
            px, py = face["face_px"] or ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)   # the face, else the box centre
            person = dict(box=[round(float(v), 1) for v in b], conf=round(float(c), 3),
                          n_keypoints=int((k[:, 2] >= KP_CONF).sum()),
                          keypoints=[[round(float(x), 1), round(float(y), 1), round(float(p), 3)]
                                     for x, y, p in k],
                          centre_dist=centre_distance(px, py, w, h),
                          bottom=round(float(b[3] / h), 3), width=round(float((b[2] - b[0]) / w), 3), **face)
            person["score"] = casualty_score(person)
            people.append(person)
        return rank_people(people)


def centre_distance(px, py, w, h):
    """How far a pixel is from the picture's centre, as a share of the half-diagonal (0 = dead centre, 1 = a corner)."""
    return round(float(math.hypot((px - w / 2) / (w / 2), (py - h / 2) / (h / 2)) / math.sqrt(2)), 3)


def casualty_score(p):
    """Nearer the camera (feet lower in the picture, wider box) and nearer the picture's centre
    scores higher: BOTTOM_WEIGHT * box bottom + WIDTH_WEIGHT * box width - centre distance."""
    return round(BOTTOM_WEIGHT * p["bottom"] + WIDTH_WEIGHT * p["width"] - p["centre_dist"], 3)


def rank_people(people):
    """The casualty first, by casualty_score: the rover stops close to and in front of the casualty,
    so they are the person whose feet are lowest in the picture and who sits near its centre; a
    bystander standing behind, even if better centred, has their feet higher up.  Posture, keypoint
    count and confidence do not rank."""
    return sorted(people, key=lambda p: -p["score"])


def face_of(kps):
    """The face pixel of one person: the mean of the face keypoints seen at KP_CONF; none seen:
    the middle of the shoulders (the head sits on it), flagged."""
    seen = [i for i in FACE_KPS if kps[i, 2] >= KP_CONF]
    if seen:
        u, v = kps[seen, :2].mean(axis=0)
        return dict(face_px=[round(float(u), 1), round(float(v), 1)], face_from="keypoints",
                    face_keypoints=[FACE_KPS[i] for i in seen])
    sh = [i for i in SHOULDER_KPS if kps[i, 2] >= KP_CONF]
    if sh:
        u, v = kps[sh, :2].mean(axis=0)
        return dict(face_px=[round(float(u), 1), round(float(v), 1)], face_from="shoulders", face_keypoints=[])
    return dict(face_px=None, face_from="none", face_keypoints=[])


# -- the answer ---------------------------------------------------------------------------

def locate(source="camera", rotate=None, out=None, finder=None, weights=WEIGHTS):
    """The casualty's face as the pipeline's target, from one frame of ``source``.

    Returns a dict: ok; target [x, y, z] m (TARGET_DIST along the face's ray; None when not
    ok), azimuth_deg, elevation_deg; frame [w, h], pixel [u, v], face_from, face_keypoints;
    person (box, conf, n_keypoints, centre_dist, keypoints); people (how many); reason when
    not ok.  With out: frame.jpg (bare), face.jpg (marked) and face.json are written there.
    """
    t0 = time.time()
    res = dict(ok=False, source=str(source), target=None)
    try:
        bgr = grab_frame(source, rotate)
        if source != "ros" and ROS_FRAME.exists() and ROS_FRAME.stat().st_mtime > t0:
            res["source"] = f"ros topic {ROS_TOPIC} ({ROS_CONTAINER} holds the camera)"
    except (RuntimeError, OSError, ValueError, __import__('subprocess').SubprocessError) as e:
        res["reason"] = str(e)
        return _finish(res, out, None, [], t0)
    h, w = bgr.shape[:2]
    res["frame"] = [w, h]
    people = (finder or FaceFinder(weights))(bgr)
    res["people"] = len(people)
    person = next((p for p in people if p["face_px"]), None)        # nearest the centre with a face or shoulders
    res["others"] = [{"box": p["box"], "centre_dist": p["centre_dist"], "bottom": p["bottom"], "width": p["width"],
                      "score": p["score"], "conf": p["conf"]} for p in people if p is not person]
    if person is None:
        res["reason"] = "no person in the frame" if not people else f"{len(people)} box(es), no face or shoulders seen"
        return _finish(res, out, bgr, people, t0)
    res["person"] = {k: person[k] for k in ("box", "conf", "n_keypoints", "centre_dist", "bottom", "width", "score", "keypoints")}
    res.update(pixel=person["face_px"], face_from=person["face_from"], face_keypoints=person["face_keypoints"])
    unit = ray(*person["face_px"], (w, h))                          # the frame handed to the model is upright
    az, el = direction_of(unit)
    res.update(ok=True, target=[round(float(c * TARGET_DIST), 3) for c in unit],
               azimuth_deg=round(az, 1), elevation_deg=round(el, 1))
    return _finish(res, out, bgr, people, t0)


def describe(res):
    if not res["ok"]:
        return f"no target from the camera: {res.get('reason')}"
    x, y, z = res["target"]
    u, v = res["pixel"]
    w, h = res["frame"]
    how = ", ".join(res["face_keypoints"]) if res["face_from"] == "keypoints" else "no face seen: the shoulders"
    pr = res["person"]
    others = "; ".join(f"bottom {o['bottom']:.2f} width {o['width']:.2f} centre {o['centre_dist']:.2f} score {o['score']:+.2f}"
                       for o in res.get("others", []))
    return (f"casualty face at pixel ({u:.0f}, {v:.0f}) of {w}x{h} ({how}) -> azimuth {res['azimuth_deg']:+.1f} deg, "
            f"elevation {res['elevation_deg']:+.1f} deg; target ({x:+.2f}, {y:+.2f}, {z:+.2f}) m at {TARGET_DIST:g} m "
            f"[{res['people']} person(s); chosen: bottom {pr['bottom']:.2f} width {pr['width']:.2f} centre {pr['centre_dist']:.2f} "
            f"score {pr['score']:+.2f}"
            + (f"; others: {others}" if others else "") + "]")


def annotate(bgr, people, res, scale=0.5):
    """The frame at half size: every person's box and pose, the chosen one in green, the face pixel
    marked with a cross and a circle, and the answer written along the bottom."""
    import cv2
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    chosen = res.get("person", {}).get("box")
    for p in people:
        x1, y1, x2, y2 = (int(v * scale) for v in p["box"])
        col = (0, 255, 0) if p["box"] == chosen else (0, 200, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        tag = "CASUALTY" if p["box"] == chosen else "other"
        cv2.putText(img, f"{tag}  bottom {p['bottom']:.2f} width {p['width']:.2f} centre {p['centre_dist']:.2f} score {p['score']:+.2f}",
                    (x1 + 3, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        k = p["keypoints"]
        for a, b in SKELETON:
            if k[a][2] >= KP_CONF and k[b][2] >= KP_CONF:
                cv2.line(img, (int(k[a][0] * scale), int(k[a][1] * scale)),
                         (int(k[b][0] * scale), int(k[b][1] * scale)), col, 1, cv2.LINE_AA)
        for i, (x, y, c) in enumerate(k):
            if c >= KP_CONF:
                cv2.circle(img, (int(x * scale), int(y * scale)), 4 if i in FACE_KPS else 2,
                           (255, 255, 0) if i in FACE_KPS else (255, 255, 255), -1)
    if chosen and res.get("pixel"):
        u, v = (int(c * scale) for c in res["pixel"])
        cv2.circle(img, (u, v), 14, (0, 0, 255), 2)
        cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.putText(img, f"FACE az {res['azimuth_deg']:+.1f} el {res['elevation_deg']:+.1f}", (u + 18, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    words, lines = describe(res).split(), [""]
    for word in words:
        if len(lines[-1]) + len(word) + 1 > 64:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    for k, line in enumerate(lines):
            cv2.putText(img, line, (6, img.shape[0] - 8 - 16 * (len(lines) - 1 - k)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    h, w = img.shape[:2]
    cv2.drawMarker(img, (w // 2, h // 2), (200, 200, 200), cv2.MARKER_TILTED_CROSS, 16, 1)   # the picture's centre
    return img


def _finish(res, out, bgr, people, t0):
    res["time_s"] = round(time.time() - t0, 2)
    if out:
        out = Path(out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "face.json").write_text(json.dumps(res, indent=1) + "\n")
        if bgr is not None:
            import cv2
            cv2.imwrite(str(out / "frame.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(out / "face.jpg"), annotate(bgr, people, res), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return res


def selftest():
    """The LiDAR service's own answers on 2026-10-22 (bag lidarcam60-233555) as a check of ray():
    face pixel (543.3, 931.6) -> array (-0.047, 0.007, 2.637); torso (546, 1193) -> (-0.045, -0.375, 2.671)."""
    for (u, v), arr in (((543.3, 931.6), (-0.047, 0.007, 2.637)), ((546.0, 1193.0), (-0.045, -0.375, 2.671))):
        az, el = direction_of(ray(u, v, (1080, 1920), rotate="cw90"))     # the old mount's portrait frames
        want = direction_of(np.array(arr) / np.linalg.norm(arr))
        print(f"pixel ({u:.0f}, {v:.0f}): ray says az {az:+.2f} el {el:+.2f}; the LiDAR service said az {want[0]:+.2f} el {want[1]:+.2f}")
        assert abs(az - want[0]) < 0.3 and abs(el - want[1]) < 0.3, "ray() disagrees with the calibrated service"
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=None, metavar="FILE_OR_URL", help="an image or URL instead of the camera (upright)")
    ap.add_argument("--ros", action="store_true", help=f"the frame from {ROS_CONTAINER}'s {ROS_TOPIC} (automatic when it holds the camera)")
    ap.add_argument("--camera", default=CAMERA)
    ap.add_argument("--rotate", default=None, choices=list(ROTATE_CODES), help="turn the frame first (default: CAMERA_ROTATE for the camera, none for an image)")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--out", default=None, help="write frame.jpg, face.jpg and face.json here")
    ap.add_argument("--selftest", action="store_true", help="check ray() against the LiDAR service's calibrated answers")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    res = locate("ros" if a.ros else (a.image or a.camera), a.rotate, a.out, weights=a.weights)
    print(describe(res))
    brief = {k: v for k, v in res.items() if k != "person"}
    if "person" in res:
        brief["person"] = {k: v for k, v in res["person"].items() if k != "keypoints"}
    print(json.dumps(brief, indent=1))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
