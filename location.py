"""The casualty's location for the ICD reports (teleops 2026-11-01, the user): the point AHEAD_M (2.5 m) in front of
the rover along the Pixhawk's heading, from MAVROS, read when the pipeline is triggered (the HOLD that starts a
casualty; its angle 2 keeps it).

    /mavros/global_position/global       sensor_msgs/NavSatFix   the rover's GPS position (WGS84)
    /mavros/global_position/compass_hdg  std_msgs/Float64        its heading, degrees from north, clockwise

MAVROS on the other DDS network: mavros_bridge.py forwards both, on demand (while this subscribes), at most 5 Hz.
The reports get latitude / longitude (decimal degrees; no level - not needed in Gate 3, the user 2026-11-01).
No position, no fix, no heading, or one older than MAX_AGE_S: no location - the reports have none, and the
console says why.

NO MAVROS (2026-11-03, the user: "dont start the autonomy stack, take the location just like gate 2 is doing"): the
pose comes straight from the Cube's MAVLink (mavlink_pose.py, a copy of Gate 2's reader, in a child process) with
Gate 2's rule: a 3D GPS fix, and the position, the heading (ATTITUDE yaw) and the GPS status each at most
CUBE_MAX_AGE_S old. The reader starts only once the pipeline has seen no /mavros/state for MAVROS_WAIT_S
(checks.mavros_up, the same test as the DUMMY flags) and stops the moment MAVROS is up: two readers on the
Cube's one serial port garble each other. It stops with the run (detach(), or the run's ROS context going down).

THE FLAG LIGHTS (2026-11-05, the user): lights(n) sets the Cube's LEDF_COLOR through the same reader (one program on
the Cube's port): 2 moving, 1 recording (the casualty's HOLD -> its last recording), 3 until the report, then 2
(1 and 2 swapped 2026-11-06, the user). Never raises, never waits; a colour asked before the reader runs is sent
when it starts. 2 (moving) at every run's start and
before the reader stops. MAVROS up: the lights stay as they are (MAVROS has the port)."""
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

GPS_TOPIC = "/mavros/global_position/global"
HEADING_TOPIC = "/mavros/global_position/compass_hdg"
AHEAD_M = 2.5                   # the casualty: this far in front of the rover, along its heading (2026-11-02:
                                # 2.5 m, as the GCS GUI's side asked; it matches the challenge casualty point within 2 m)
MAX_AGE_S = 5.0                 # a position / heading older than this is not used
EARTH_R = 6378137.0             # m, WGS84 equatorial radius (over 2.5 m the flat-earth step is exact to < 1 mm)

_lock = threading.Lock()
_fix = None                     # (latitude, longitude, NavSatStatus.status, monotonic time)
_hdg = None                     # (degrees, monotonic time)
_attached = False

STATE_TOPIC = "/mavros/state"
CUBE = "/dev/serial/by-id/*CubePilot*-if00"   # the Cube's MAVLink port, by its USB name (as Gate 2)
CUBE_MAX_AGE_S = 1.5            # Gate 2's GCS_FIX_MAX_AGE_S: each part of the Cube's pose at most this old
MAVROS_WAIT_S = 6.0             # no /mavros/state this long after attach (the watchdog says so after 5 s) -> the Cube
READER = Path(__file__).resolve().parent / "mavlink_pose.py"
_cube = None                    # the watcher of this run: {"stop": Event, "on": bool, "proc": Popen, "pose": dict}
_on_hold = None                 # the RC's CH8 HOLD (mavlink_pose.py, Gate 2's trigger) -> fn(event): Audio_Thread
LIGHTS = {2: "moving", 1: "recording", 3: "until the report"}   # LEDF_COLOR (2026-11-05; 1/2 swapped 11-06, the user)
LED_MOVING = 2                  # the colour between casualties: at the run's start and before the reader stops
LIGHTS_HOME_S = 2.0             # the reader stops: this long at most for the Cube to confirm LED_MOVING
_led = dict(want=None, now=None, ok=False, lock=threading.Lock())   # asked / the Cube's (confirmed) / said once


def on_hold(fn):
    """fn(event) is called when the Cube's reader sees CH8 go to HOLD (only while it runs: no MAVROS)."""
    global _on_hold
    _on_hold = fn


def lights(value):
    """The flag lights -> `value` (2 moving, 1 recording, 3 until the report). Never raises, never waits."""
    try:
        if value not in LIGHTS:
            return
        _led["want"] = value
        w = _cube
        if w is not None:
            _led_send(w)
    except Exception as e:
        print(f"[lights] !! colour {value} not sent: {e!r}", flush=True)


def _led_send(w):
    """The colour asked -> the running reader's stdin (no reader: sent when it starts)."""
    p, v = w.get("proc"), _led["want"]
    if v is None or p is None or p.poll() is not None or p.stdin is None:
        return
    with _led["lock"]:
        try:
            p.stdin.write(json.dumps(dict(led=v)) + "\n")
            p.stdin.flush()
        except (OSError, ValueError):                # the reader just died: the next one gets it
            pass


def _led_home(w):
    """The reader is about to stop: the lights back to LED_MOVING first, LIGHTS_HOME_S at most."""
    p = w.get("proc")
    if p is None or p.poll() is not None or (_led["want"] in (None, LED_MOVING) and _led["now"] in (None, LED_MOVING)):
        return
    _led["want"] = LED_MOVING
    _led_send(w)
    end = time.monotonic() + LIGHTS_HOME_S
    while _led["now"] != LED_MOVING and time.monotonic() < end and p.poll() is None:
        time.sleep(0.05)


def attach(node):
    """Subscribe on the pipeline's ROS node (best effort: matches MAVROS's sensor QoS and the bridge's republish)."""
    global _attached
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix
    from std_msgs.msg import Float64
    node.create_subscription(NavSatFix, GPS_TOPIC, on_fix, qos_profile_sensor_data)
    node.create_subscription(Float64, HEADING_TOPIC, on_heading, qos_profile_sensor_data)
    _attached = True
    _led.update(want=LED_MOVING, now=None, ok=False)   # a run starts: moving (the reader sends it when it starts)
    _watch_start(node)


def detach():
    """The run ends: the Cube's reader stops (never holds the port between runs)."""
    global _attached, _on_hold
    _attached, _on_hold = False, None
    _watch_stop()


def _say(text):
    print(f"[report] {text}", flush=True)


def _watch_stop():
    global _cube
    w, _cube = _cube, None
    if w is not None:
        w["stop"].set()
        try:
            _led_home(w)
        except Exception:
            pass
        _proc_stop(w)


def _proc_stop(w):
    p, w["proc"] = w.get("proc"), None
    w["on"] = False
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()


def _watch_start(node):
    """No MAVROS -> the Cube's MAVLink; MAVROS up -> back to MAVROS (once a second)."""
    global _cube
    _watch_stop()                                    # an earlier run's watcher (the warm process keeps this module)
    w = _cube = dict(stop=threading.Event(), on=False, proc=None, pose=None, said=None)
    ctx = node.context
    t0 = time.monotonic()

    def say_once(key, text):
        if w["said"] != key:
            w["said"] = key
            _say(text)

    def reader(p):
        for line in p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            ev = d.get("event")
            if ev == "hold":
                fn = _on_hold
                if fn is not None and not w["stop"].is_set():
                    try:
                        fn(d)
                    except Exception as e:
                        _say(f"!! the RC's HOLD (CH8) failed: {e!r}")
            elif ev == "led":                        # the Cube has the colour
                _led["now"] = d.get("value")
                if not _led["ok"]:
                    _led["ok"] = True
                    print("[lights] Flag lights from the pipeline: 2 moving, 1 recording, 3 until the report",
                          flush=True)
            elif ev == "led_failed":
                v = d.get("value")
                print(f"[lights] !! the Cube did not take colour {v} ({LIGHTS.get(v, '?')})", flush=True)
            elif ev is None:
                w["pose"] = d

    def loop():
        import glob
        try:
            while not w["stop"].wait(1.0):
                if not ctx.ok():                     # the run is over (Ctrl-C shuts its ROS context down)
                    break
                if time.monotonic() - t0 < MAVROS_WAIT_S:
                    continue
                import checks
                if checks.mavros_up(STATE_TOPIC):
                    if w["on"]:
                        _proc_stop(w)
                        say_once("mavros", "Location: MAVROS is up - from MAVROS again (the Cube is left to it; "
                                           "the flag lights stay as they are)")
                    continue
                if not glob.glob(CUBE):
                    if w["on"]:
                        _proc_stop(w)
                    say_once("nocube", "!! Location: no MAVROS and no Cube on USB - no location")
                    continue
                if w["proc"] is None or w["proc"].poll() is not None:
                    if w["proc"] is not None:        # the reader died (port gone): again, 5 s later
                        w["proc"] = None
                        if w["stop"].wait(5.0):
                            break
                    w["pose"] = None
                    w["proc"] = subprocess.Popen([sys.executable, str(READER), CUBE], stdout=subprocess.PIPE,
                                                 stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                    threading.Thread(target=reader, args=(w["proc"],), daemon=True, name="cube-pose").start()
                    w["on"] = True
                    _led["now"] = None                   # a new reader: it reads the Cube's colour itself
                    _led_send(w)                         # the colour asked so far (1 at the start)
                    say_once("cube", "Location: no MAVROS - from the Cube directly (MAVLink, as Gate 2)  ·  the RC's "
                                     "CH8 to HOLD (position 3 or 5) starts a casualty, as Gate 2")
        finally:
            try:
                _led_home(w)                         # the run is over: the lights back to moving
            except Exception:
                pass
            _proc_stop(w)
    threading.Thread(target=loop, daemon=True, name="cube-watch").start()


def _cube_now():
    """Gate 2's rule (pipeline/gcs.py usable()) on the Cube's latest pose -> (location, why)."""
    p = (_cube or {}).get("pose")
    if p is None:
        return None, "no pose from the Cube (MAVLink) yet"
    t = time.time()
    if t - p["t"] > CUBE_MAX_AGE_S:
        return None, f"the Cube's pose is {t - p['t']:.0f} s old"
    if p.get("fix") is None or p["fix"] < 3:
        return None, f"no 3D GPS fix (fix type {p.get('fix')}, {p.get('sats')} satellites)"
    for k, what in (("gps_t", "position"), ("att_t", "heading"), ("raw_t", "GPS status")):
        if p.get(k) is None or p["t"] - p[k] > CUBE_MAX_AGE_S:
            return None, f"the Cube's {what} is stale or missing"
    lat, lon, deg = p.get("lat"), p.get("lon"), p.get("heading")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lat, lon, deg)) \
            or not -90 <= lat <= 90 or not -180 <= lon <= 180 or (lat == 0 and lon == 0):
        return None, "the GPS position is not valid"
    lat2, lon2 = ahead(lat, lon, deg)
    return {"latitude": round(lat2, 7), "longitude": round(lon2, 7)}, None


def on_fix(m):
    global _fix
    with _lock:
        _fix = (float(m.latitude), float(m.longitude), int(m.status.status), time.monotonic())


def on_heading(m):
    global _hdg
    with _lock:
        _hdg = (float(m.data), time.monotonic())


def ahead(lat, lon, heading_deg, dist=AHEAD_M):
    """(lat, lon) dist metres from (lat, lon) along heading_deg (0 = north, 90 = east)."""
    h = math.radians(heading_deg)
    lat2 = lat + math.degrees(dist * math.cos(h) / EARTH_R)
    lon2 = lon + math.degrees(dist * math.sin(h) / (EARTH_R * math.cos(math.radians(lat))))
    return lat2, lon2


def now():
    """The casualty's location now -> ({latitude, longitude}, None), or (None, why there is none)."""
    if not _attached:
        return None, "no MAVROS subscription (bench test)"
    if _cube is not None and _cube["on"]:            # no MAVROS: the Cube's MAVLink (Gate 2's rule)
        return _cube_now()
    with _lock:
        fix, hdg = _fix, _hdg
    t = time.monotonic()
    if fix is None:
        return None, "no GPS position from MAVROS"
    lat, lon, status, at = fix
    if status < 0:
        return None, "the GPS has no fix"
    if t - at > MAX_AGE_S:
        return None, f"the GPS position is {t - at:.0f} s old"
    if not (math.isfinite(lat) and math.isfinite(lon)) or not -90 <= lat <= 90 or not -180 <= lon <= 180 \
            or (lat == 0 and lon == 0):
        return None, "the GPS position is not valid"
    if hdg is None:
        return None, "no heading from MAVROS"
    deg, hat = hdg
    if t - hat > MAX_AGE_S:
        return None, f"the heading is {t - hat:.0f} s old"
    if not math.isfinite(deg):
        return None, "the heading is not valid"
    lat2, lon2 = ahead(lat, lon, deg)
    return {"latitude": round(lat2, 7), "longitude": round(lon2, 7)}, None
