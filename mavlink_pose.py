"""The rover's pose straight from the Cube's MAVLink, no MAVROS (teleops 2026-11-03, the user: "take the location
just like gate 2 is doing, copy it from there"). A copy of Gate 2's reader (~/gate_2_rd_final/pipeline/gcs.py
_serve, read-only there): it runs as a child process of its own (the Cube streams thousands of messages a second),
and prints the latest pose 10 times a second as one JSON line:

    {"lat", "lon", "gps_t"}            GLOBAL_POSITION_INT  (degrees)
    {"heading", "att_t"}               ATTITUDE yaw          (the AHRS / compass, degrees clockwise from north)
    {"fix", "sats", "hdop", "raw_t"}   GPS_RAW_INT           (fix type: 3 = 3D)
    "t"                                wall time of the line (each *_t: when that part arrived)

The RC's HOLD (2026-11-03, the user: "copy the hold from ch8 like gate 2"): Gate 2's rc_arrive.py trigger, copied -
RC_CHANNELS CH8 (the 6-position mode switch, MODE_CH 8) moving into a HOLD position (3 or 5): out of HOLD for OUT_S
re-arms it, in HOLD for HOLD_S fires it, once per flick (left at HOLD it never fires again; a switch already at HOLD
at the start does not fire; no signal changes nothing). Fired -> one line at once: {"event": "hold", "ch", "pwm",
"pos", "t"}. The pose lines also carry "ch8" / "ch8_pos".

It READS, with one exception (2026-11-05, the user): the flag lights. A line {"led": 1|2|3} on stdin sets the
Cube's LEDF_COLOR parameter (its flag_lights script: 2 moving, 1 recording, 3 until the report). The value is read
first and written only when it differs (each write is a parameter save on the Cube), sent from this loop (the one
thread that talks to the Cube), confirmed by the Cube's PARAM_VALUE echo, TRIES times at most:
{"event": "led", "value"} when the Cube has it, {"event": "led_failed", "value"} when it never answered.
location.py starts it only while MAVROS is NOT running (two readers on one serial port garble each other) and stops
it the moment /mavros/state appears.

    python3 mavlink_pose.py [PORT]     PORT: default the Cube's by-id name (its serial number), as Gate 2"""
import collections
import glob
import json
import math
import os
import sys
import threading
import time

CUBE = "/dev/serial/by-id/*CubePilot*-if00"
BAUD = 115200
CH, HOLD_POS = 8, {3, 5}        # Gate 2's: the mode switch's channel; its HOLD positions
OUT_S, HOLD_S = 0.5, 0.5        # out of HOLD this long re-arms, in HOLD this long fires (seconds, not readings: RC_CHANNELS
                                # come at up to ~400 Hz, and "3 readings" let a few-ms glitch fire six times - Gate 2)
LED_PARAM = "LEDF_COLOR"        # 2026-11-05: the flag lights' colour (2 moving, 1 recording, 3 until the report)
LED_VALUES = (1, 2, 3)
LED_TRY_S, LED_TRIES = 1.0, 3   # a read / write unanswered this long -> again; this many attempts in all


def position(pwm):
    """ArduPilot's 6-position mode switch: its PWM bands -> 1..6; 0 = no signal (the transmitter off). (Gate 2)"""
    if pwm <= 900:
        return 0
    return next(p for p, top in ((1, 1230), (2, 1360), (3, 1490), (4, 1620), (5, 1749), (6, 1e9)) if pwm <= top)


def step(st, pwm, now):
    """One RC_CHANNELS reading of the mode switch at time `now` (s) -> fire? (Gate 2's rc_arrive.py step(), unchanged)"""
    pos = position(pwm)
    if pos == 0:
        return False
    side = "hold" if pos in HOLD_POS else "out"
    if side != st.get("side"):
        st["side"], st["since"] = side, now
    if side == "out" and now - st["since"] >= OUT_S:
        st["armed"] = True
    elif side == "hold" and st.get("armed") and now - st["since"] >= HOLD_S:
        st["armed"] = False
        return True
    return False


heard = collections.Counter()


def ours(msg):
    """Our autopilot's message? (Gate 2's rc_arrive.py ours(), copied): another vehicle's, relayed by a telemetry
    radio, must not set our position - ours is component 1 of the system that sends by far the most."""
    sysid = msg.get_srcSystem()
    heard[sysid] += 1
    return msg.get_srcComponent() == 1 and sysid == max(heard, key=heard.get)


def _led_input(led):
    """stdin: {"led": 1|2|3} lines from location.py -> the colour wanted (the serve loop sends it)."""
    for line in sys.stdin:
        try:
            v = json.loads(line).get("led")
        except (ValueError, AttributeError):
            continue
        if v in LED_VALUES:
            led.update(want=v, tries=0, sent_at=0.0, said=None)


def _led_step(m, led, mavutil):
    """The colour wanted and the Cube's differ: read it first (unknown), else write it; again after LED_TRY_S."""
    w = led["want"]
    if w is None or not heard or time.monotonic() - led["sent_at"] < LED_TRY_S:
        return
    if w == led["now"]:
        if led["said"] != w:
            led["said"] = w
            print(json.dumps(dict(event="led", value=w)), flush=True)
        return
    if led["tries"] >= LED_TRIES:
        print(json.dumps(dict(event="led_failed", value=w)), flush=True)
        if led["want"] == w:                           # (a newer colour asked meanwhile is kept)
            led["want"] = None
        return
    sysid = max(heard, key=heard.get)                  # our autopilot (ours()), component 1
    if led["now"] is None and not led["asked"]:
        m.mav.param_request_read_send(sysid, 1, LED_PARAM.encode(), -1)
        led["asked"] = True
    else:
        m.mav.param_set_send(sysid, 1, LED_PARAM.encode(), float(w), mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
    led["tries"] += 1
    led["sent_at"] = time.monotonic()


def serve(url=CUBE):
    from pymavlink import mavutil
    url = (sorted(glob.glob(url)) or [url])[0]
    parent = os.getppid()
    m = mavutil.mavlink_connection(url, baud=BAUD, autoreconnect=True)
    p, last, st = {}, 0.0, {}
    led = dict(want=None, now=None, asked=False, tries=0, sent_at=0.0, said=None)
    threading.Thread(target=_led_input, args=(led,), daemon=True, name="led-input").start()
    while True:
        if os.getppid() != parent:                     # the pipeline is gone: never hold the Cube's port
            return
        msg = m.recv_match(type=["GLOBAL_POSITION_INT", "ATTITUDE", "GPS_RAW_INT", "RC_CHANNELS", "PARAM_VALUE"],
                           blocking=True, timeout=1)
        now = time.time()
        if msg is not None and ours(msg):
            k = msg.get_type()
            if k == "PARAM_VALUE":                     # the flag lights: the Cube's answer to our read / write
                pid = msg.param_id
                pid = (pid.decode(errors="replace") if isinstance(pid, bytes) else str(pid)).rstrip("\x00")
                if pid == LED_PARAM:
                    led["now"] = int(round(msg.param_value))
                    led["sent_at"] = 0.0               # answered: the next step at once
            elif k == "GLOBAL_POSITION_INT":
                p.update(lat=msg.lat / 1e7, lon=msg.lon / 1e7, gps_t=now)
            elif k == "ATTITUDE":                      # the AHRS yaw (compass), not the GPS course
                p.update(heading=math.degrees(msg.yaw) % 360.0, att_t=now)
            elif k == "RC_CHANNELS":                   # the mode switch (Gate 2's HOLD trigger)
                v = getattr(msg, f"chan{CH}_raw")
                p.update(ch8=v, ch8_pos=position(v))
                if step(st, v, time.monotonic()):
                    print(json.dumps(dict(event="hold", ch=CH, pwm=v, pos=position(v), t=round(now, 3))), flush=True)
            else:
                p.update(fix=msg.fix_type, sats=msg.satellites_visible,
                         hdop=msg.eph / 100 if msg.eph != 65535 else None, raw_t=now)
        try:
            _led_step(m, led, mavutil)
        except Exception as e:                         # never stops the pose / the HOLD
            w = led.get("want")
            print(json.dumps(dict(event="led_failed", value=w, error=repr(e))), flush=True)
            if led.get("want") == w:
                led["want"] = None
        if now - last >= 0.1 and p:
            last = now
            print(json.dumps(dict(p, t=round(now, 3))), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else CUBE)
