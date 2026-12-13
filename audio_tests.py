"""Audio_Thread's bench tests, kept apart from the rover (ROS) code. None of them needs rclpy,
mavros or a rover; Audio_Thread.py hands its test flags to this file.

    python3 Audio_Thread.py --bypass [...]    audio + motor + decision NOW, once, then exit
                                              (the same AudioController code the rover runs)
    python3 Audio_Thread.py --smoke           mode switching from the TERMINAL (rc.py, single keys, no Enter):
                                              H = HOLD -> "Listening..." every second, G / M = GUIDED / MANUAL
                                              -> stop, Q = quit
    python3 Audio_Thread.py --smoke_mic       same, really listening on the Pico 8-mic array (8 levels / s);
                                              error if the Pico is missing or does not record
    ... --smoke --ros / --smoke_mic --ros     the mode from /mavros/state too (the terminal keys still work)
                                              (the only test that uses ROS: on the rover, mavros running)

What each needs: --smoke numpy; --smoke_mic numpy + pyserial; --bypass the audio / motor models
(torch, whisper, ...: the teleops:humble image), camera, Pico, speaker (--verbal-wav / --no-speaker /
--no-motor / --source file to go without them). Python 3.10 is only required with --ros.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import numpy as np

from checks import hard_exit  # noqa: E402  (no teardown; in the warm process: end of the run)

HERE = Path(__file__).resolve().parent
HOLD_MODE = "HOLD"                      # the teleoperator's trigger (rc.ASSESS): the models' mode
MANUAL_MODE = "MANUAL"
SMOKE_MAX_S = 60.0                      # stop printing after this long in HOLD


# --------------------------------------------------------------------------
# --smoke / --smoke_mic
# --------------------------------------------------------------------------
class SmokeController:
    """HOLD -> 'Listening...' every second until the mode leaves HOLD (max SMOKE_MAX_S).
    mic=True: really records from the Pico and prints the 8 mic levels each second."""

    def __init__(self, mic=False):
        self.mic = mic
        self._stop = None

    def on_mode(self, new, old=None, source="rc"):
        print(f"[mode] {old} -> {new} ({source})", flush=True)
        if new == HOLD_MODE:
            if self._stop is None or self._stop.is_set():
                self._stop = threading.Event()
                threading.Thread(target=self._listen, args=(self._stop,), daemon=True).start()
        elif self._stop is not None and not self._stop.is_set():
            self._stop.set()
            print(f"[smoke] left {HOLD_MODE} -> stopped listening", flush=True)

    def stop(self):
        if self._stop is not None:
            self._stop.set()

    def _listen(self, stop):
        print(f"[smoke] {HOLD_MODE} -> listening" + (" on the Pico mics" if self.mic else ""), flush=True)
        try:
            if self.mic:
                pico_listen(stop, SMOKE_MAX_S)
            else:
                t_end = time.time() + SMOKE_MAX_S
                while not stop.is_set() and time.time() < t_end:
                    print("Listening...", flush=True)
                    stop.wait(1.0)
        except BaseException as e:                       # pico_driver reports errors as SystemExit
            print(f"[smoke] !! microphones: {e}", flush=True)
        if not stop.is_set():
            print(f"[smoke] {SMOKE_MAX_S:g}s in {HOLD_MODE} - stopped listening", flush=True)
            stop.set()


def terminal_modes(on_mode):
    """The mode from the terminal (rc.py): H = HOLD, G = GUIDED, M = MANUAL, Q = quit; single keys, no Enter.
    Returns the TerminalRC (its bus: feed /mavros/state into bus.vehicle too)."""
    from rc import KEYS_LINE, ModeBus, TerminalRC
    keys = TerminalRC(ModeBus(on_mode, start=MANUAL_MODE))
    keys.start()
    print(f"[smoke] terminal mode switch: start {MANUAL_MODE}. {KEYS_LINE} (no Enter)", flush=True)
    return keys


def _pico():
    """triage/verbal/pico_driver.py (the Pico 8-mic array driver)."""
    d = str(HERE / "triage" / "verbal")
    if d not in sys.path:
        sys.path.insert(0, d)
    import pico_driver
    return pico_driver


class _StopListening(Exception):
    pass


def pico_listen(stop, max_s):
    """Stream from the Pico until stop is set (or max_s); print 'Listening...' + the 8 levels each second."""
    pd = _pico()
    port = pd.find_port()
    with pd.open_port(port) as ser:
        try:
            pd.repl_enter(ser)
            cfg = pd.load_firmware(ser)
            rate, acc = cfg["rate"], []

            def on_block(s):
                if stop.is_set():
                    raise _StopListening
                acc.append(s)
                if sum(len(b) for b in acc) >= rate:
                    x = np.concatenate(acc).astype(np.float64) / pd.FULL_SCALE
                    acc.clear()
                    db = 20 * np.log10(np.sqrt(np.mean((x - x.mean(0)) ** 2, axis=0)) + 1e-12)
                    dead = [i + 1 for i in range(x.shape[1]) if np.ptp(x[:, i]) == 0]
                    print("Listening...  mic dBFS " + " ".join(f"{v:5.0f}" for v in db)
                          + (f"   NO AUDIO on mic {dead}" if dead else ""), flush=True)
            try:
                pd.capture(ser, max_s, on_block)
            except _StopListening:
                pass
        finally:
            ser.write(b"\r\x03\x03\r\x02")                # stop the Pico, leave its raw REPL


def check_mics():
    """--smoke_mic: the Pico must be on USB and record. Raises SetupError otherwise."""
    from checks import SetupError, pico_present
    if not pico_present():
        raise SetupError("Pico 8-mic array not found on USB (vendor 2e8a)",
                         "plug the Pico in, check: lsusb | grep -i 2e8a")
    try:
        pd = _pico()
        x = pd.record_array(1)
    except ImportError as e:
        raise SetupError(f"cannot load the Pico driver: {e}", "pip install pyserial")
    except BaseException as e:                           # pico_driver: SystemExit with the reason
        raise SetupError(f"Pico 8-mic array does not record: {e}",
                         "is mic8.py installed on the Pico? close Thonny / mpremote / screen on its port")
    dead = [i + 1 for i in range(x.shape[0]) if np.ptp(x[i]) == 0]
    print(f"[smoke] Pico mics OK: 1 s test recording, {x.shape[0]} channels"
          + (f"  !! NO AUDIO on mic {dead}" if dead else ""), flush=True)


def run_smoke(mic=False, ros=False, state_topic="/mavros/state", node_name="teleops_audio_smoke"):
    if mic:
        check_mics()
    ctl = SmokeController(mic=mic)
    keys = terminal_modes(ctl.on_mode)
    if not ros:
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:                        # Ctrl-C or Q
            pass
        keys.stop()
        ctl.stop()
        print("[smoke] exit.", flush=True)
        return
    # --ros: the mode from mavros (the rover check; the only ROS code in this file)
    from checks import check_python, require_mavros_msgs, require_ros, subscribe_mode
    check_python("smoke")
    require_ros()
    require_mavros_msgs()
    import rclpy
    from rclpy.executors import ExternalShutdownException
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node(node_name)
    subscribe_mode(node, state_topic, keys.bus.vehicle, on_start=keys.bus.vehicle_start)
    print(f"[smoke] waiting on {state_topic} (or H): {HOLD_MODE} -> 'Listening...'", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Humble's own Ctrl-C handler -> the latter
        print("\n[smoke] exit.", flush=True)
    finally:
        keys.stop()
        ctl.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# --------------------------------------------------------------------------
# --rc: just the RC (2026-10-23, the user)
# --------------------------------------------------------------------------
RC_MODE_CHANNEL = 5                     # the mode switch at the start; --rc LEARNS the real one: the switch that moved
                                        # just before a mode change (2026-10-24: the Cube's modes followed CH10, not CH5)
RC_STAND_IN_S = 5.0                     # the stand-in for the models (the real ones: 30-70 s) and for an angle (10 s)
RC_FOLLOW_S = 2.5                       # a switch moved: a mode change within this is its doing (mavros: state ~1 Hz)
RC_SILENT_S = 3.0                       # no /mavros/rc/in for this long (after some came): said once
RC_FIRST_CH = 5                         # CH1-4 are the sticks: not logged; CH5 on: switches and knobs (low/middle/high)
RC_LABEL = {7: "zoom", 8: "record", 14: "motor stop"}    # the channels with a job here (fcb_jazzy, the motor bridge)


def _line(text):
    """One console line in ONE write (print() writes the text and its newline apart: two threads could merge lines)."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def ch_position(pwm, was=None):
    """low / middle / high - a value between two bands keeps the position it had (a knob near an edge: no flicker)"""
    pos = "low" if pwm < 1250 else "high" if pwm > 1750 else "middle" if 1350 <= pwm <= 1650 else None
    return pos or was or ("low" if pwm < 1300 else "high" if pwm > 1700 else "middle")


class RcStandInTrauma:
    """--rc: Trauma_Thread's place - no camera, no models, no DGX; it says what would happen."""
    dgx_ip = None

    def __init__(self, angles):
        from types import SimpleNamespace
        self.cfg = SimpleNamespace(trauma_angles=angles)

    def close_casualty(self, why):
        _line(f"[rc] would send the casualty to the DGX ({why.split(': ', 1)[-1]})")

    def ocular_result(self, final=False):
        return None


def run_rc(a, AT):
    """--rc: the pipeline's REAL mode rules (AT.AudioController: on_mode, the angles, what it would set and when it
    leaves the rover's mode alone) on the REAL /mavros/state, with stand-ins for the work: no models, camera, Pico or
    DGX. Nothing is sent to the rover: each mode the pipeline would set is printed instead. The terminal keys
    H / G G / M / Q work too (the pipeline only). The mission's casualty id at each HOLD (/mission/assess_target).
    The RC log (2026-10-24, the user: "very simple, REDUCE text a lot"), one short line each: every mode change and
    the switch that did it ("Mode MANUAL · by CH10"; the mode switch is learned, its move is in that line; a move the
    mode did not follow: "CH10 high · the mode did not change"); any other switch / knob (CH5 on) to low / middle /
    high; armed / disarmed; a failsafe (the Cube's status CRITICAL / EMERGENCY); the Cube's own messages; the RC
    override on / off; the receiver or RC data lost / back. The sticks (CH1-4) are not logged. The rover's mode is
    also in the status box (checks.subscribe_mode -> '@@STAT mode=')."""
    from checks import check_python, require_mavros_msgs, require_ros, subscribe_mode
    check_python("rc")
    require_ros()
    require_mavros_msgs()
    import countdown
    import rclpy
    from mavros_msgs.msg import OverrideRCIn, RCIn, State, StatusText
    from rclpy.qos import qos_profile_sensor_data
    angles = a.angles or 2
    every = bool(a.trauma)                        # --trauma: every casualty asks for a 2nd angle
    ctl = AT.AudioController(None, RcStandInTrauma(angles), runner=None, reports=False)
    ctl.bus.attach_vehicle(lambda m: _line(f"[rc] would set {m}  ·  not sent (--rc)"))

    def stand_in(label, end_text):
        countdown.countdown(RC_STAND_IN_S, label, tag="audio", end_text=end_text)

    def assess():                                 # Stand-By: the casualty's work, a stand-in
        try:
            ctl.end_due()
            ctl.n_casualty = ctl._new_id()           # the mission's id at this HOLD, else this run's own
            ctl.cid, ctl.angle = f"rc-{ctl.n_casualty}", 0
            ctl._mode(AT.STANDBY, f"casualty {ctl.n_casualty}")
            _line(f"[audio] ===== casualty #{ctl.n_casualty} ({ctl.cid}): --rc stand-in =====")
            stand_in("Models (stand-in)", "Models done (stand-in)")
            more = every and angles > 1
            _line(f"[audio] Assessed in {RC_STAND_IN_S:.0f} s" + ("  ·  next: angle 2" if more else ""))
            if more:                              # the real path from here: Change, or no more angles
                ctl.angle = 1
                ctl._after_angle()
                return
            ctl.trauma.close_casualty(f"{ctl.cid}: no trauma needed")
            ctl.notify("casualty assessed")
            ctl._vehicle(AT.GUIDED_MODE)
            ctl._mode(AT.TRAVEL, "casualty assessed")
        finally:
            ctl._busy.release()

    def next_angle():                             # Change -> HOLD: the angle's camera, a stand-in
        try:
            k = ctl.angle + 1
            ctl._mode(AT.STANDBY, f"angle {k} of {ctl.cid}")
            stand_in("Recording (stand-in)", f"Angle {k} recorded (stand-in)")
            ctl.angle = k
            ctl._after_angle()
        finally:
            ctl._busy.release()
    ctl._assess, ctl._next_angle = assess, next_angle

    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node(AT.NODE_NAME + "_rc")

    subscribe_mode(node, AT.MAVROS_STATE_TOPIC, ctl.bus.vehicle, on_start=ctl.bus.vehicle_start,   # "Rover mode: X"
                   note="the terminal keys H / G G / M stand in for the RC meanwhile",
                   back="the rover's modes are seen again")
    ctl.bus.show = False                          # (the mode lines come from on_state, with the switch that did it)
    st = {"v": None}
    moved = {"ch": None, "t": 0.0}                # the last switch move: a mode change within RC_FOLLOW_S is its doing
    sw = {"ch": RC_MODE_CHANNEL, "wait": None}    # the mode switch (learned) and its move waiting for the mode change

    def on_state(msg):                            # the mode (and what changed it), armed, a failsafe: on a change
        cur = dict(mode=msg.mode, armed=bool(msg.armed), bad=int(msg.system_status) in (5, 6))
        prev, st["v"] = st["v"], cur
        if prev is None:
            _line(f"[rc] Rover {'ARMED' if cur['armed'] else 'disarmed'}")
            return
        if cur["mode"] != prev["mode"]:
            by = moved["ch"] if moved["ch"] is not None and time.monotonic() - moved["t"] <= RC_FOLLOW_S else None
            if by is not None:
                sw["ch"] = by
            sw["wait"] = None
            _line(f"[rc] Mode {cur['mode'] or '-'}  ·  " + (f"by CH{by}" if by else "not by the RC"))
        if cur["armed"] != prev["armed"]:
            _line(f"[rc] Rover {'ARMED' if cur['armed'] else 'disarmed'}")
        if cur["bad"] != prev["bad"]:
            _line("[rc] !! FAILSAFE (the Cube: CRITICAL)" if cur["bad"] else "[rc] failsafe over")
    node.create_subscription(State, AT.MAVROS_STATE_TOPIC, on_state, qos_profile_sensor_data)

    def on_text(msg):                             # the Cube's own messages (failsafes, PreArm, mode refused ...)
        _line(f"[rc] {'!! ' if msg.severity <= 4 else ''}Cube: {msg.text}")
    node.create_subscription(StatusText, "/mavros/statustext/recv", on_text, qos_profile_sensor_data)
    ctl.attach_mission(node)                      # the mission's casualty id at each HOLD (0: an E-stop - ignored)
    rc = {"pos": {}, "on": False, "last": None, "empty": None, "empty_said": False}

    def on_rc(msg):
        now = time.monotonic()
        rc["last"] = now
        ch = list(msg.channels)
        if len(ch) < RC_FIRST_CH:                  # the Cube sends RC messages with no channels: no receiver input
            if rc["empty"] is None:
                rc["empty"] = now
            return
        if rc["empty"] is not None:
            if rc["empty_said"]:
                _line("[rc] RC receiver back")
            rc["empty"], rc["empty_said"] = None, False
        if not rc["on"]:
            rc["on"] = True
            _line(f"[rc] RC on  ·  {len(ch)} channels")
        for i, v in enumerate(ch[RC_FIRST_CH - 1:], RC_FIRST_CH):
            if v in (0, 65535):
                continue
            was = rc["pos"].get(i)
            pos = rc["pos"][i] = ch_position(v, was)
            if was is None or pos == was:
                continue
            moved.update(ch=i, t=now)
            if i == sw["ch"]:
                sw["wait"] = (i, pos, now)        # said with the mode change it makes (or that it made none)
            else:
                _line(f"[rc] CH{i}{f' ({RC_LABEL[i]})' if i in RC_LABEL else ''} {pos}")
    node.create_subscription(RCIn, "/mavros/rc/in", on_rc, qos_profile_sensor_data)
    ov = {"on": None, "t": 0.0}

    def on_override(msg):                         # the motor bridge's RC override: on (the autonomy drives) / off
        on = any(v not in (0, 65535) for v in msg.channels)
        ov["t"] = time.monotonic()
        if on != ov["on"]:
            if ov["on"] is not None or on:
                _line("[rc] Override on (the autonomy drives)" if on else "[rc] Override off")
            ov["on"] = on
    node.create_subscription(OverrideRCIn, "/mavros/rc/override", on_override, qos_profile_sensor_data)

    t0 = time.monotonic()
    quiet = {"none": False, "lost": False}

    def watch():                                  # a mode-switch move with no mode change; no RC input / data
        now = time.monotonic()
        if ov["on"] and now - ov["t"] > RC_SILENT_S:     # the motor bridge stopped sending: the override ends (the Cube
            ov["on"] = False                             # drops it after RC_OVERRIDE_TIME, 3 s by default)
            _line("[rc] Override off")
        w = sw["wait"]
        if w is not None and now - w[2] > RC_FOLLOW_S:
            sw["wait"] = None
            _line(f"[rc] CH{w[0]} {w[1]}  ·  the mode did not change")
        if rc["empty"] is not None and not rc["empty_said"] and now - rc["empty"] > RC_SILENT_S:
            rc["empty_said"] = True
            _line("[rc] !! RC receiver: no input (transmitter off, not bound or not wired)")
        if rc["last"] is None and not quiet["none"] and now - t0 > 10:
            quiet["none"] = True
            _line("[rc] !! no RC data (MAVROS or the bridge down?)")
        if rc["last"] is not None:
            gone = now - rc["last"] > RC_SILENT_S
            if gone and not quiet["lost"]:
                _line("[rc] !! RC data stopped")
            elif not gone and quiet["lost"]:
                _line("[rc] RC data back")
            quiet["lost"] = gone
    node.create_timer(0.5, watch)

    ctl.start_rc()                                # the terminal: H / G / M / Q (the pipeline only)
    print(f"[audio] {AT.TRAVEL}: waiting for {AT.ASSESS_MODE} (the RC switch, or H)", flush=True)
    ex = rclpy.executors.MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)

    def _spin():
        try:
            ex.spin()
        except (rclpy.executors.ExternalShutdownException, KeyboardInterrupt):
            pass
    threading.Thread(target=_spin, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[rc] exit.", flush=True)
    finally:
        if ctl.rc is not None:
            ctl.rc.stop()                         # the terminal back to normal
        from checks import close_media
        close_media()
        hard_exit(0)


# --------------------------------------------------------------------------
# --bypass / --test
# --------------------------------------------------------------------------
def run_bypass(a, AT):
    """Audio + motor + decision once, NOW, with Audio_Thread's own AudioController (module AT).
    No ROS: the ROS camera fallback is dropped when rclpy is not installed.
    With --trauma (AT.FORCE_TRAUMA): Trauma_Thread is loaded too (same camera). The casualty flow: the trauma frames
    go to it as they are known, the eyes are read, the run closes with the motor verdict; then it keeps serving the
    crops until Ctrl-C / Q. --verbal-first: angle 1 records beside the tasks, then Change: G in the terminal records
    each next angle; after TRAUMA_ANGLES the run closes (-> the DGX inference). Q / Ctrl-C closes it early and keeps
    serving the crops, again exits."""
    from checks import CameraWatchdog, SetupError, check_audio, open_camera
    import Trauma_Thread as T
    over = {k: v for k, v in (("source", a.source), ("device", a.device),
                              ("fallback_source", a.fallback_source),
                              ("fcb_driver", a.fcb_driver), ("image_topic", a.image_topic),
                              ("flip", True if getattr(a, "flip", False) else None),
                              ("cw90", True if getattr(a, "cw90", False) else None))
            if v is not None}
    cfg = T.default_config(trigger="none", **over)       # camera knobs: Trauma_Thread.py hyperparameters
    if cfg.source == "ros" or cfg.fallback_source == "ros":
        if importlib.util.find_spec("rclpy") is None:
            if cfg.source == "ros":
                raise SetupError("--source ros needs ROS 2 (rclpy), not installed here",
                                 "use --source fcb / v4l2 / file, or run in the Humble image")
            print("[audio] no ROS here: the ROS camera fallback is off (FCB only)", flush=True)
            cfg.fallback_source = ""
    U = AT.load_utils()
    tcfg = None
    if AT.FORCE_TRAUMA:
        tcfg = T.default_config(trigger="none", casualty_frames=not AT.VERBAL_FIRST,
                                **{**over, **({"port": a.port} if a.port else {}),
                                   **({"vlm_port": a.iris_port} if getattr(a, "iris_port", None) else {}),
                                   "ip": getattr(a, "ip", None),
                                   **({"clip_sec": a.clip_sec} if a.clip_sec else {}),
                                   **({"trauma_angles": a.angles} if a.angles else {}),
                                   **({"skip_gallery": True} if a.skip_gallery else {}),
                                   **({"ocular": False} if getattr(a, "skip_ocular", False) else {}),
                                   **({"person": "yoloe"} if a.yoloe else {})})
    elif not getattr(a, "skip_ocular", False):
        print("[ocular] off: no Trauma_Thread here (--trauma loads it: the trauma frames / angles and the eyes)",
              flush=True)
    import loader                              # the models of this run, listed before anything loads
    loader.announce(loader.plan(audio=AT.AUDIO, motor=AT.MOTOR or AT.face_needed(), trauma=tcfg))
    missing = U.check_weights(AT.AUDIO, AT.MOTOR or AT.face_needed())
    if missing:
        raise SetupError("audio / motor weights missing or empty:\n    " + "\n    ".join(missing),
                         "audio: triage/verbal_gated/pretrained_models/ (copied from ~/Audio); pose: triage/pose_eval/weights/")
    check_audio(speaker=AT.SPEAKER, pico=AT.AUDIO and not a.verbal_wav)
    src = open_camera(cfg, required=True, tag="audio")
    CameraWatchdog(src, getattr(src, "name", cfg.device), tag="audio")
    trauma = None
    try:
        runner = U.TriageRunner(src, speaker=AT.SPEAKER, sets=a.set, verbal=AT.AUDIO, motor=AT.MOTOR,
                                face=AT.face_needed(), lidar=getattr(a, "lidar", False))   # models, once
        if AT.FORCE_TRAUMA:                  # --bypass --trauma: the real trauma orbit after the tasks
            trauma = T.TraumaThread(tcfg, src=src).start()
        print(f"[audio] --{'bypass' if a.bypass else 'test'}: running the tasks now (Stand-By)"
              + ((" - with the trauma angles" if AT.VERBAL_FIRST else " - with Trauma_Thread (the trauma frames, the "
                  "eyes)") if trauma else ""), flush=True)
        ctl = AT.AudioController(src, trauma=trauma, runner=runner, wavs=a.verbal_wav, support=a.support)
        # (2026-11-01, the user: nothing comes back from the DGX - it writes its own trauma reports)
        ctl.assess_now()
        if trauma is not None:
            _bypass_angles(ctl, trauma, AT)
    finally:
        if trauma is not None:
            try:
                trauma.shutdown(close_source=False)      # waits for the queued segments
            except KeyboardInterrupt:
                import os
                print("\n[audio] exit NOW (segments still queued are not published)", flush=True)
                from checks import close_media
                close_media()
                hard_exit(130)
        from checks import close_media
        close_media()                          # the camera video: finalised
        src.close()
    if trauma is not None:                     # all saved; skip the teardown (native GPU threads)
        import os
        if "ctl" in locals():
            ctl.lazy_flush()                   # a Lazy Assessment still waiting: decided now
        print("[audio] exit.", flush=True)
        from checks import close_media
        close_media()
        hard_exit(0)


def _bypass_angles(ctl, trauma, AT):
    """--bypass --trauma after the decision: in Change, H (the terminal) records each next angle; after
    the last the run closes (-> DGX inference). Q / Ctrl-C closes it early; the crops stay served until
    Ctrl-C / Q again."""
    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    url = f"port {trauma.cfg.port} (/runs)"
    ctl.start_rc()                                       # H = next angle, Q = stop (also while serving)
    if ctl.state == AT.CHANGE:
        print(f"[audio] Change: press H for each next angle ({trauma.cfg.trauma_angles} in all); crops on "
              f"{url}. Q / Ctrl-C closes the casualty, again exits.", flush=True)
        try:
            while not ctl.done.wait(0.5):
                pass
        except KeyboardInterrupt:
            trauma.close_casualty("bypass: stopped")
            print("\n[audio] casualty closed - finishing the last angles' crops", flush=True)
    print(f"[audio] still SERVING crops on {url}. Ctrl-C / Q again to exit.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[audio] exiting - finishing the queued segments first (Ctrl-C again: exit now)", flush=True)
    finally:
        if ctl.rc is not None:
            ctl.rc.stop()
