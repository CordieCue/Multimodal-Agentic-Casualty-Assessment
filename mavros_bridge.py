#!/usr/bin/env python3
"""mavros <-> the podman stack, across two DDS networks (runs in teleops_humble).

The rover's navigation stack starts mavros with lirovo/stack2/cyclonedds_wifi.xml (Wi-Fi + lidar
Ethernet); fcb_jazzy and teleops_humble use ~/podman_rover/cyclonedds_local.xml (loopback only).
Those are two DDS networks, and one process cannot be on both (Cyclone 0.10.5 drops multicast when
lo is in the interface list, so it never discovers mavros). So this is TWO processes linked by a pipe:

    local side (this container's loopback profile)  <-- JSON lines -->  net side (docker/cyclonedds_net.xml)

  net -> local   /mavros/state, /mavros/rc/in, /frame_extraction/trigger   (the mode, RC, segment events)
                 /mavros/statustext/recv, /mavros/rc/override              (the Cube's messages, the RC override)
                 /mission/assess_target, /mission/current_casualty         (casualty_orbit6: the casualty's id)
                 /mavros/global_position/global, .../compass_hdg           (the casualty's location, location.py)
  local -> net   /mavros/statustext/send, /teleops/operator                (messages to the GCS / pilot)
  service        /mavros/set_mode (local server -> net client)              (the pipeline's GUIDED / MANUAL)

It does nothing (exits) when the networks are the same (no loopback profile here, e.g. ROS_NET=net or
the DGX) or when /mavros/state is already published on the local network. The wrappers start it
(one per container, detached, log: ~/teleops/data/mavros_bridge.log); `./humble.sh off` ends it.

    python3 mavros_bridge.py          (inside teleops_humble, ROS Humble sourced)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NET_XML = os.path.join(HERE, "docker", "cyclonedds_net.xml")
LOCAL_PROFILE = "cyclonedds_local"            # the podman stack's loopback profile (by name)
TO_LOCAL = [("/mavros/state", "mavros_msgs/msg/State"),
            ("/mavros/rc/in", "mavros_msgs/msg/RCIn"),
            ("/frame_extraction/trigger", "std_msgs/msg/String"),
            ("/mission/assess_target", "std_msgs/msg/Int32"),        # the mission's casualty id at a HOLD (0: none
            ("/mission/current_casualty", "std_msgs/msg/Int32"),     # near); the casualty it works on (2026-10-23)
            ("/mavros/statustext/recv", "mavros_msgs/msg/StatusText"),   # the Cube's messages; the motor bridge's
            ("/mavros/rc/override", "mavros_msgs/msg/OverrideRCIn"),     # RC override (--rc's RC log, 2026-10-24)
            ("/mavros/global_position/global", "sensor_msgs/msg/NavSatFix"),   # the GPS + the heading: the casualty's
            ("/mavros/global_position/compass_hdg", "std_msgs/msg/Float64")]   # location (location.py, 2026-11-01)
TO_NET = [("/mavros/statustext/send", "mavros_msgs/msg/StatusText"),
          ("/teleops/operator", "std_msgs/msg/String")]
SERVICE = ("/mavros/set_mode", "mavros_msgs/srv/SetMode")
MAX_HZ = {"/mavros/rc/in": 20.0, "/mavros/rc/override": 10.0,   # forwarded at most this often
          "/mavros/global_position/global": 5.0, "/mavros/global_position/compass_hdg": 5.0}   # (the newest; 2026-10-24: the Cube streams
                                              # RC_CHANNELS at ~390 Hz over USB - forwarding every one cost ~60 % of a
                                              # core; the RC camera knob and --rc need ~20 Hz). The rest: every message.
                                              # And only ON DEMAND: received at all only while something on this side
                                              # subscribes to it (fcb_jazzy's RC knob, --rc) - receiving 390 Hz alone
                                              # costs ~45 % of a core in rclpy
DEMAND_S = 2.0                                # how often the local side looks for those subscribers
CALL_TIMEOUT_S = 5.0
DISCOVERY_S = 4.0                             # wait before checking for a local /mavros/state


def log(msg):
    print(f"[bridge] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _ros():
    import rclpy
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from rosidl_runtime_py import message_to_ordereddict, set_message_fields
    from rosidl_runtime_py.utilities import get_message, get_service
    return rclpy, QoSProfile, qos_profile_sensor_data, message_to_ordereddict, set_message_fields, get_message, get_service


# ---------------------------------------------------------------- net side (child process)
def net_side():
    rclpy, QoSProfile, sensor_qos, to_dict, set_fields, get_message, get_service = _ros()
    rclpy.init()
    node = rclpy.create_node("teleops_mavros_bridge_net")
    out_lock = threading.Lock()

    def emit(obj):
        with out_lock:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()

    from rclpy.serialization import deserialize_message
    last = {}

    def forward(m, t, cls=None):
        if t in MAX_HZ:                           # a fast stream: taken RAW (bytes); the newest message every 1/MAX_HZ
            now = time.monotonic()                # s is decoded and sent, the rest dropped undecoded
            if now - last.get(t, 0.0) < 1.0 / MAX_HZ[t]:
                return
            last[t] = now
            m = deserialize_message(m, cls)
        emit({"t": t, "m": to_dict(m)})

    def subscribe(topic):
        cls = get_message(dict(TO_LOCAL)[topic])
        return node.create_subscription(cls, topic, lambda m, t=topic, c=cls: forward(m, t, c), sensor_qos,
                                        raw=topic in MAX_HZ)

    for topic, _ in TO_LOCAL:
        if topic not in MAX_HZ:                   # (the fast ones on demand: "want" from the local side)
            subscribe(topic)
    on_demand, wants, want_lock = {}, {}, threading.Lock()

    def apply_wants():                            # in the executor's thread: (un)subscribe as the local side wants
        with want_lock:
            todo, _ = dict(wants), wants.clear()
        for topic, on in todo.items():
            if on and topic not in on_demand:
                on_demand[topic] = subscribe(topic)
            elif not on and topic in on_demand:
                node.destroy_subscription(on_demand.pop(topic))
    node.create_timer(0.2, apply_wants)
    pubs = {t: node.create_publisher(get_message(typ), t, QoSProfile(depth=10)) for t, typ in TO_NET}
    srv_type = get_service(SERVICE[1])
    cli = node.create_client(srv_type, SERVICE[0])

    def reader():
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if "call" in req:
                    if not cli.wait_for_service(timeout_sec=2.0):
                        emit({"reply": req["call"], "error": f"{SERVICE[0]} not available"})
                        continue
                    r = srv_type.Request()
                    set_fields(r, req["req"])
                    cli.call_async(r).add_done_callback(
                        lambda f, i=req["call"]: emit({"reply": i, "res": to_dict(f.result())}
                                                      if f.result() is not None else
                                                      {"reply": i, "error": str(f.exception())}))
                elif req.get("want") in MAX_HZ:
                    with want_lock:
                        wants[req["want"]] = bool(req.get("on"))
                elif req.get("t") in pubs:
                    msg = get_message(dict(TO_NET)[req["t"]])()
                    set_fields(msg, req["m"])
                    pubs[req["t"]].publish(msg)
            except Exception as e:                          # one bad line never stops the bridge
                emit({"error": f"net side: {e}"})
        os._exit(0)                                         # the local side is gone
    threading.Thread(target=reader, daemon=True).start()
    try:
        rclpy.spin(node)
    except Exception:
        pass


# ---------------------------------------------------------------- local side (main process)
def local_side():
    uri = os.environ.get("CYCLONEDDS_URI", "")
    if LOCAL_PROFILE not in uri:
        log(f"this container is not on the loopback profile (CYCLONEDDS_URI={uri or 'default'}): "
            f"one network, no bridge needed")
        return 0
    if not os.path.isfile(NET_XML):
        log(f"!! {NET_XML} missing - no bridge")
        return 1
    rclpy, QoSProfile, sensor_qos, to_dict, set_fields, get_message, get_service = _ros()
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    rclpy.init()
    node = rclpy.create_node("teleops_mavros_bridge")
    time.sleep(DISCOVERY_S)
    if node.count_publishers("/mavros/state") > 0:
        log("/mavros/state is already published on this network - no bridge needed")
        node.destroy_node()
        rclpy.shutdown()
        return 0

    env = dict(os.environ, CYCLONEDDS_URI=f"file://{NET_XML}")
    child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--net-side"], env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    in_lock = threading.Lock()

    def send(obj):
        with in_lock:
            child.stdin.write(json.dumps(obj) + "\n")
            child.stdin.flush()

    group = ReentrantCallbackGroup()
    pubs = {t: node.create_publisher(get_message(typ), t, QoSProfile(depth=10)) for t, typ in TO_LOCAL}
    for topic, typ in TO_NET:
        node.create_subscription(get_message(typ), topic,
                                 lambda m, t=topic: send({"t": t, "m": to_dict(m)}), QoSProfile(depth=10),
                                 callback_group=group)
    pending, n_call = {}, [0]
    srv_type = get_service(SERVICE[1])

    def on_call(request, response):
        n_call[0] += 1
        i = n_call[0]
        ev = threading.Event()
        pending[i] = [ev, None]
        send({"call": i, "req": to_dict(request)})
        if ev.wait(CALL_TIMEOUT_S) and pending[i][1] and "res" in pending[i][1]:
            set_fields(response, pending[i][1]["res"])
        else:
            err = (pending[i][1] or {}).get("error", "no answer")
            log(f"!! {SERVICE[0]} {to_dict(request)}: {err}")
        pending.pop(i, None)
        return response
    node.create_service(srv_type, SERVICE[0], on_call, callback_group=group)

    last = {"mode": None, "connected": None}

    def reader():
        for line in child.stdout:
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if "reply" in obj:
                if obj["reply"] in pending:
                    pending[obj["reply"]][1] = obj
                    pending[obj["reply"]][0].set()
            elif "t" in obj and obj["t"] in pubs:
                msg = get_message(dict(TO_LOCAL)[obj["t"]])()
                set_fields(msg, obj["m"])
                pubs[obj["t"]].publish(msg)
                if obj["t"] == "/mavros/state":
                    st = (obj["m"].get("mode"), obj["m"].get("connected"))
                    if st != (last["mode"], last["connected"]):
                        log(f"/mavros/state: mode {st[0]}, connected {st[1]}")
                        last["mode"], last["connected"] = st
            elif "error" in obj:
                log(f"!! {obj['error']}")
        log("!! the net side ended - bridge stops")
        os._exit(1)
    threading.Thread(target=reader, daemon=True).start()
    wanted = {t: False for t in MAX_HZ}

    def demand():                                 # a fast topic is received only while someone here subscribes to it
        for t in MAX_HZ:
            on = node.count_subscribers(t) > 0
            if on != wanted[t]:
                wanted[t] = on
                send({"want": t, "on": on})
                log(f"{t}: " + (f"forwarded (at most {MAX_HZ[t]:g} Hz) - a subscriber here" if on else
                                "not received - nobody here subscribes"))
    node.create_timer(DEMAND_S, demand, callback_group=group)
    log(f"up: {', '.join(t for t, _ in TO_LOCAL)} -> this network ({', '.join(MAX_HZ)}: on demand); "
        f"{', '.join(t for t, _ in TO_NET)} and {SERVICE[0]} -> the rover network ({NET_XML})")
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        child.terminate()
    return 0


if __name__ == "__main__":
    if "--net-side" in sys.argv:
        net_side()
    else:
        sys.exit(local_side())
