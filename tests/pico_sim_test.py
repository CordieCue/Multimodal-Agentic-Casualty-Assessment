"""Drive pico_driver.record_array against pico_sim.py (a fake Pico per mode), in teleops_humble:
    sudo podman exec -w /opt/teleops teleops_humble python3 tests/pico_sim_test.py [driver folder]
PICO_CHANGES.md: run it whenever new Pico code arrives."""
import importlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else HERE + "/../triage/verbal")   # the pico_driver.py under test
import pico_driver as pd                           # noqa: E402


def run(mode, takes, seconds=2):
    sim = subprocess.Popen([sys.executable, HERE + "/pico_sim.py", mode], stdout=subprocess.PIPE, text=True)
    port = sim.stdout.readline().strip()
    importlib.reload(pd)
    pd.find_port = lambda: port
    print(f"== mode {mode} ({takes} takes of {seconds} s)", flush=True)
    try:
        for k in range(1, takes + 1):
            t0 = time.time()
            try:
                x = pd.record_array(seconds)
                print(f"   take {k}: OK {x.shape} in {time.time() - t0:.1f} s", flush=True)
            except SystemExit as e:
                print(f"   take {k}: ERROR after {time.time() - t0:.1f} s: {e}", flush=True)
    finally:
        sim.kill()


def run_cancel(seconds=4, after=1.5):
    """teleops 2026-10-21 (the casualty flow): a take stopped mid-stream (pico_driver.CANCEL: take 2 when take 1 came
    back NORMAL) -> KeyboardInterrupt soon after; the next take must still record."""
    import threading
    sim = subprocess.Popen([sys.executable, HERE + "/pico_sim.py", "ok"], stdout=subprocess.PIPE, text=True)
    port = sim.stdout.readline().strip()
    importlib.reload(pd)
    pd.find_port = lambda: port
    print(f"== mode ok, a {seconds} s take stopped at {after} s, then a {seconds} s take", flush=True)
    try:
        ev = threading.Event()
        pd.CANCEL = ev
        threading.Timer(after, ev.set).start()
        t0 = time.time()
        try:
            x = pd.record_array(seconds)
            print(f"   take 1: NOT stopped - FAIL ({x.shape} after {time.time() - t0:.1f} s)", flush=True)
        except KeyboardInterrupt:
            print(f"   take 1: stopped after {time.time() - t0:.1f} s (asked at {after} s) - OK", flush=True)
        pd.CANCEL = None
        t0 = time.time()
        try:
            x = pd.record_array(seconds)
            print(f"   take 2: OK {x.shape} in {time.time() - t0:.1f} s", flush=True)
        except SystemExit as e:
            print(f"   take 2: ERROR after {time.time() - t0:.1f} s: {e} - FAIL", flush=True)
    finally:
        pd.CANCEL = None
        sim.kill()


run("ok", 2)
run("leftover", 1)
run("stalls", 1)
run("leak", 6)
if hasattr(pd, "CANCEL"):
    run_cancel()
