#!/usr/bin/env python3
"""The host side of the warm process (warm.py in teleops_humble): start it, hand it a run, show the
run's output (through colorize.py) and pass Ctrl-C on, or end it.

    warm_client.py status                       is it up? which models are loaded?
    warm_client.py run [--load] -- PROG ARGS    a run (with --load: start it if needed + only load)
    warm_client.py alive                        exit 0 when the warm process is up
    warm_client.py unload                       end it (frees the memory / VRAM)
Options: --engine "sudo -n podman"  --container teleops_humble   (as humble.sh picks them)."""
import argparse
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "data", "warm")
REQ, PIDF, STATE, LOG, MODELS, KEYS = (os.path.join(DIR, n) for n in
                                       ("request.json", "pid", "state", "run.log", "models", "keys"))
NOT_CODE = {"data", "media", "weights", "pretrained_models", "saved_stream_images", ".git", "__pycache__"}


def say(msg, detail=False):
    """In the pipeline's look (colorize.py) when the launcher asked for colours, else plain."""
    try:
        sys.path.insert(0, HERE)
        import colorize
        if os.environ.get("TELEOPS_COLOR") == "1":
            kind = "warn" if msg.startswith("!! ") else None
            colorize.out("Loader", msg[3:] if kind else msg, kind, detail=detail)
            return
    except Exception:
        pass
    if not detail:
        print(f"[warm] {msg}", flush=True)


def forward_keys(stop):
    """The terminal RC with the models loaded: the program runs in the model server (its stdin is not
    this terminal), so this terminal's keys - one at a time, not echoed, Ctrl-C still a signal - go
    into data/warm/keys, which rc.py reads there."""
    import termios
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    new = termios.tcgetattr(fd)
    new[3] &= ~(termios.ICANON | termios.ECHO)
    new[6][termios.VMIN], new[6][termios.VTIME] = 1, 0
    termios.tcsetattr(fd, termios.TCSANOW, new)
    try:
        while not stop.is_set():
            if select.select([fd], [], [], 0.2)[0]:
                b = os.read(fd, 1)
                if not b:
                    return
                with open(KEYS, "ab") as f:
                    f.write(b)
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)


class Warm:
    def __init__(self, engine, container):
        self.eng, self.ct = shlex.split(engine), container

    def ex(self, *cmd, quiet=True):
        # own session: the terminal's Ctrl-C is for the run, not for these helpers (a `kill -0` killed by it
        # read as "the model server stopped")
        return subprocess.run(self.eng + ["exec", self.ct] + list(cmd), capture_output=quiet,
                              start_new_session=True).returncode

    def code_changed(self):
        """A .py file of ~/teleops newer than the running model server (its loaded classes are the old code)
        -> that file, else None."""
        try:
            t0 = os.path.getmtime(PIDF)
        except OSError:
            return None
        for root, dirs, files in os.walk(HERE):
            dirs[:] = [d for d in dirs if d not in NOT_CODE]
            for f in files:
                p = os.path.join(root, f)
                if f.endswith(".py") and os.path.getmtime(p) > t0:
                    return os.path.relpath(p, HERE)
        return None

    def refresh(self):
        """Code changed since the models were loaded: a new model server (the run loads them again, once)."""
        changed = self.code_changed() if self.pid() else None
        if not changed:
            return True
        say(f"!! Code changed since the models were loaded ({changed}) - loading them again")
        self.unload(quiet=True)
        return self.start()

    def pid(self):
        try:
            p = open(PIDF).read().strip()
        except OSError:
            return None
        return p if p and self.ex("kill", "-0", p) == 0 else None

    def state(self):
        try:
            return open(STATE).read().strip()
        except OSError:
            return "?"

    def models(self):
        try:
            return [l.strip() for l in open(MODELS) if l.strip()]
        except OSError:
            return []

    def start(self):
        if self.pid():
            return True
        os.makedirs(DIR, exist_ok=True)                  # ours (the host user): requests can be written
        for f in (PIDF, STATE):
            try:
                os.remove(f)
            except OSError:
                pass
        subprocess.run(self.eng + ["exec", "-d", "-e", "TELEOPS_WARM_DAEMON=1", "-w", "/opt/teleops", self.ct,
                                   "bash", "-c", "source /opt/ros/humble/setup.bash; "
                                   "exec python3 warm.py >> /opt/teleops/data/warm/daemon.log 2>&1"],
                       check=False, capture_output=True)      # (podman prints the exec id)
        for _ in range(100):
            if self.pid() and self.state() == "idle":
                say(f"Model server started (pid {self.pid()})", detail=True)
                return True
            time.sleep(0.2)
        say("!! The model server did not start (see ~/teleops/data/warm/daemon.log)")
        return False

    def signal(self, sig="INT"):
        p = self.pid()
        if p:
            self.ex("kill", f"-{sig}", p)

    def run(self, prog, argv):
        pid = self.pid()
        if not pid:
            say("!! Nothing loaded - run ./rover.sh load ... first")
            return 2
        if self.state() != "idle":
            say("!! The loaded models are busy with another run - one at a time")
            return 2
        rid = f"{int(time.time() * 1000)}"
        open(KEYS, "wb").close()                         # this run's terminal keys only (rc.py reads them)
        color = os.environ.get("TELEOPS_COLOR") == "1" and os.path.isfile(os.path.join(HERE, "colorize.py"))
        env = {k: os.environ[k] for k in ("TELEOPS_RUN_DIR", "TELEOPS_MIC_SAID") if os.environ.get(k)}   # this run's
                                                         # folder; the launcher said the microphone already
        if color:
            env["TELEOPS_COLORIZE"] = "1"                # the run may send colorize.py its @@STAT lines (status box)
        tmp = REQ + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"id": rid, "prog": prog, "argv": argv, "env": env}, f)
        os.replace(tmp, REQ)
        for _ in range(100):                             # the warm process picks it up
            if self.state() == f"running {rid}":
                break
            time.sleep(0.1)
        else:
            say("!! The model server did not answer")
            return 2
        stops = {"n": 0}

        def on_int(*_):                                  # Ctrl-C: for the program in the warm process
            self.signal("INT")

        def on_hup(*_):                                  # terminal / ssh gone: stop the run, keep the models
            stops["n"] += 1
            self.signal("INT")
        signal.signal(signal.SIGINT, on_int)
        signal.signal(signal.SIGHUP, on_hup)
        signal.signal(signal.SIGTERM, on_hup)
        view = subprocess.Popen([sys.executable, os.path.join(HERE, "colorize.py")],
                                stdin=subprocess.PIPE, text=True) if color else None
        kstop = threading.Event()                        # the terminal RC: this terminal's keys -> the run
        keys = threading.Thread(target=forward_keys, args=(kstop,), daemon=True) if sys.stdin.isatty() else None
        if keys:
            keys.start()
        try:
            rc = self._follow(rid, view, stops)
        finally:
            kstop.set()
            if keys:
                keys.join(timeout=1)                     # the terminal back to normal
        if view:
            view.stdin.close()
            view.wait()
        return rc

    def _follow(self, rid, view, stops):
        """The run's log -> the console until its @@WARM-END line -> its exit code."""
        rc, t_hup, t_alive = None, 0.0, time.time()
        with open(LOG, errors="replace") as f:
            while rc is None:
                line = f.readline()
                if not line:
                    if stops["n"] and time.time() - t_hup > 5:   # still running after a HUP: again
                        t_hup = time.time()
                        self.signal("INT")
                    if time.time() - t_alive > 2.0:              # every 2 s, not every 0.1 s (a podman exec each)
                        t_alive = time.time()
                        if not self.pid():
                            say("!! The model server stopped during the run")
                            rc = 1
                            break
                    time.sleep(0.1)
                    continue
                if line.startswith(f"@@WARM-END {rid} "):
                    rc = int(line.split()[-1])
                    break
                if view:
                    view.stdin.write(line)
                    view.stdin.flush()
                else:
                    sys.stdout.write(line)
                    sys.stdout.flush()
        return rc

    def unload(self, quiet=False):
        p = self.pid()
        if not p:
            if not quiet:
                say("Nothing loaded")
            return 0
        models = ", ".join(self.models()) or "no models"
        self.signal("TERM")
        for _ in range(50):
            if not self.pid():
                break
            time.sleep(0.2)
        if self.pid():
            self.signal("KILL")
        say(f"Unloaded {models} - memory and VRAM are free", detail=quiet)
        return 0


def main():
    argv = sys.argv[1:]                              # ours before "--", the program + its args after
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    ours = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "run", "alive", "unload"])
    ap.add_argument("--load", action="store_true", help="run: start the warm process if needed, only load")
    ap.add_argument("--start", action="store_true", help="run: start the warm process if needed, then the run in it")
    ap.add_argument("--engine", default="sudo -n podman")
    ap.add_argument("--container", default="teleops_humble")
    a = ap.parse_args(ours)
    w = Warm(a.engine, a.container)
    if a.action == "alive":
        return 0 if w.pid() else 1
    if a.action == "status":
        p = w.pid()
        if not p:
            say("Nothing loaded")
        else:
            ms = w.models()
            say(f"Model server {'busy (a run is going)' if w.state().startswith('running') else 'ready'}"
                + (f"  ·  {len(ms)} model(s) loaded:" if ms else "  ·  no models loaded yet"))
            for m in ms:
                say(f"  {m}")
        return 0
    if a.action == "unload":
        return w.unload()
    if not rest:
        say("!! run: which program?")
        return 2
    prog, argv = rest[0], rest[1:]
    if not w.refresh():                              # code changed since the models were loaded
        return 2
    if a.load or a.start:
        if not w.start():
            return 2
    if a.load:
        argv = argv + ["--preload"]
    return w.run(prog, argv)


if __name__ == "__main__":
    sys.exit(main())
