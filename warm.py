#!/usr/bin/env python3
"""The warm process: keeps the models loaded between runs (./rover.sh load ... / teleops / unload).

Runs detached in teleops_humble (started by warm_client.py). It waits for requests in
data/warm/request.json = {"id", "prog", "argv"}: a `load` is a run with --preload (only the models),
a `teleops` run is the normal program - in THIS process, so the models loaded before are reused
(warm_cache). Each run's output goes to data/warm/run.log (warm_client.py shows it), ending with the
line "@@WARM-END <id> <exit code>". After every run: its HTTP servers, cameras, video and ROS are
closed, so the next run starts clean; the models stay. Ctrl-C (SIGINT, sent by the client) belongs to
the running program; SIGTERM (./rover.sh unload) ends the process and frees the memory / VRAM."""
import importlib
import json
import os
import signal
import sys
import time
import traceback

os.environ["TELEOPS_WARM_DAEMON"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DIR = os.path.join(HERE, "data", "warm")
REQ, PIDF, STATE, LOG, MODELS = (os.path.join(DIR, n) for n in
                                 ("request.json", "pid", "state", "run.log", "models"))
RELOAD = ["checks", "rc", "report", "loader", "Trauma_Thread", "audio_tests", "Audio_Thread"]   # fresh per run
                                                 # (rc: the terminal keys; report: the REPORT lines, 2026-10-22)
import warm_cache  # noqa: E402  (once: it holds the models)


def write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def cleanup():
    """What a run opened must not outlive it here (ports, cameras, the video, ROS)."""
    warm_cache.close_tracked()
    try:
        import checks
        checks.close_media()
    except Exception:
        pass
    reset_ros()


def reset_ros():
    """ROS for the next run: shut down what is still up AND drop a DEAD default context. A Ctrl-C shuts the
    context down from rclpy's own signal handler, but it stays rclpy's default: the next run's rclpy.ok() is then
    False and its rclpy.init() raises "Context.init() must only be called once" (2026-10-21; it was
    `if rclpy.ok(): rclpy.shutdown()`, which left exactly that dead context behind)."""
    if "rclpy" not in sys.modules:
        return
    try:
        import rclpy
        rclpy.try_shutdown()        # Humble (rclpy/utilities.py): shuts a live default context down, and drops
                                    # the default when it is not ok - a fresh one is made by the next rclpy.init()
    except Exception as e:
        print(f"[warm] !! ROS reset: {e!r}", flush=True)


class CurrentStderr:
    """A log handler's stream that is always the current sys.stderr (the run's log, or the daemon log)."""
    def write(self, s):
        return sys.stderr.write(s)

    def flush(self):
        sys.stderr.flush()


def rebind_logging(stream):
    """Loggers set up during a run (transformers, ...) keep that run's log as their stream, and the log is
    closed after the run: point every console handler at `stream` (CurrentStderr) instead."""
    import logging
    loggers = [logging.getLogger()] + [lg for lg in logging.Logger.manager.loggerDict.values()
                                       if isinstance(lg, logging.Logger)]
    for lg in loggers:
        for h in lg.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) and \
                    h.stream not in (sys.__stdout__, sys.__stderr__):
                h.acquire()
                try:
                    h.stream = stream                 # not setStream(): it flushes the old, closed stream first
                    h.__dict__.pop("flush", None)     # transformers pins flush = <that run's stderr>.flush
                finally:
                    h.release()


def run(prog, argv, rid, env=None):
    env = env or {}                                    # the launcher's TELEOPS_RUN_DIR (this run's folder)
    old_env = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    import run_store
    run_store.reset()
    log = open(LOG, "w", buffering=1)                  # truncated BEFORE the state says "running"
    write(STATE, f"running {rid}")
    sys.stdout.flush()
    sys.stderr.flush()
    fd1, fd2 = os.dup(1), os.dup(2)
    os.dup2(log.fileno(), 1)                           # C-level output (ROS, CUDA) into the run log too
    os.dup2(log.fileno(), 2)
    out, err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log
    rebind_logging(CurrentStderr())
    rc = 0
    try:
        reset_ros()                                    # a dead ROS context of an earlier run: never inherited
        for name in RELOAD:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
        mod = importlib.import_module(prog[:-3] if prog.endswith(".py") else prog)
        sys.argv = [prog] + list(argv)
        try:
            mod.main(list(argv)) if prog.startswith("Audio_Thread") else mod.main()
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except BaseException as e:                     # WarmExit (hard_exit), Ctrl-C, errors
            if type(e).__name__ == "WarmExit":
                rc = e.code
            elif isinstance(e, KeyboardInterrupt):
                print("[warm] stopped (Ctrl-C)", flush=True)
                rc = 130
            else:
                traceback.print_exc()
                rc = 1
    finally:
        end_why = getattr(sys.modules.get("checks"), "WARM_END_WHY", None)   # (checks: reloaded every run)
        for _ in range(3):                             # a Ctrl-C during the clean-up: clean up anyway
            try:
                cleanup()
                break
            except KeyboardInterrupt:
                continue
        write(MODELS, "\n".join(warm_cache.names()))
        rebind_logging(CurrentStderr())               # handlers made during this run: off its log before it closes
        if end_why:                                   # 2026-11-06: its threads must not reach the next run
            print(f"[warm] Models freed: {end_why} - nothing of it goes on into the next run (that one loads "
                  "the models again)", flush=True)
            write(STATE, "ending")                    # before @@WARM-END: the launcher reads it after the run
        print(f"@@WARM-END {rid} {rc}", flush=True)
        sys.stdout, sys.stderr = out, err
        os.dup2(fd1, 1)
        os.dup2(fd2, 2)
        os.close(fd1)
        os.close(fd2)
        log.close()
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        run_store.reset()
        write(STATE, "ending" if end_why else "idle")
    if end_why:                                        # = ./rover.sh unload: the process (and every thread) ends
        sys.stdout.flush()
        os._exit(0)
    return rc


def main():
    os.makedirs(DIR, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))     # ./rover.sh unload: the memory goes with it
    write(PIDF, str(os.getpid()))
    write(STATE, "idle")
    write(MODELS, "")
    print(f"[warm] up, pid {os.getpid()}, waiting for requests in {REQ}", flush=True)
    while True:
        try:
            if os.path.exists(REQ):
                with open(REQ) as f:
                    req = json.load(f)
                os.remove(REQ)
                print(f"[warm] request {req.get('id')}: {req.get('prog')} {' '.join(req.get('argv', []))}",
                      flush=True)
                run(req["prog"], req.get("argv", []), req.get("id", "?"), req.get("env"))
            time.sleep(0.2)
        except KeyboardInterrupt:                      # a Ctrl-C between runs: nothing to stop
            continue
        except Exception:                              # a bad request never ends the warm process
            traceback.print_exc()
            write(STATE, "idle")


if __name__ == "__main__":
    main()
