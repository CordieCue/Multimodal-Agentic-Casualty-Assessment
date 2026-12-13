"""In-place countdowns for the console. colorize.py draws one countdown on ONE line (8 -> 7 -> ... -> 1);
without it each tick is a line of its own.

    countdown(8, "Listening", tag="audio")                    blocks for 8 s
    start(5, "Act in", tag="motor", stop=event)               the same in a thread (stop: ends it early)
    start(8, "Listening", until=done, end_text=lambda: text)  after 1, waits for `done` (the real end), then
                                                              prints end_text (a callable: read at the end)
    stop: anything with is_set() / wait(timeout) (an Event); stopped_text may be a callable too

Protocol (stdout, when it is a pipe - colorize.py, the warm process' log):
                    @@CD <tag> <id> <label> <n>   every second
                    @@CD-END <tag> <id> <text>    at the end (end_text, or stopped_text when stopped)
Straight on a terminal (no colorize): the same, drawn in place as plain text."""
import itertools
import sys
import threading
import time

_ids = itertools.count(1)


def _say(line, end=False):
    if sys.stdout.isatty():                              # plain: one line, redrawn
        _, tag, _, rest = line.split(" ", 3)
        sys.stdout.write(f"\r\033[2K[{tag}] {rest}" + ("\n" if end else ""))
        sys.stdout.flush()
    else:
        print(line, flush=True)


def countdown(seconds, label, tag="audio", stop=None, end_text=None, stopped_text=None, until=None):
    cid = f"{tag}{next(_ids)}"
    n = max(1, int(round(seconds)))
    t_end = time.monotonic() + seconds
    stopped = False
    try:
        for left in range(n, 0, -1):
            _say(f"@@CD {tag} {cid} {label} {left}")
            wait = max(0.0, t_end - (left - 1) - time.monotonic())   # the next whole second before the end
            if stop is not None:
                if stop.wait(wait):
                    stopped = True
                    break
            else:
                time.sleep(wait)
        if until is not None and not stopped:
            until.wait()                                 # e.g. the recording really ended
            stopped = stop is not None and stop.is_set() # ... or failed (stop set before until)
    finally:
        if callable(end_text):
            end_text = end_text()
        if callable(stopped_text):                       # (teleops 2026-10-21: why it stopped, read at the end)
            stopped_text = stopped_text()
        text = (stopped_text if stopped and stopped_text else end_text) or f"{label} - done"
        _say(f"@@CD-END {tag} {cid} {text}", end=True)
    return not stopped


def start(seconds, label, tag="audio", stop=None, end_text=None, stopped_text=None, delay=0.0, until=None):
    """countdown() in a thread, after `delay` seconds (e.g. the length of a spoken prompt)."""
    def run():
        if delay > 0 and (stop.wait(delay) if stop is not None else time.sleep(delay)):
            return                                            # stopped before it began
        countdown(seconds, label, tag, stop, end_text, stopped_text, until)
    t = threading.Thread(target=run, name=f"countdown-{tag}", daemon=True)
    t.start()
    return t
