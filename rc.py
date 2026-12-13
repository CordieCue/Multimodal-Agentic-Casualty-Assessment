"""The pipeline's modes and the terminal RC (teleops 2026-10-20; the vehicle's modes 2026-10-23).

The vehicle's modes (the Gate 3 mock run, 2026-10-23: the mission casualty_orbit6 + the custom ArduRover build;
the RC's CH5 is GUIDED / HOLD / MANUAL; TELEOPS_HOLD_SPEC.md - the middle was LOITER until 16:55 the same day):
    GUIDED    CH5 low: the autonomy drives (the mission: to the casualty, its front view, STANDBY)
    HOLD      CH5 middle: the teleoperator's trigger - the motors stop, the models run (ASSESS). HOLD is also the
              E-STOP (rover_console SPACE / h): since 2026-10-24 EVERY HOLD runs the models (Audio_Thread), also
              one the mission names no casualty for (/mission/assess_target 0)
    MANUAL    CH5 high: the teleoperator drives (the sticks)
Three modes on the pipeline side:
    TRAVEL    the default: driving between casualties, nothing runs. HOLD -> STAND-BY (a new casualty)
    STAND-BY  HOLD: stopped at the casualty; the tasks / the angle's frames run. When they are done the
              pipeline sets the vehicle: GUIDED (no more angles: the mission drives on) or MANUAL (CHANGE)
    CHANGE    MANUAL after a TRAUMA verdict: the rover is driven to the next angle, nothing records;
              HOLD -> STAND-BY (the next angle); GUIDED -> TRAVEL (no more angles: the run closes)
The pipeline sets the vehicle's mode only while it is still in HOLD: a mode the teleoperator chose meanwhile
(MANUAL, GUIDED) is left as it is.

The mode comes from the RC (/mavros/state, via checks.subscribe_mode) AND from the TERMINAL, which is
the master: single keys, no Enter, at any time, whether an RC is connected or not:
    H = HOLD (assess)   G G = GUIDED (twice within 2 s: the rover DRIVES)   M = MANUAL
    Q = quit (= Ctrl-C: once closes the open casualty, twice exits)
Every key is shown as a line under the "RC" badge. With MAVROS up, H / G / M also set the vehicle's mode, so
the rover and the pipeline never disagree (G = the autonomy drives); the vehicle's echo of that change is not a
second event.

    bus = ModeBus(on_mode)              on_mode(new, old, source) on every CHANGE (vehicle-level names)
    bus.attach_vehicle(set_mode)        G / M from the terminal command the rover too
    subscribe_mode(node, topic, bus.vehicle)      the RC (mavros)
    TerminalRC(bus).start()             the keys: the terminal (direct run) or, in the model server, the
                                        keys warm_client.py forwards into data/warm/keys"""
import os
import signal
import sys
import threading
import time
from pathlib import Path

GUIDED = "GUIDED"                                # the vehicle's modes (above)
HOLD = "HOLD"
MANUAL = "MANUAL"
ASSESS = HOLD                                    # the mode that starts a casualty / an angle (the trigger)
KEYS = {"h": HOLD, "g": GUIDED, "m": MANUAL}
CONFIRM = {GUIDED: 2.0}                          # these keys count only when pressed twice within this many s
                                                 # (GUIDED: the autonomy drives off at once - never by one stray key;
                                                 # 2026-10-24, the user)
KEYS_LINE = "H = HOLD (assess)  ·  G G = GUIDED (drives)  ·  M = MANUAL  ·  Q = quit"
HERE = Path(__file__).resolve().parent
WARM_KEYS = HERE / "data" / "warm" / "keys"      # warm_client.py appends the keys typed in its terminal
ESC_GAP_S = 0.1                                  # an escape sequence's characters come together; a lone Esc
                                                 # is forgotten after this (the next key counts again)


class ModeBus:
    """One mode for the pipeline from two sources (the RC and the terminal); only CHANGES go on."""

    def __init__(self, on_mode, start=MANUAL, show=False):
        self.on_mode, self.mode = on_mode, start
        self.set_vehicle = None
        self.vehicle_mode = None                 # the vehicle's own, as /mavros/state says it (None: not heard)
        self.show = show                         # print every change of the vehicle's mode ("Rover mode: A -> B")
        self._lock = threading.Lock()

    def attach_vehicle(self, set_mode):
        self.set_vehicle = set_mode

    def vehicle_start(self, mode):
        """The vehicle's first /mavros/state: its mode is known - no change (nothing starts)."""
        self.vehicle_mode = mode

    def vehicle(self, new, old=None):
        """A mode change reported by the vehicle (/mavros/state: the RC switch, or the echo of ours)."""
        prev, self.vehicle_mode = self.vehicle_mode, new
        if self.show and new != prev:            # the rover's own mode, whoever changed it (also the echo of ours)
            sys.stdout.write(f"[rc] Rover mode: {prev or '?'} -> {new}\n")   # one write: never merged with
            sys.stdout.flush()                                                # another thread's line
        self._change(new, "rc")

    def request(self, new, source="terminal"):
        """The terminal (the master): the pipeline switches now; the vehicle is told too. The mode it is in
        already is no change: said (it used to vanish - 10 G presses during a casualty showed nothing)."""
        if self.set_vehicle is not None:
            try:
                self.set_vehicle(new)
            except Exception as e:
                print(f"[rc] !! could not set the vehicle to {new}: {e}", flush=True)
        if new == self.mode:
            print(f"[rc] already {new} - no change (the pipeline is still busy; it sets GUIDED / MANUAL when it is "
                  f"done)", flush=True)
        self._change(new, source)

    def pipeline(self, new, command=True):
        """The pipeline switches by itself (GUIDED / MANUAL after a casualty / an angle): the vehicle is told
        (command) - only while it is still in ASSESS (HOLD): a mode the teleoperator chose meanwhile (MANUAL,
        GUIDED) is left as it is - and the bus remembers it, so the next H / HOLD is a change again; on_mode is not
        called back."""
        if command and self.set_vehicle is not None and self.vehicle_mode != new:   # (in it already: nothing)
            if self.vehicle_mode not in (None, ASSESS):
                print(f"[rc] the rover is in {self.vehicle_mode} (the teleoperator's) - left as it is, not {new}",
                      flush=True)
            else:
                try:
                    self.set_vehicle(new)
                except Exception as e:
                    print(f"[rc] !! could not set the vehicle to {new}: {e}", flush=True)
        with self._lock:
            self.mode = new

    def _change(self, new, source):
        with self._lock:
            if new == self.mode:
                return
            old, self.mode = self.mode, new
        self.on_mode(new, old, source)


class TerminalRC(threading.Thread):
    """The keys G / M / Q at any time. A terminal: one key, no Enter, not echoed (cbreak; Ctrl-C still
    works); piped input: the characters of each line; in the model server: data/warm/keys."""

    def __init__(self, bus, quit_fn=None):
        super().__init__(daemon=True, name="terminal-rc")
        self.bus, self.quit_fn = bus, quit_fn
        self._saved = None
        self._hinted = False
        self._esc = None                           # inside an escape sequence: {"t", "stage"}
        self._armed = {}                           # a CONFIRM key pressed once: mode -> when
        self._stop = threading.Event()             # the model server: this run's keys end with the run

    def run(self):
        try:
            if os.environ.get("TELEOPS_WARM_DAEMON") == "1":
                self._from_file(WARM_KEYS)
            elif sys.stdin is not None and sys.stdin.isatty():
                self._from_tty()
            elif sys.stdin is not None:
                for line in sys.stdin:                  # piped (tests): every character is a key
                    for ch in line:
                        self.key(ch)
        except Exception as e:
            print(f"[rc] !! terminal keys off: {e}", flush=True)

    def stop(self):
        self._stop.set()
        self.restore()

    def key(self, ch):
        if self._in_escape(ch):                    # an arrow / F-key / mouse-wheel / Alt+key sequence: not a key
            return
        k = ch.strip().lower()
        if not k or self._stop.is_set():
            return
        if k in KEYS:
            mode = KEYS[k]
            if mode in CONFIRM:
                now, first = time.monotonic(), self._armed.pop(mode, None)
                if first is None or now - first > CONFIRM[mode]:
                    self._armed[mode] = now
                    print(f"[rc] {k.upper()} = {mode}: the rover DRIVES - press {k.upper()} again within "
                          f"{CONFIRM[mode]:g} s", flush=True)
                    return
            self._armed.clear()
            print(f"[rc] {k.upper()} -> {mode}", flush=True)
            self.bus.request(mode, "terminal")
        elif k == "q":
            print("[rc] Q -> quit", flush=True)
            if self.quit_fn is not None:
                self.quit_fn()
            else:
                os.kill(os.getpid(), signal.SIGINT)     # = Ctrl-C
        elif k.isprintable() and not self._hinted:   # a wrong letter: the keys, once (control keys: nothing)
            self._hinted = True
            print(f"[rc] keys: {KEYS_LINE}", flush=True)

    def _in_escape(self, ch):
        """True while ch belongs to an escape sequence (2026-10-22: they printed "(got '\\x1b')"): Esc, then
        '[' + parameters + a final letter (arrows, Home / End, PgUp / PgDn, F5+, the mouse wheel), 'O' + one letter
        (F1-F4, some arrows), or one more character (Alt+key). More than ESC_GAP_S after the last one: a new key."""
        now = time.monotonic()
        st = self._esc
        if ch == "\x1b":
            self._esc = {"t": now, "stage": "start"}
            return True
        if st is None or now - st["t"] > ESC_GAP_S:
            self._esc = None
            return False
        st["t"] = now
        if st["stage"] == "start":                 # '[' / 'O' go on; any other character was Alt+<it>
            st["stage"] = {"[": "csi", "O": "ss3"}.get(ch)
            if st["stage"] is None:
                self._esc = None
        elif st["stage"] == "ss3" or "@" <= ch <= "~":   # SS3: one letter; CSI: up to its final byte
            self._esc = None
        return True

    def _from_tty(self):
        import atexit
        import termios
        fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        new[3] &= ~(termios.ICANON | termios.ECHO)      # one key at a time, not echoed; ISIG kept (Ctrl-C)
        new[6][termios.VMIN], new[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSANOW, new)
        atexit.register(self.restore)
        while True:
            b = os.read(fd, 1)
            if not b:
                return
            self.key(b.decode(errors="ignore"))

    def _from_file(self, path):
        """The model server: the keys warm_client.py appends to data/warm/keys during this run."""
        pos = 0
        while not self._stop.is_set():
            try:
                with open(path, "rb") as f:
                    if os.fstat(f.fileno()).st_size < pos:   # emptied for a new run
                        pos = 0
                    f.seek(pos)
                    data = f.read()
                    pos = f.tell()
            except OSError:
                data = b""
            for ch in data.decode(errors="ignore"):
                self.key(ch)
            self._stop.wait(0.05)

    def restore(self):
        """The terminal back to normal (line input, echo)."""
        if self._saved is not None:
            import termios
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, self._saved)
            except Exception:
                pass
            self._saved = None
