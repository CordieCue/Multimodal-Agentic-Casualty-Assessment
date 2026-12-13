#!/usr/bin/env python3
"""
record8.py -- plug-and-play recorder for the 8-microphone Pico I2S array.

Plug the Pico into USB, then:

    python3 record8.py                           # 10 s -> rec.wav
    python3 record8.py --seconds 30 --out take1.wav
    python3 record8.py --identify                # rub Mic 1..8 in turn to confirm labels

The Pico must already have mic8.py installed. This script does not inspect or
copy a local mic8.py. Close Thonny or anything else using the Pico's serial port.
Needs: pip install pyserial numpy

The WAV has 8 channels (24-bit, 16 kHz) in mic order -- channel N is Mic N:

  WAV channel (index)   Mic     DOUT (SD) to   Pico pin
  1 (0)                 Mic 1   GP2            4
  2 (1)                 Mic 2   GP3            5
  3 (2)                 Mic 3   GP4            6
  4 (3)                 Mic 4   GP5            7
  5 (4)                 Mic 5   GP6            9
  6 (5)                 Mic 6   GP7            10
  7 (6)                 Mic 7   GP8            11
  8 (7)                 Mic 8   GP9            12

  Every mic also: SCK (BCLK) -> GP10 pin 14,  WS (LRCL) -> GP11 pin 15,
                  L/R (SEL) -> GND,  VDD -> 3V3(OUT) pin 36,  GND -> GND pin 38

The first 0.5 s after the clock starts is the mics' start-up burst; it is
recorded and discarded, so the file holds exactly --seconds of clean audio.
"""

import argparse
import hashlib
import os
import struct
import sys
import time
import wave

import numpy as np
import serial
import serial.tools.list_ports

HERE = os.path.dirname(os.path.abspath(__file__))
PICO_FILE = "mic8.py"
MAGIC = b"\xa5MIC8I2S"
END = b"\xa5DONE"
NUM_MICS = 8
STARTUP_S = 0.5
ON_STREAM = None   # teleops 2026-11-04: fn(t) - the stream has started; its KEPT audio (after the STARTUP_S burst)
                   #   begins at t (time.monotonic()). Called from the read loop: it must return at once.
CANCEL = None   # teleops 2026-10-21 (the casualty flow): a threading.Event; set -> the take being streamed stops
                #   like a Ctrl-C (the Pico is told to stop, what came so far is delivered, grab() raises KeyboardInterrupt)
FULL_SCALE = float(1 << 23)
PICO_PIN = {0: 1, 2: 4, 3: 5, 4: 6, 5: 7, 6: 9, 7: 10, 8: 11, 9: 12, 10: 14, 11: 15}
POWERS = 1 << np.arange(23, -1, -1, dtype=np.int64)    # MSB first
MISSING_MICS = {7}      # teleops 2026-10-20: Mic 7 (GP8) is not fitted on purpose - silent, not a fault


# --------------------------------------------------------------------------
# Serial / raw REPL
# --------------------------------------------------------------------------
def find_port():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2E8A:                             # Raspberry Pi RP2040/RP2350
            return p.device
    raise SystemExit("no Pico found on USB -- plug it in, or pass --port")


def open_port(port, wait=10.0):
    deadline = time.time() + wait
    while True:
        try:
            return serial.Serial(port, 115200, timeout=1.0, write_timeout=2.0, exclusive=True)
        except serial.SerialException as err:
            if time.time() < deadline and os.path.exists(port):   # teleops: busy a moment (the last take
                time.sleep(0.5)                                   # still closing it) -> wait, then fail
                continue
            raise SystemExit("cannot open %s -- close Thonny / mpremote / screen and "
                             "retry (%s)" % (port, err))


def sread(ser, n):
    try:
        return ser.read(n)
    except serial.SerialException as err:
        if not os.path.exists(ser.port):
            raise SystemExit("%s disappeared: the Pico reset or was unplugged (%s)"
                             % (ser.port, err))
        raise SystemExit("%s: another program is using the port (%s)" % (ser.port, err))


def swrite(ser, data):
    """ser.write that fails instead of blocking forever when the Pico stops reading (teleops)."""
    try:
        return ser.write(data)
    except serial.SerialTimeoutException:
        raise SystemExit("%s: the Pico does not accept input (it is stuck) -- unplug and replug it"
                         % ser.port)
    except serial.SerialException as err:
        raise SystemExit("%s: write failed, the Pico reset or was unplugged (%s)" % (ser.port, err))


def leave_repl(ser):
    """Stop the Pico and leave the raw REPL; never raises (used in finally blocks) (teleops)."""
    try:
        ser.write(b"\r\x03\x03\r\x02")
    except (serial.SerialException, OSError):
        pass


def expect(ser, token, timeout=5.0, seed=b""):
    deadline = time.time() + timeout
    buf = bytearray(seed)
    while token not in buf:
        if time.time() > deadline:
            raise SystemExit("timeout waiting for %r from the Pico; got %r"
                             % (token, bytes(buf[-200:])))
        buf += sread(ser, max(1, ser.in_waiting))
    return bytes(buf)


def drain(ser, quiet_s=0.3, max_s=12.0):
    """Read and drop what the Pico still sends (e.g. the rest of an old stream) until it is quiet for
    quiet_s (teleops: was sleep(0.2) + reset_input_buffer(), which left a running stream's bytes behind)."""
    end = last = time.time()
    end += max_s
    while time.time() < end:
        n = ser.in_waiting
        if n:
            sread(ser, n)
            last = time.time()
        elif time.time() - last >= quiet_s:
            return
        else:
            time.sleep(0.02)
    raise SystemExit("%s: the Pico keeps sending and ignores Ctrl-C -- unplug and replug it" % ser.port)


def repl_enter(ser, tries=2):
    """The raw REPL after a soft reset. teleops 2026-10-21: retried once - the second take of a run got the friendly
    REPL echoing junk instead of "soft reboot" (it never entered the raw REPL); back to the plain prompt (Ctrl-C,
    Ctrl-B) and from the start again, instead of losing the take."""
    for k in range(1, tries + 1):
        try:
            return _repl_enter(ser)
        except SystemExit as e:
            if k == tries:
                raise
            print("[verbal] !! the Pico did not enter the raw REPL (%s) - trying again" % str(e)[:160], flush=True)
            leave_repl(ser)                              # ^C ^C, ^B: the plain prompt, the junk line dropped
            time.sleep(0.5)


def _repl_enter(ser):
    swrite(ser, b"\r\x03\x03")                           # stop anything running
    drain(ser)                                           # teleops: everything it still sends goes first
    swrite(ser, b"\r\x01")                               # raw REPL
    expect(ser, b"raw REPL; CTRL-B to exit\r\n>")
    swrite(ser, b"\x04")                                 # teleops: soft reset, as mpremote / pyboard.py do:
    got = expect(ser, b"soft reboot\r\n", 10.0)          # PIO, DMA, heap and mic8 fresh for every take
    rest = got[got.index(b"soft reboot\r\n") + len(b"soft reboot\r\n"):]
    expect(ser, b"raw REPL; CTRL-B to exit\r\n>", 10.0, rest)


def repl_exec(ser, code):
    swrite(ser, code.encode() + b"\x04")
    ack = expect(ser, b"OK")
    return ack[ack.index(b"OK") + 2:]


def repl_run(ser, code, timeout=10.0):
    """Run short code, return what it printed; raise if it raised."""
    out = expect(ser, b"\x04>", timeout, repl_exec(ser, code))
    stdout, _, stderr = out[:out.index(b"\x04>")].partition(b"\x04")
    if stderr.strip():
        raise SystemExit("Pico raised:\n%s" % stderr.decode("utf-8", "replace").strip())
    return stdout.decode("utf-8", "replace").strip()


def sync_firmware(ser):
    """Copy mic8.py to the Pico if it is missing or differs."""
    try:
        with open(os.path.join(HERE, PICO_FILE), "rb") as f:
            data = f.read()
    except OSError as err:
        raise SystemExit("%s must be next to record8.py (%s)" % (PICO_FILE, err))
    want = hashlib.sha256(data).hexdigest()
    digest = ("import hashlib, binascii\n"
              "try:\n"
              "    f = open(%r, 'rb')\n"
              "    print(binascii.hexlify(hashlib.sha256(f.read()).digest()).decode())\n"
              "    f.close()\n"
              "except OSError:\n"
              "    print('missing')\n")
    if repl_run(ser, digest % PICO_FILE) == want:
        return
    tmp = "mic8.tmp"
    repl_run(ser, "f = open(%r, 'wb')" % tmp)
    for i in range(0, len(data), 256):
        repl_run(ser, "f.write(%r)" % data[i:i + 256])
    repl_run(ser, "f.close()")
    if repl_run(ser, digest % tmp) != want:
        raise SystemExit("copying %s to the Pico failed verification; run again" % PICO_FILE)
    repl_run(ser, "import os\n"
                  "try:\n"
                  "    os.remove(%r)\n"
                  "except OSError:\n"
                  "    pass\n"
                  "os.rename(%r, %r)\n" % (PICO_FILE, tmp, PICO_FILE))
    print("copied %s to the Pico" % PICO_FILE)


def load_firmware(ser):
    """Import mic8 fresh and check the configuration it reports."""
    out = repl_run(ser, "import sys\nsys.modules.pop('mic8', None)\n"
                        "import mic8\nmic8.info()")
    mics, base, sck, ws, rate, fs_actual = out.splitlines()[-1].split()
    cfg = dict(mics=int(mics), base=int(base), sck=int(sck), ws=int(ws),
               rate=int(rate), fs_actual=float(fs_actual))
    if cfg["mics"] != NUM_MICS:
        raise SystemExit("mic8.py reports %d mics, expected %d" % (cfg["mics"], NUM_MICS))
    if abs(cfg["fs_actual"] - cfg["rate"]) > 0.5:
        print("warning: the Pico's real sample rate is %.3f Hz, not %d"
              % (cfg["fs_actual"], cfg["rate"]))
    return cfg


# --------------------------------------------------------------------------
# Stream decoding
# --------------------------------------------------------------------------
def decode(block, frames):
    """32 bytes per frame -> signed 24-bit samples, (frames, 8), column m = Mic m+1.

    Byte t of a frame holds the 8 data lines at SCK cycle t, bit m = GP(2+m).
    I2S puts the MSB one cycle after WS changes, so cycles 1..24 are the sample.
    """
    raw = np.frombuffer(block, dtype=np.uint8).reshape(frames, 32)
    bits = np.unpackbits(raw, axis=1, bitorder="little").reshape(frames, 32, 8)
    s = np.transpose(bits[:, 1:25, :], (0, 2, 1)).astype(np.int64) @ POWERS
    return np.where(s >= 1 << 23, s - (1 << 24), s)


def to_pcm24(samples):
    """(frames, 8) signed ints -> interleaved little-endian 24-bit bytes."""
    s = np.ascontiguousarray(samples, dtype="<i4")
    return s.view(np.uint8).reshape(len(s), s.shape[1], 4)[:, :, :3].tobytes()


class _Reader:
    def __init__(self, ser, carry, deadline=None):
        self.ser = ser
        self.buf = bytearray(carry)
        self.deadline = deadline

    def read(self, n):
        while len(self.buf) < n:
            if self.deadline and time.time() > self.deadline:
                raise SystemExit("the Pico stream did not end in time -- unplug and replug the Pico")
            got = sread(self.ser, n - len(self.buf))
            if not got:
                raise SystemExit("the Pico stopped sending mid-recording")
            self.buf += got
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


def capture(ser, seconds, on_block):
    """Record `seconds` of clean audio, handing (frames, 8) blocks to on_block.

    Returns (frames delivered, stalls flag, interrupted).
    """
    buf = bytearray(repl_exec(ser, "mic8.stream(%r)" % (float(seconds) + STARTUP_S)))
    deadline = time.time() + 15.0
    while MAGIC not in buf:
        if b"\x04>" in buf:                             # finished without streaming
            err = bytes(buf[:buf.index(b"\x04>")]).partition(b"\x04")[2]
            raise SystemExit("Pico raised:\n%s" % err.decode("utf-8", "replace").strip())
        if time.time() > deadline:
            raise SystemExit("timeout waiting for the Pico to start recording")
        buf += sread(ser, max(1, ser.in_waiting))
    if ON_STREAM is not None:                           # teleops 2026-11-04: when the kept audio really starts
        try:
            ON_STREAM(time.monotonic() + STARTUP_S)
        except Exception:
            pass

    r = _Reader(ser, buf[buf.index(MAGIC) + len(MAGIC):],
                deadline=time.time() + float(seconds) + STARTUP_S + 10.0)   # teleops: never endless
    rate, chunk, n_chunks, mics, base = struct.unpack("<5I", r.read(20))
    if mics != NUM_MICS:
        raise SystemExit("stream says %d mics, expected %d" % (mics, NUM_MICS))
    raw = []                                            # teleops: only READ while the Pico streams; the
    try:                                                # decoding (numpy) comes after, so a busy host
        for _ in range(n_chunks):                       # (GPU processing the last take) never falls behind
            if CANCEL is not None and CANCEL.is_set():  # teleops: the casualty flow stopped this take
                raise KeyboardInterrupt
            raw.append(r.read(chunk * 32))
    except KeyboardInterrupt:
        swrite(ser, b"\r\x03\x03")                       # stop the Pico
        return _deliver(raw, chunk, rate, seconds, on_block), 0, True

    trailer = r.read(len(END) + 4)
    if not trailer.startswith(END):
        raise SystemExit("stream desynced (bad trailer) -- unplug and replug the Pico")
    stalls = struct.unpack("<I", trailer[len(END):])[0]
    done = expect(ser, b"\x04>", 5.0, bytes(r.buf))
    err = done[:done.index(b"\x04>")].partition(b"\x04")[2]
    if err.strip():
        raise SystemExit("Pico raised:\n%s" % err.decode("utf-8", "replace").strip())
    return _deliver(raw, chunk, rate, seconds, on_block), stalls, False


def _deliver(raw, chunk, rate, seconds, on_block):
    """The raw chunks -> on_block((frames, 8)), the start-up burst dropped, `seconds` kept (teleops)."""
    skip = int(round(STARTUP_S * rate))
    wanted = int(round(seconds * rate))
    delivered = 0
    for block in raw:
        s = decode(block, chunk)
        drop = min(skip, len(s))
        skip -= drop
        s = s[drop:wanted - delivered + drop]
        if len(s):
            on_block(s)
            delivered += len(s)
    return delivered


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def print_map(cfg):
    print("channel  mic     DOUT   Pico pin")
    for m in range(NUM_MICS):
        gp = cfg["base"] + m
        print("   %d     Mic %d   GP%-2d   %d" % (m + 1, m + 1, gp, PICO_PIN.get(gp, -1)))


def record(ser, cfg, seconds, path):
    rate = cfg["rate"]
    n = 0
    s1 = np.zeros(NUM_MICS)
    s2 = np.zeros(NUM_MICS)
    lo = np.full(NUM_MICS, 1 << 24, dtype=np.int64)
    hi = np.full(NUM_MICS, -(1 << 24), dtype=np.int64)

    with wave.open(path, "wb") as w:
        w.setnchannels(NUM_MICS)
        w.setsampwidth(3)
        w.setframerate(rate)

        def on_block(s):
            nonlocal n, s1, s2, lo, hi
            w.writeframes(to_pcm24(s))
            x = s / FULL_SCALE
            n += len(s)
            s1 += x.sum(axis=0)
            s2 += (x * x).sum(axis=0)
            lo = np.minimum(lo, s.min(axis=0))
            hi = np.maximum(hi, s.max(axis=0))

        print("recording %.1f s ... (Ctrl-C stops early and keeps what was recorded)" % seconds)
        frames, stalls, interrupted = capture(ser, seconds, on_block)

    if interrupted:
        print("stopped early")
    if stalls:
        print("WARNING: the Pico's buffer overflowed -- samples were dropped; "
              "the computer didn't read fast enough")
    print("wrote %s: %.2f s, %d channels, 24-bit, %d Hz" % (path, frames / rate, NUM_MICS, rate))
    if not n:
        return 1
    rms = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
    bad = 0
    for m in range(NUM_MICS):
        gp = cfg["base"] + m
        if lo[m] == hi[m]:
            if m + 1 in MISSING_MICS:                   # teleops: expected
                print("  ch%d  Mic %d (GP%d): not fitted (expected)" % (m + 1, m + 1, gp))
                continue
            bad += 1
            print("  ch%d  Mic %d (GP%d): NO AUDIO -- every sample is %d  <-- check this mic"
                  % (m + 1, m + 1, gp, lo[m]))
        else:
            print("  ch%d  Mic %d (GP%d): %6.1f dBFS" % (m + 1, m + 1, gp,
                                                     20 * np.log10(rms[m] + 1e-12)))
    return 1 if bad else 0


def band_levels(x, rate, pct):
    """1-6 kHz energy per channel at the given frame percentile, dB."""
    n, hop = 512, 256
    count = (len(x) - n) // hop + 1
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    seg = (x[idx] - x.mean(axis=0)) * np.hanning(n)[None, :, None]
    spec = np.abs(np.fft.rfft(seg, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / rate)
    e = spec[:, (f >= 1000) & (f <= 6000), :].sum(axis=1)
    return 10 * np.log10(np.percentile(e, pct, axis=0) + 1e-30)


def grab(ser, seconds):
    blocks = []
    _, stalls, interrupted = capture(ser, seconds, blocks.append)
    if interrupted:
        raise KeyboardInterrupt
    if stalls:                                          # teleops: was dropped silently
        print("[verbal] !! WARNING: the Pico's buffer overflowed (%d) -- samples were dropped" % stalls,
              flush=True)
    if not blocks:                                      # teleops: np.concatenate([]) raised ValueError
        raise SystemExit("the Pico sent no audio")
    return np.concatenate(blocks).astype(np.float64) / FULL_SCALE


def record_array(n: int) -> np.ndarray:
    """Record `n` seconds and return normalized audio as an (8, T) ndarray.

    The returned array is float64 with one row per microphone and one column
    per sample. Values are normalized to approximately [-1, 1).
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer number of seconds")
    if n <= 0:
        raise ValueError("n must be > 0")

    port = find_port()
    with open_port(port) as ser:
        try:
            repl_enter(ser)
            load_firmware(ser)
            audio = grab(ser, int(n))
        finally:
            leave_repl(ser)                  # stop, leave raw REPL (never masks the real error)

    return audio.T


def identify(ser, cfg):
    rate = cfg["rate"]
    print("Rub each mic's sound hole when asked; the channel that jumps must be that mic.")
    input("\nKeep quiet near the array, then press Enter (2 s baseline) ")
    base = band_levels(grab(ser, 2.0), rate, 50)
    wrong = []
    for m in range(NUM_MICS):
        gp = cfg["base"] + m
        if m + 1 in MISSING_MICS:                       # teleops: not fitted, nothing to rub
            print("\nMic %d (GP%d): not fitted - skipped" % (m + 1, gp))
            continue
        while True:
            input("\nMic %d (DOUT on GP%d, pin %d): press Enter, then rub its sound "
                  "hole for 3 s " % (m + 1, gp, PICO_PIN.get(gp, -1)))
            rise = band_levels(grab(ser, 3.0), rate, 90) - base
            order = np.argsort(rise)[::-1]
            best, second = int(order[0]), int(order[1])
            print("  rise dB: " + "  ".join(("[ch%d %+.0f]" if c == m else "ch%d %+.0f")
                                             % (c + 1, rise[c]) for c in range(NUM_MICS)))
            if rise[best] < 10:
                msg, ok = "no channel rose 10 dB -- rub harder, or this mic isn't working", False
            elif best != m:
                msg, ok = ("channel %d jumped, not %d: the mic you rubbed is wired to GP%d"
                           % (best + 1, m + 1, cfg["base"] + best)), False
            elif rise[m] - rise[second] < 3:
                msg, ok = "unclear, channel %d nearly as loud -- rub right on the hole" % (second + 1), False
            else:
                msg, ok = "OK: Mic %d is channel %d" % (m + 1, m + 1), True
            print("  " + msg)
            if ok or input("  [r] retry, Enter to go on: ").strip().lower() != "r":
                break
        if not ok:
            wrong.append(m + 1)
    print("\nall 8 mics confirmed in channel order" if not wrong
          else "\nnot confirmed: Mic %s" % ", ".join(map(str, wrong)))
    return 1 if wrong else 0


def main():
    ap = argparse.ArgumentParser(
        description="Record the 8-mic Pico array to a WAV (channel N = Mic N)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default="rec.wav")
    ap.add_argument("--identify", action="store_true",
                    help="rub each mic in turn to confirm labels and wiring")
    ap.add_argument("--port", default=None)
    args = ap.parse_args()
    if args.seconds <= 0:
        ap.error("--seconds must be > 0")
    if args.identify and not sys.stdin.isatty():
        ap.error("--identify needs a terminal to prompt in")

    port = args.port or find_port()
    with open_port(port) as ser:
        try:
            repl_enter(ser)
            cfg = load_firmware(ser)
            print("Pico on %s, %d mics, %d Hz" % (port, cfg["mics"], cfg["rate"]))
            print_map(cfg)
            print()
            status = identify(ser, cfg) if args.identify else record(ser, cfg, args.seconds, args.out)
        except KeyboardInterrupt:
            print("\ncancelled")
            status = 1
        finally:
            leave_repl(ser)                             # stop, leave raw REPL
    sys.exit(status)


if __name__ == "__main__":
    main()
