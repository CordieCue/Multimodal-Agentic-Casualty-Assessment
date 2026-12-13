"""A fake Pico on a pty: MicroPython's raw REPL with mic8 on it (banner, Ctrl-C, Ctrl-D soft reboot,
mic8.info(), mic8.stream(s) as MAGIC + <5I header + 32-byte frames in real time + END + stalls).

    python3 pico_sim.py <mode>      prints the pty path, then serves until killed
modes: ok | leftover (still streaming an old take when the host opens) | stalls (trailer says 3)
       | leak (no soft reset support: every 4th import without a reset makes stream() hang, silent)"""
import os
import pty
import re
import struct
import sys
import threading
import time
import tty

MAGIC, END = b"\xa5MIC8I2S", b"\xa5DONE"
RATE, CHUNK, MICS, BASE = 16000, 256, 8, 2
mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
master, slave = pty.openpty()
tty.setraw(slave)
print(os.ttyname(slave), flush=True)
lock = threading.Lock()
st = {"raw": False, "stop": threading.Event(), "streaming": False, "imports": 0, "hung": False}


def out(b):
    with lock:
        os.write(master, b)


def stream(seconds, finish=True):
    n_chunks = int(seconds * RATE + CHUNK - 1) // CHUNK
    st["streaming"], stop = True, st["stop"]
    stop.clear()
    out(MAGIC + struct.pack("<5I", RATE, CHUNK, n_chunks, MICS, BASE))
    t0 = time.time()
    for i in range(n_chunks):
        if stop.is_set():
            break
        out(os.urandom(CHUNK * 32))
        time.sleep(max(0.0, t0 + (i + 1) * CHUNK / RATE - time.time()))
    if finish and not stop.is_set():
        out(END + struct.pack("<I", 3 if mode == "stalls" else 0))
    out(b"\x04\x04>" if finish else b"")
    st["streaming"] = False


if mode == "leftover":                       # an old take is still being sent when the host opens
    threading.Thread(target=stream, args=(3.0, False), daemon=True).start()

code = b""
while True:
    data = os.read(master, 4096)
    for b in data:
        c = bytes([b])
        if st["hung"]:
            continue                                     # a hung Pico ignores everything
        if c == b"\x03":
            st["stop"].set()
            code = b""
            continue
        if not st["raw"]:
            if c == b"\x01":
                st["raw"] = True
                out(b"raw REPL; CTRL-B to exit\r\n>")
            continue
        if c == b"\x02":
            st["raw"] = False
            out(b"\r\n>>> ")
            continue
        if c == b"\x01":
            out(b"raw REPL; CTRL-B to exit\r\n>")
            code = b""
            continue
        if c != b"\x04":
            code += c
            continue
        if not code.strip():                             # Ctrl-D on an empty line: soft reboot
            st["imports"] = 0
            out(b"MPY: soft reboot\r\nraw REPL; CTRL-B to exit\r\n>")
            continue
        out(b"OK")
        if b"import mic8" in code:
            st["imports"] += 1
            out(b"%d %d 10 11 %d %.1f\r\n\x04\x04>" % (MICS, BASE, RATE, float(RATE)))
        elif b"mic8.stream(" in code:
            sec = float(re.search(rb"stream\(([\d.]+)\)", code).group(1))
            if mode == "leak" and st["imports"] >= 4:   # leaked PIO/DMA: the stream never starts, USB dead
                st["hung"] = True
            else:
                threading.Thread(target=stream, args=(sec,), daemon=True).start()
        else:
            out(b"\x04\x04>")
        code = b""
