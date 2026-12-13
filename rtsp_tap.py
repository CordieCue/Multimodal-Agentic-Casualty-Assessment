"""Live view (2026-11-05): the run's camera feed -> the Jetson host's RTSP server, so a ground station
(the Pi's FCB Station page, VLC, a phone) can watch what teleops sees.

On the host:  ~/fcb_rtsp/fcb_rtsp.sh --bg --source teleops   ->  rtsp://<jetson-ip>:8554/fcb

checks.open_camera attaches a tap to every run's camera source; the run's clean-up stops it. The tap
thread takes the NEWEST frame (a queue of 1: it never holds the camera back), shrinks it so its long
side is RTSP_LONG_SIDE (upright, as the pipeline sees it: frame_sources turns it) and sends it raw over
TCP to 127.0.0.1:RTSP_TAP_PORT (teleops_humble shares the host's network). The host server encodes it
on the Jetson's hardware H.264 encoder. No server running: it tries again every 2 s and costs nothing
(it only subscribes to the camera while connected). It never raises into the pipeline.

Off for a run: TELEOPS_RTSP=0. Size / rate: TELEOPS_RTSP_SIZE (long side, default 640),
TELEOPS_RTSP_FPS (default 30 = every frame).
"""
from __future__ import annotations

import os
import queue
import socket
import struct
import threading
import time

RTSP_TAP_PORT = int(os.environ.get("TELEOPS_RTSP_PORT", "5005"))
RTSP_LONG_SIDE = int(os.environ.get("TELEOPS_RTSP_SIZE", "640"))
RTSP_FPS = float(os.environ.get("TELEOPS_RTSP_FPS", "30"))
HEADER = struct.Struct("<4sHHI")                  # b"FCBF", width, height, payload bytes (BGR, row-major)
MAGIC = b"FCBF"


class RtspTap(threading.Thread):
    """The camera source -> the host's RTSP server (see the module text)."""

    def __init__(self, src, log=print):
        super().__init__(daemon=True, name="rtsp_tap")
        self.src, self.log = src, log
        self._halt = threading.Event()
        self.n = 0
        self.start()

    def run(self):
        try:
            self._serve()
        except Exception as e:                    # never into the pipeline
            self.log(f"[rtsp] !! live view stopped: {e!r}")

    def _serve(self):
        import cv2
        while not self._halt.is_set():
            try:
                sock = socket.create_connection(("127.0.0.1", RTSP_TAP_PORT), timeout=1.0)
            except OSError:
                self._halt.wait(2.0)              # no server (yet): try again quietly
                continue
            sock.settimeout(2.0)                  # a stuck server never holds this thread for long
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            q = self.src.subscribe(qsize=1)
            self.log(f"[rtsp] live view on: camera -> RTSP server (127.0.0.1:{RTSP_TAP_PORT})")
            last = 0.0
            try:
                while not self._halt.is_set():
                    try:
                        bgr = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    now = time.time()
                    if now - last < 0.9 / RTSP_FPS:
                        continue
                    last = now
                    h, w = bgr.shape[:2]
                    s = min(1.0, RTSP_LONG_SIDE / max(h, w))
                    W, H = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)   # even: the encoder needs it
                    small = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA) if (W, H) != (w, h) else bgr
                    small = small if small.flags["C_CONTIGUOUS"] else small.copy()
                    sock.sendall(HEADER.pack(MAGIC, W, H, small.nbytes))
                    sock.sendall(memoryview(small).cast("B"))
                    self.n += 1
            except OSError as e:
                self.log(f"[rtsp] live view: server gone ({e.__class__.__name__}); retrying every 2 s")
            finally:
                self.src.unsubscribe(q)
                sock.close()

    def stop(self):
        self._halt.set()
        self.join(timeout=3)


def attach(src, log=print):
    """Start the tap on `src` (None when off or impossible)."""
    if os.environ.get("TELEOPS_RTSP", "1") == "0" or src is None:
        return None
    return RtspTap(src, log)
