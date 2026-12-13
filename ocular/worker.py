"""The eye classifier (ocular/eyes.py EyeEngine) in its own process, for ocular/watch.py RemoteEyes.

Started as  python3 worker.py <fd_in> <fd_out>  (two pipe ends), the protocol of triage/motor/ma/pose_worker.py
(multiprocessing.connection pickles): first the ocular cfg dict -> ("ready", device, detector providers); then
  ("shm", name)               attach the frame buffer (shared memory created by the parent) -> ("ok",)
  ("frame", shape, crop_path) a uint8 frame of that shape is in the buffer -> ("result", label, info);
                              crop_path: where to save the 224x224 crop the model saw (None: not saved)
  None                        exit
Any exception goes back as ("error", text).  When the parent dies its pipe end closes: recv() fails and the
worker exits."""
import os
import sys
import traceback
from multiprocessing import resource_tracker, shared_memory
from multiprocessing.connection import Connection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent / "pylibs"))   # onnxruntime, timm when the image lacks them (last:
                                                                        # never shadows what the image has)

import numpy as np  # noqa: E402


def main():
    rx = Connection(int(sys.argv[1]), writable=False)
    tx = Connection(int(sys.argv[2]), readable=False)
    shm, buf = None, None
    try:
        cfg = rx.recv()
        from eyes import EyeEngine
        eng = EyeEngine(cfg)
        warm = np.zeros((1920, 1080, 3), np.uint8)
        for _ in range(2):                   # the first GPU / ONNX calls are slow: not in a recording window
            eng.frame_label(warm)
        tx.send(("ready", str(eng.device), eng.det_providers))
    except Exception:
        tx.send(("error", traceback.format_exc(limit=3)))
        return
    while True:
        try:
            msg = rx.recv()
        except (EOFError, OSError):          # the pipeline is gone
            break
        if msg is None:
            break
        try:
            if msg[0] == "frame":
                shape, crop_path = tuple(msg[1]), msg[2]
                n = int(np.prod(shape))
                label, info, crop = eng.frame_label(buf[:n].reshape(shape))
                if crop_path and crop is not None:
                    eng.cv2.imwrite(crop_path.format(label=("none" if label is None else
                                                            ["closed", "open", "nt"][label])), crop)
                tx.send(("result", label, info))
            elif msg[0] == "shm":
                if shm is not None:
                    shm.close()
                shm = shared_memory.SharedMemory(name=msg[1])
                resource_tracker.unregister(shm._name, "shared_memory")   # the parent owns (and unlinks) it
                buf = np.ndarray((shm.size,), np.uint8, buffer=shm.buf)
                tx.send(("ok",))
            else:
                tx.send(("error", f"unknown message {msg[0]!r}"))
        except (EOFError, OSError, BrokenPipeError):
            break
        except Exception:
            try:
                tx.send(("error", traceback.format_exc(limit=3)))
            except OSError:
                break
    if shm is not None:
        buf = None
        shm.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
