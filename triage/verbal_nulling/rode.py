"""teleops 2026-10-24: the microphone FALLBACK - one RØDE VideoMic GO II on USB when the Pico 8-mic array is not there
(the audio team's ~/S2T2T/fallback_pipeline on the DGX: its rode.py, vad.py and Whisper retry, folded into this chain).

The choice, before EVERY take (verbal_runner.Verbal._mic):
    the Pico 8-mic array on USB (vendor 2e8a)     -> the array and the whole nulling chain, as before
    else the RØDE (by name in `arecord -l`)       -> one raw mic, no WPE / beams / SepFormer / gate:
                                                     Silero VAD (too little speech: ABSENT, Whisper skipped)
                                                     -> the chain's own Whisper (the same large-v3-turbo-ft-v15,
                                                     primed with the triage question, + one retry without the
                                                     prompt) -> the same LFM triage (audioPipe.process_rode_take)
    both                                          -> the array
    neither                                       -> SERIOUS ERROR (NO_MIC): the take is not recorded

    python3 rode.py          the capture cards, which one is the RØDE, and what the next take would use
"""
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile
import torch

from config import EPS, SR

HERE = Path(__file__).resolve().parent
NAME = "RØDE VideoMic GO II"
NAMES = ("videomic", "rode")    # matched case-insensitively against the ALSA card's id and name
RATE = 48000                    # the GO II's USB rate
FORMAT = "S24_3LE"              # its USB sample format, written as PCM_24 (the take as the mic gave it)
VAD_MODEL = HERE / "pretrained_models" / "silero_vad.jit"
VAD_CHUNK = 512                 # samples per decision at 16 kHz (32 ms), Silero's window
VAD_THRESHOLD = 0.5             # speech probability above which a chunk counts as speech
MIN_SPEECH_S = 0.2              # s of speech a take needs to be transcribed
NO_MIC = ("SERIOUS ERROR: no microphone - neither the Pico 8-mic array (USB 2e8a) nor the RØDE VideoMic (USB) is "
          "plugged in: the casualty's answer cannot be recorded")
CARD = re.compile(r"^card (\d+): (\S+) \[([^\]]*)\], device (\d+): (.*)$")


def pico_present():
    """The Pico 8-mic array (Raspberry Pi RP2040/RP2350, USB vendor 2e8a) on USB?"""
    for f in Path("/sys/bus/usb/devices").glob("*/idVendor"):
        try:
            if f.read_text().strip().lower() == "2e8a":
                return True
        except OSError:
            pass
    return False


def capture_cards():
    """Every ALSA capture device as (plughw device string, card id, card name); [] without arecord."""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in out.splitlines():
        m = CARD.match(line)
        if m:
            _, cid, name, dev, _ = m.groups()
            cards.append((f"plughw:CARD={cid},DEV={dev}", cid, name))
    return cards


def find_device():
    """The RØDE's plughw device string, or None (not plugged in)."""
    for dev, cid, name in capture_cards():
        if any(n in f"{cid} {name}".lower() for n in NAMES):
            return dev
    return None


def choose():
    """-> ("array", None) | ("rode", its plughw device) | (None, None): the Pico array first."""
    if pico_present():
        return "array", None
    dev = find_device()
    return ("rode", dev) if dev else (None, None)


def record(path, seconds, device, cancel=None):
    """`seconds` of mono audio from the RØDE straight into the wav at `path` (24-bit, 48 kHz, as the mic gives it).
    cancel (an Event) set meanwhile -> arecord is stopped, the file removed -> False. A failure raises."""
    proc = subprocess.Popen(["arecord", "-q", "-D", device, "-f", FORMAT, "-r", str(RATE), "-c", "1",
                             "-d", str(int(seconds)), str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
            Path(path).unlink(missing_ok=True)
            return False
        time.sleep(0.02)
    if proc.returncode:
        err = (proc.stderr.read() or b"").decode(errors="ignore").strip().splitlines()
        raise RuntimeError(f"{NAME}: arecord on {device} failed (exit {proc.returncode})"
                           + (f": {err[-1]}" if err else "") + " - unplugged?")
    return True


def _resample(x, sr):
    if sr == SR:
        return x
    try:
        import torchaudio.functional as AF
        return AF.resample(x, sr, SR)
    except ImportError:                                  # (an image without torchaudio: scipy's polyphase filter)
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, SR)
        return torch.from_numpy(resample_poly(x.numpy(), SR // g, sr // g).astype(np.float32))


def load(path):
    """Any wav as a mono float32 (N,) tensor at 16 kHz, and the file's own rate."""
    x, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    return _resample(torch.from_numpy(x).mean(1), sr), sr


class VAD:
    """Is anyone speaking? Silero VAD on the whole take, before Whisper: without a beamformer there is no direction
    gate, and Whisper primed with the triage question turns silence or noise into words (seen: "of the injury." on a
    silent take), so a take with too little speech is not transcribed at all."""

    def __init__(self):
        self.model = torch.jit.load(str(VAD_MODEL), map_location="cpu").eval()

    @torch.no_grad()
    def speech_seconds(self, x):
        """Seconds of speech in a mono (N,) signal at 16 kHz. Peak-normalised first: on raw single-mic takes (peaks
        around -30 dBFS) Silero missed the speech entirely in 24 of 56, normalised it found 2-9 s in every one."""
        x = (x * (0.9 / (x.abs().max() + EPS))).float().cpu()
        self.model.reset_states()
        n = sum(self.model(x[i:i + VAD_CHUNK], SR).item() > VAD_THRESHOLD
                for i in range(0, len(x) - VAD_CHUNK + 1, VAD_CHUNK))
        return n * VAD_CHUNK / SR


_vad = {}


def vad():
    """The VAD, loaded once; None when it cannot load (every take is then transcribed, said once)."""
    if "m" not in _vad:
        try:
            _vad["m"] = VAD()
        except Exception as e:
            print(f"[audio] !! {NAME}: no speech detector ({e!r}) - every take goes to Whisper", flush=True)
            _vad["m"] = None
    return _vad["m"]


def transcribe(whisper, x):
    """The chain's Whisper (transcribe.Whisper: the triage question as prompt) on a mono 16 kHz take. Its retries
    (greedy with the prompt, then without it, when the compression filter drops a looped segment - the fallback
    session's finding on raw single-mic takes) are the chain's own since 2026-10-24, for the array too."""
    return whisper(x)

if __name__ == "__main__":
    for dev, cid, name in capture_cards():
        print(f"{dev}  [{name}]")
    print("RØDE:", find_device() or "not plugged in")
    print("Pico 8-mic array:", "on USB" if pico_present() else "not on USB")
    kind, dev = choose()
    print("the next take:", {"array": "the Pico 8-mic array", "rode": f"the {NAME} ({dev})"}.get(kind, NO_MIC))
