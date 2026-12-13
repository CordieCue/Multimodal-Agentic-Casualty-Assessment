"""The speaker, chosen again before EVERY prompt (teleops 2026-11-03).

humble.sh picks the USB speaker's ALSA card once, when the container is created (-e ALSA_CARD=<id>). A container
created before the speaker was plugged in had no ALSA_CARD, so every prompt went to card 0 (the Orin's HDMI, no
device 0: "aplay: audio open error: No such file or directory") for as long as that container lived - even after
the speaker was plugged in. /proc/asound and /dev are the host's, so the card can be found again from inside the
container: refresh() sets ALSA_CARD in this process before a player is started (aplay inherits it).

The rule is humble.sh's speaker_env(): the first USB sound card that can PLAY, never a RØDE (USB vendor 19f7, the
verbal fallback mic). An ALSA_CARD that names a card which is there and can play is kept (set by you, or by
humble.sh while the speaker was plugged in).

2026-11-04 (the user: "make it always 100 when the pipeline is run"): refresh() also sets the chosen card's PCM to
100% (0 dB), unmuted - at the pipeline's start (checks.check_audio) and before every prompt, so a re-plugged
speaker (it came back at 61% on 11-03 and 11-04) is loud again. Only the card's mixer: the WAVs are never boosted.

2026-11-05 (the user: the report sooner): playing(proc) = a sound left to play on its own ('Recording completed.',
not waited for - the casualty's report is written meanwhile). The next sound waits for it (refresh(), wait_quiet()),
and so does the program's exit, so it is never cut and two sounds never overlap."""
from __future__ import annotations

import atexit
import glob
import os
import subprocess

ASOUND = "/proc/asound"
VOLUME = "100%"                                  # the speaker card's PCM, set by refresh() (2026-11-04, the user)
_warned = set()


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _plays(card_dir):
    return bool(glob.glob(os.path.join(card_dir, "pcm*p")))


def cards():
    """-> [(id, usbid or None, can_play)] of every ALSA card now present."""
    out = []
    for d in sorted(glob.glob(os.path.join(ASOUND, "card[0-9]*"))):
        cid = _read(os.path.join(d, "id"))
        if cid:
            out.append((cid, _read(os.path.join(d, "usbid")), _plays(d)))
    return out


def pick():
    """-> the speaker's card id now, or None: ALSA_CARD if that card is here and can play, else the first USB card
    that can play (not a RØDE)."""
    present = cards()
    want = os.environ.get("ALSA_CARD", "").strip()
    if want and any(cid == want and plays for cid, _, plays in present):
        return want
    for cid, usb, plays in present:
        if usb and plays and not usb.lower().startswith("19f7:"):
            return cid
    return None


def full_volume(cid):
    """The card's PCM -> VOLUME, unmuted (amixer, ~10 ms). -> True when set. A card without a PCM control or no
    amixer: False, said once per card."""
    try:
        r = subprocess.run(["amixer", "-q", "-c", cid, "sset", "PCM", VOLUME, "unmute"],
                           capture_output=True, text=True, timeout=3)
        ok = r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok and cid not in _warned:
        _warned.add(cid)
        print(f"[audio] !! speaker volume: could not set {VOLUME} on the card {cid}", flush=True)
    return ok


_LAST = None                      # 2026-11-05: the sound left playing on its own (playing())
_AT_EXIT = False


def playing(proc):
    """proc (a player) plays on its own, nobody waits for it: the next sound and the program's exit wait for it."""
    global _LAST, _AT_EXIT
    _LAST = proc
    if not _AT_EXIT:
        atexit.register(wait_quiet, 5.0)
        _AT_EXIT = True


def wait_quiet(timeout=10.0):
    """Until the sound left playing on its own (playing()) has ended - at most timeout seconds."""
    p = _LAST
    if p is not None and p.poll() is None:
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            pass


def refresh():
    """Set ALSA_CARD for the next player (it inherits this process's environment) and the card's PCM to 100%.
    -> the card id, or None (no speaker: the player fails and the caller says so). A sound still playing on its
    own (playing(): 'Recording completed.') is waited for first (2026-11-05)."""
    wait_quiet()
    cid = pick()
    if cid:
        os.environ["ALSA_CARD"] = cid
        full_volume(cid)
    return cid
