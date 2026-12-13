"""Synchronous audio playback for prompt execution.

Supports paplay, aplay, mpv, and ffplay backends to ensure robust playback
across different Linux audio setups.
"""

import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional


def find_audio_player() -> Optional[str]:
    """Find the first available audio player binary."""
    players = ["paplay", "aplay", "mpv", "ffplay"]
    for player in players:
        if shutil.which(player):
            return player
    return None


def play_audio(audio_path: Path) -> float:
    """Play the audio file synchronously and return the playback duration in seconds.

    Blocks until playback is completely finished so subsequent pipeline stages
    only trigger AFTER the prompt has completed.
    """
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    player = find_audio_player()
    if not player:
        raise RuntimeError("No supported audio player found on system (tried paplay, aplay, mpv, ffplay)")

    if player == "paplay":
        cmd = ["paplay", str(audio_path)]
    elif player == "aplay":
        cmd = ["aplay", "-q", str(audio_path)]
    elif player == "mpv":
        cmd = ["mpv", "--no-video", "--really-quiet", str(audio_path)]
    elif player == "ffplay":
        cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)]
    else:
        cmd = [player, str(audio_path)]

    try:                         # teleops 2026-11-03: the USB speaker chosen again now (speaker.py)
        import speaker
        speaker.refresh()
    except ImportError:
        pass
    print(f"[*] Speaking prompt using {player}...")
    start_time = time.time()
    result = subprocess.run(cmd, check=True)
    duration = time.time() - start_time
    print(f"[+] Prompt playback completed ({duration:.2f} s)")
    return duration
