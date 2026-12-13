"""Lightweight text-to-speech generator and audio cache manager.

Ported from verbal_for_gate_2's `test_ambulatory_with_prompt_for_gate_2`.
Zero heavy dependencies (no PyTorch, no torchaudio, no SpeechBrain).  It
detects when the prompt text changed and regenerates the audio cache once;
otherwise it instantly reuses the cached WAV.

The text a WAV was generated for is recorded in a small metadata file, so a
changed prompt is detected by comparing the two.  ``meta_path`` lets the caller
choose that file (default: the WAV path with a ``.txt`` suffix, as in the
original package).
"""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def ensure_prompt_audio(
    prompt_text: str,
    output_path: Path,
    force_regenerate: bool = False,
    sample_rate: int = 16000,
    meta_path: Optional[Path] = None,
) -> Path:
    """Ensure the prompt audio exists at `output_path` and matches `prompt_text`.

    If the audio exists and was generated for the same text (and
    `force_regenerate` is False), it is reused without touching any TTS library.

    If the prompt text changed -- or the WAV is missing -- the audio is
    re-synthesized and written over `output_path`, and the text it was made from
    is recorded in the metadata file.
    """
    output_path = Path(output_path).resolve()
    meta_txt_path = (Path(meta_path).resolve() if meta_path
                     else output_path.with_suffix(".txt"))

    # Check if cached audio exists and was generated for the exact same text
    is_cached_for_same_text = (
        output_path.exists()
        and meta_txt_path.exists()
        and meta_txt_path.read_text(encoding="utf-8").strip() == prompt_text.strip()
    )

    if is_cached_for_same_text and not force_regenerate:
        print(f"[*] Using cached prompt audio: {output_path.name}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not is_cached_for_same_text:
        print("[*] Prompt text changed -> automatically regenerating audio cache...")
    else:
        print(f"[*] Generating prompt audio for: \"{prompt_text}\"")

    try:
        try:
            import gtts
        except ImportError:
            import sys
            print("[*] gTTS not found on this system. Automatically installing via pip...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "gTTS"])
            import gtts

        tts = gtts.gTTS(text=prompt_text, lang="en")

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
            tmp_mp3_path = Path(tmp_mp3.name)

        try:
            tts.save(str(tmp_mp3_path))

            # Convert to standard mono 16 kHz WAV via ffmpeg (ultra-fast, zero torch overhead)
            if shutil.which("ffmpeg"):
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i", str(tmp_mp3_path),
                    "-ar", str(sample_rate),
                    "-ac", "1",
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",  # clean broadcast loudness
                    str(output_path),
                ]
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            else:
                shutil.copyfile(tmp_mp3_path, output_path)

            # Record the text this WAV was generated for
            meta_txt_path.parent.mkdir(parents=True, exist_ok=True)
            meta_txt_path.write_text(prompt_text.strip() + "\n", encoding="utf-8")
            print(f"[+] Audio successfully generated & cached at: {output_path}")
            return output_path

        finally:
            if tmp_mp3_path.exists():
                tmp_mp3_path.unlink()

    except Exception as err:
        raise RuntimeError(
            f"Failed to generate prompt audio: {err}. Please ensure internet connectivity "
            f"for initial generation or supply a pre-recorded WAV at {output_path}"
        )
