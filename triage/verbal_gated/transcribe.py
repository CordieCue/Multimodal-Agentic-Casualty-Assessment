"""Speech-to-text on the enhanced signal with Whisper base (English-only),
LoRA fine-tuned on the array's takes (whisper_ft/, weights in whisper_wt/)."""

from pathlib import Path

import torch
import whisper

from config import DEVICE, EPS

# the fine-tuned base.en; set MODEL = "base.en" to go back to the stock model
# 2026-10-22: the audio team's newer fine-tune v9ep7 (~/Audio); was base.en-lora-ft.pt (kept next to it: one line back)
MODEL = str(Path(__file__).resolve().parent / "pretrained_models/whisper/base.en-lora-v9ep7_merged.pt")
SAVE_DIR = Path(__file__).resolve().parent / "pretrained_models/whisper"


class Whisper:
    def __init__(self, initial_prompt=None) -> None:
        """initial_prompt: whisper's transcribe(initial_prompt=...) - the question the casualty answered
        (lfm_infer.QUESTION), as the audio team's ~/Audio primes it (2026-10-22); None = no priming (as before)."""
        self.model = whisper.load_model(MODEL, device=DEVICE, download_root=str(SAVE_DIR))
        self.initial_prompt = initial_prompt

    def __call__(self, x: torch.Tensor) -> str:
        """Transcribe a mono (N,) signal at 16 kHz."""
        x = (x * (0.9 / (x.abs().max() + EPS))).float().to(DEVICE)
        # teleops 2026-10-18: temperature 0 + beam 5, so the same take always gives the same text (the default
        # falls back to random sampling when the greedy text scores just below -1.0 avg logprob: a clear take
        # turned into different garbage on every run); a segment that repeats itself (compression ratio > 2.4,
        # Whisper's own failure mark) is a hallucination on silence / noise and is left out
        result = self.model.transcribe(x, language="en", fp16=DEVICE.type == "cuda", temperature=0.0, beam_size=5,
                                       initial_prompt=self.initial_prompt)
        return "".join(s["text"] for s in result["segments"] if s["compression_ratio"] <= 2.4).strip()
