"""Speech-to-text on the enhanced signal with Whisper base (English-only)."""

from pathlib import Path

import torch
import whisper

from config import DEVICE, EPS, MODELS_DIR

# teleops 2026-10-21 (the user: "use the weights of the fine-tuned whisper"): the audio team's LoRA fine-tuned
# base.en (~/Audio), read from the new chain's folder; was MODEL = "base.en" (the stock weights in MODELS_DIR/whisper)
MODEL = str(Path(__file__).resolve().parent.parent / "verbal_gated" / "pretrained_models" / "whisper"
            / "base.en-lora-ft.pt")
SAVE_DIR = MODELS_DIR / "whisper"


class Whisper:
    def __init__(self) -> None:
        self.model = whisper.load_model(MODEL, device=DEVICE, download_root=str(SAVE_DIR))

    def __call__(self, x: torch.Tensor) -> str:
        """Transcribe a mono (N,) signal at 16 kHz."""
        x = (x * (0.9 / (x.abs().max() + EPS))).float().to(DEVICE)
        # temperature 0 + beam 5: the same take always gives the same text. The default falls back to random
        # sampling (up to temperature 1.0) when the greedy text scores just below -1.0 avg logprob, and that
        # turned a clear take into garbage, different on every run (teleops 2026-10-18).
        result = self.model.transcribe(x, language="en", fp16=DEVICE.type == "cuda", temperature=0.0, beam_size=5)
        # a segment that repeats itself (compression ratio > 2.4, the failure threshold of Whisper itself) is a
        # hallucination on silence / noise ("I don't know. I don't know. ..."): left out
        return "".join(s["text"] for s in result["segments"] if s["compression_ratio"] <= 2.4).strip()
