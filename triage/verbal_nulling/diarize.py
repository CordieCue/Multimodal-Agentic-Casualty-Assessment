"""Speaker diarization with NVIDIA Nemotron 3 Diarization (up to 8 speakers):
who speaks when, and how many speakers there are."""

from pathlib import Path

import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

from config import DEVICE, EPS, SR

MODEL_DIR = Path(__file__).resolve().parent / "pretrained_models/nemotron-3-diarization"
THRESHOLD = 0.5             # speaker-activity probability counted as speaking (the processor's default)
MIN_SPEAKER_S = 1.0         # s of speech in total a speaker needs to be counted; shorter ones are flicker


class Diarizer:
    def __init__(self) -> None:
        self.processor = AutoProcessor.from_pretrained(MODEL_DIR)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> dict:
        """Diarize a mono (N,) signal at SR.

        Returns {"num_speakers", "speech_s", "segments"}: speech_s is each
        counted speaker's total speech in seconds, and segments are
        {"start", "end", "speaker"} in seconds, speakers numbered by first
        appearance.  Speakers under MIN_SPEAKER_S are dropped.
        """
        x = (x * (0.9 / (x.abs().max() + EPS))).float().cpu().numpy()
        inputs = self.processor(x, sampling_rate=SR).to(DEVICE, dtype=self.model.dtype)
        logits = self.model(**inputs).logits                        # (1, frames, 8), 10 ms frames
        found = self.processor.extract_speaker_dict(logits, inputs.attention_mask, threshold=THRESHOLD)[0]
        talk = {}
        for s in found:
            talk[s["Speaker"]] = talk.get(s["Speaker"], 0.0) + s["End"] - s["Start"]
        kept = sorted((k for k, t in talk.items() if t >= MIN_SPEAKER_S),
                      key=lambda k: min(s["Start"] for s in found if s["Speaker"] == k))
        return {"num_speakers": len(kept),
                "speech_s": [round(talk[k], 2) for k in kept],
                "segments": [{"start": s["Start"], "end": s["End"], "speaker": kept.index(s["Speaker"])}
                             for s in found if s["Speaker"] in kept]}
