"""Speech-to-text on the enhanced signal with Whisper, in PyTorch: the teleops container has no TensorRT, so this is
the chain's only Whisper here.

The audioNulling interface: Whisper(name, initial_prompt)(x) transcribes a mono (N,) signal at 16 kHz with
pretrained_models/whisper/<name>.pt, primed with the prompt when one is given.
  large-v3-turbo-ft-v15  the default since 2026-10-23: Whisper large-v3-turbo, LoRA fine-tuned on the array's takes
                         + LibriSpeech in war noise (Pipeline/whisper_ft run v15). Multilingual: language "en" is set.
  small.en-lora-v12      the previous default (small.en, LoRA on the array's takes); base.en = the stock model.
teleops' decoding (its 2026-10-18 fix, as in verbal_gated): temperature 0 + beam 5, so the same take always gives the
same text, and segments with a compression ratio above 2.4 (Whisper's own hallucination mark) are left out.
On CUDA the weights are kept in fp16 (HALF; turbo holds 1.6 GB instead of 3.3 GB, same transcripts on the 10 held-out
takes); Whisper's LayerNorms stay fp32, as its own LayerNorm computes in fp32."""

from pathlib import Path

import torch
import whisper

from config import DEVICE, EPS

WHISPER = "large-v3-turbo-ft-v15"   # default checkpoint stem; "small.en-lora-v12" = the previous one
HALF = True                         # fp16 weights on CUDA
MAX_COMPRESSION = 2.4               # segments above this gzip ratio are hallucination loops (Whisper's own mark)
MAX_TOKENS = 96                     # each decode pass stops here (2026-10-31): a 10 s take's real answer is <= ~60 tokens
                                    # (the longest of 20 saved takes: 24), so only a LOOPING pass is cut short - it ran to
                                    # Whisper's 224 before (12.8 s -> 5.9 s on one take; all 20 saved takes: the same text)
SAVE_DIR = Path(__file__).resolve().parent / "pretrained_models/whisper"


class Whisper:
    def __init__(self, name: str = WHISPER, initial_prompt: str | None = None) -> None:
        path = SAVE_DIR / f"{name}.pt"
        self.model = whisper.load_model(str(path) if path.exists() else name,
                                        device=DEVICE, download_root=str(SAVE_DIR))
        if HALF and DEVICE.type == "cuda":
            self.model = self.model.half()
            for m in self.model.modules():
                if isinstance(m, torch.nn.LayerNorm):
                    m.float()
        self.initial_prompt = initial_prompt

    def __call__(self, x: torch.Tensor) -> str:
        """Transcribe a mono (N,) signal at 16 kHz. teleops 2026-10-24: when the compression filter drops a segment (the
        decoder looped - "My leg is hurt" x 20, a scream as "Arrrr..." - and the casualty came out ABSENT while talking),
        the take is decoded again: greedy with the same prompt (the Pipeline session on 55 beamformed takes: empty while
        talking 1 -> 0, WER 9.9 -> 9.6 %; teleops' test_take on the 20.8 cm array: '' -> the words), then without the
        prompt (the fallback session on raw single-mic takes: 3 -> 1). The pass that kept the most text wins; it stops
        at the first pass that drops nothing. Deterministic (temperature 0); costs an extra decode only then."""
        x = (x * (0.9 / (x.abs().max() + EPS))).float().to(DEVICE)
        text, dropped = self._decode(x, self.initial_prompt, beam=True)
        if dropped:
            for prompt, beam in ((self.initial_prompt, False), (None, True)):
                if prompt is None and self.initial_prompt is None:
                    continue                      # (no prompt in the first pass already)
                again, dropped = self._decode(x, prompt, beam)
                if len(again) > len(text):
                    text = again
                if not dropped:
                    break
        return text

    def _decode(self, x: torch.Tensor, prompt, beam: bool) -> tuple[str, bool]:
        """One pass (beam 5 or greedy, temperature 0) -> (the kept text, whether the filter dropped a segment)."""
        result = self.model.transcribe(x, language="en", fp16=DEVICE.type == "cuda", temperature=0.0,
                                       beam_size=5 if beam else None, initial_prompt=prompt, sample_len=MAX_TOKENS)
        kept = [s["text"] for s in result["segments"] if s["compression_ratio"] <= MAX_COMPRESSION]
        return "".join(kept).strip(), len(kept) < len(result["segments"])
