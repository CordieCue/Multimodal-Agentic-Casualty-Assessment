#!/usr/bin/env python3
"""Two-step triage inference with the fine-tuned LFM2.5-350M.

Two tasks are trained into one model, selected by the system prompt:
  step 1 (verbal): question + casualty response -> {"verbal_alertness": ...}
  step 2 (injury): question + casualty response -> {"injury_regions": [...], "injury_types": [...]}
Step 2 only runs when step 1 says NORMAL; otherwise both injury fields are "N/A".
Step 2 lists only injuries of a known type; when none is left it answers
["No Region"] / ["No Injury"].

  python lfm_infer.py "My left arm's gone after the crash."     one response
  python lfm_infer.py                                           read responses from stdin, one per line
  python lfm_infer.py --eval splits/test.json                   score against a labelled file
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEVICE

try:
    import timings as _timings                     # teleops: each step's time in the run's TIMINGS
except ImportError:
    _timings = None


def _lap(t0, step):
    """teleops: LFM's step since t0 -> TIMINGS audio / process take / <step>."""
    if _timings is not None:
        _timings.gpu_sync()
        _timings.add("audio", "process take", time.perf_counter() - t0, model=step)

# teleops 2026-10-21: this copy runs in the OLD chain (triage/verbal); the weights stay in the new chain's folder
MODEL_DIR = Path(__file__).resolve().parent.parent / "verbal_gated" / "pretrained_models" / "lfm2.5-350m-triage"

QUESTION = ("What is your condition, describe any injuries you have on your head, "
            "torso, arms, or legs. Be specific about the location and nature of the injury")

# NOT TESTABLE (face injury) cannot be told from ABSENT by audio; vision separates the two
ABSENT = "ABSENT/NOT TESTABLE"
ALERTNESS = ["NORMAL", "ABNORMAL", ABSENT]
REGIONS = ["Head", "TorsoFront", "TorsoBack", "ArmRight", "ArmLeft", "LegRight", "LegLeft"]
TYPES = ["Amputation", "Open", "Closed", "Burn"]
NO_REGION, NO_INJURY = "No Region", "No Injury"

# what the injury fields hold when the casualty is not verbally NORMAL
NOT_ASSESSED = "N/A"

SYS_VERBAL = (
    "You are a triage assistant. Read the question and the casualty's response, then classify "
    "the casualty's verbal alertness as exactly one of:\n"
    "NORMAL - coherent speech about their condition or injuries, even if short, repeated or "
    "cried out in pain\n"
    "ABNORMAL - confused or irrelevant speech, cries or pleas that say nothing about an "
    "injury, or sounds and filler words with no interpretable content\n"
    "ABSENT/NOT TESTABLE - no response at all\n"
    'Answer with JSON only: {"verbal_alertness": "<category>"}'
)

SYS_INJURY = (
    "You are a triage assistant. Read the question and the casualty's response, then extract the "
    "injuries.\n"
    "Regions: Head, TorsoFront, TorsoBack, ArmRight, ArmLeft, LegRight, LegLeft\n"
    "Types: Amputation, Open, Closed, Burn\n"
    "List regions in order of first mention, right before left, front before back. Each region is listed "
    "once, even if the casualty says it again and again. An arm or leg named without a side is the right one; "
    "plural or both means right and left. Leave out "   # (2026-10-31: v5 weights, trained with these 2 rules)
    "regions described as uninjured, and regions whose injury type is unknown (trapped, pinned, "
    "numb or only hurting). The two arrays must be aligned. If no injury is left, answer "
    '{"injury_regions": ["No Region"], "injury_types": ["No Injury"]}.\n'
    'Answer with JSON only: {"injury_regions": [...], "injury_types": [...]}'
)


class Triage:
    def __init__(self, model_dir=MODEL_DIR):
        dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=dtype).to(DEVICE).eval()

    @torch.no_grad()
    def _generate(self, system, response, max_new_tokens):
        user = f"Question: {QUESTION}\nCasualty response: {json.dumps(response, ensure_ascii=False)}"
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").to(DEVICE)
        # stop on the chat end token the targets were trained with, not the config default
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        # teleops 2026-10-21: every step's question and raw reply, kept for the casualty folder (LLM_OUTPUT.json)
        self.trace = getattr(self, "trace", [])
        self.trace.append({"step": "verbal alertness" if system is SYS_VERBAL else "injuries", "input": user,
                           "raw_reply": text})
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

    def verbal(self, response):
        """Step 1. An empty response is ABSENT/NOT TESTABLE by definition; an answer that is
        not a valid category falls back to ABNORMAL."""
        if not response.strip():
            return ABSENT
        v = self._generate(SYS_VERBAL, response, 32).get("verbal_alertness")   # teleops: 24 -> 32 (margin)
        return v if v in ALERTNESS else "ABNORMAL"

    def injuries(self, response):
        """Step 2. Drops any pair that is not an allowed region/type; nothing left is
        No Region / No Injury."""
        out = self._generate(SYS_INJURY, response, 256)      # teleops: 128 -> 256, a long list was cut (Qwen)
        regions, types = out.get("injury_regions"), out.get("injury_types")
        if not isinstance(regions, list) or not isinstance(types, list):
            regions, types = [], []
        pairs = [(r, t) for r, t in zip(regions, types) if r in REGIONS and t in TYPES]
        if not pairs:
            return [NO_REGION], [NO_INJURY]
        return [r for r, _ in pairs], [t for _, t in pairs]

    def predict(self, response):
        self.trace = []                                # teleops: this transcript's steps (_generate)
        t = time.perf_counter()
        verbal = self.verbal(response)
        if not response.strip():                       # nothing said: ABSENT without the model, nothing to extract
            return {"verbal_alertness": verbal,
                    "injury_regions": NOT_ASSESSED, "injury_types": NOT_ASSESSED}
        _lap(t, "LFM2.5 step 1 (verbal)")
        t = time.perf_counter()
        regions, types = self.injuries(response)       # teleops: ALWAYS, not only when NORMAL (the user, 2026-10-20:
        _lap(t, "LFM2.5 step 2 (injuries)")            # "make the LLM process the transcription fully")
        return {"verbal_alertness": verbal, "injury_regions": regions, "injury_types": types}


def two_step_gold(label):
    """The label the two-step pipeline is expected to output for a dataset label."""
    if label["verbal_alertness"] == "NORMAL":
        return dict(label)
    return {"verbal_alertness": label["verbal_alertness"],
            "injury_regions": NOT_ASSESSED, "injury_types": NOT_ASSESSED}


def evaluate(triage, path, show):
    data = json.load(open(path))
    per = collections.defaultdict(lambda: [0, 0])       # gold category -> [correct, total]
    inj_ok = inj_n = 0
    wrong = []
    t0 = time.time()
    for e in data:
        gold, pred = two_step_gold(e["label"]), triage.predict(e["response"])
        gv = gold["verbal_alertness"]
        per[gv][1] += 1
        per[gv][0] += pred["verbal_alertness"] == gv
        if gv == "NORMAL" and pred["verbal_alertness"] == "NORMAL":
            inj_n += 1
            inj_ok += (pred["injury_regions"], pred["injury_types"]) == \
                      (gold["injury_regions"], gold["injury_types"])
        if pred != gold:
            wrong.append((e["response"], gold, pred))
    n = len(data)
    verbal_ok = sum(c for c, _ in per.values())
    full = n - len(wrong)
    print(f"examples: {n}   {(time.time() - t0) / n * 1000:.0f} ms per example")
    print(f"step 1 verbal accuracy: {verbal_ok}/{n} = {verbal_ok / n:.3f}")
    for k in ALERTNESS:
        if k in per:
            print(f"   {k:13s} {per[k][0]}/{per[k][1]}")
    print(f"step 2 injury exact match (NORMAL, step 1 correct): {inj_ok}/{inj_n} "
          f"= {inj_ok / max(1, inj_n):.3f}")
    print(f"end-to-end exact match: {full}/{n} = {full / n:.3f}")
    for r, g, p in wrong[:show]:
        print(f"\n  response: {r!r}\n  gold: {json.dumps(g)}\n  pred: {json.dumps(p)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("response", nargs="?")
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--eval", metavar="FILE")
    ap.add_argument("--show", type=int, default=20, help="wrong predictions to print with --eval")
    args = ap.parse_args()

    triage = Triage(args.model)
    if args.eval:
        evaluate(triage, args.eval, args.show)
    elif args.response is not None:
        print(json.dumps(triage.predict(args.response)))
    else:
        for line in sys.stdin:
            print(json.dumps(triage.predict(line.rstrip("\n"))), flush=True)


if __name__ == "__main__":
    main()
