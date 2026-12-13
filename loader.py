"""The Loader: the models a run needs, listed BEFORE anything loads (from the flags), with their size,
a memory estimate against what is free right now, and the loading progress ([loader] lines).

    models = loader.plan(audio=True, motor=True, trauma=cfg_or_None)
    loader.announce(models)          # the list + the memory check
    with loader.step("motor"): ...   # "[loader] loading <group> ..." / "[loader] <group> ready in N s"

Memory: ESTIMATE_BASE_GB + ESTIMATE_PER_GB x weights (calibrated on the NX 2026-10-18: audio + motor =
2.0 GB of weights -> 6.3 GB resident). The NX has 16 GB shared by CPU and GPU and no swap: when the
estimate does not fit, the kernel kills the run (seen: other programs held 7 GB)."""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "folder-audio_thread" / "pretrained_models"
ESTIMATE_BASE_GB = 1.5                 # torch + CUDA context of one process
ESTIMATE_PER_GB = 2.4                  # resident memory per GB of weights (load + working memory)

# group -> [(name, what it does, path)]
GATED_DIR = HERE / "triage" / "verbal_gated" / "pretrained_models"   # the new chain's own weights (2026-10-21)
AUDIO_GATED = [("SepFormer", "speech enhancement", GATED_DIR / "sepformer-wham16k-enhancement"),
               ("Whisper base.en LoRA", "speech -> text (fine-tuned on the array)",   # v9ep7 since 2026-10-22
                GATED_DIR / "whisper" / "base.en-lora-v9ep7_merged.pt"),               # (was base.en-lora-ft.pt)
               ("LFM2.5 350M triage", "transcript -> alertness + injuries", GATED_DIR / "lfm2.5-350m-triage")]
NULLING_DIR = HERE / "triage" / "verbal_nulling" / "pretrained_models"   # the audioNulling chain's (2026-10-23)
AUDIO_NULLING = [("SepFormer", "speech enhancement", NULLING_DIR / "sepformer-wham16k-enhancement"),
                 ("Whisper large-v3-turbo FT v15", "speech -> text (fine-tuned on the array + speech in noise)",
                  NULLING_DIR / "whisper" / "large-v3-turbo-ft-v15.pt"),
                 ("LFM2.5 350M triage", "transcript -> alertness + injuries", NULLING_DIR / "lfm2.5-350m-triage"),
                 ("Nemotron 3 diarization", "who speaks when: the main-speaker gate, the null, the muting",
                  NULLING_DIR / "nemotron-3-diarization"),
                 ("YOLO11m-pose face", "the casualty's face in each take's own frame -> the steering",
                  NULLING_DIR / "yolo11m-pose.pt")]
AUDIO_OLD = [("SepFormer", "speech enhancement", AUDIO_DIR / "sepformer-wham16k-enhancement"),   # the old chain:
             ("Whisper base.en LoRA", "speech -> text (fine-tuned on the array)",    # since 2026-10-21 with the new
              GATED_DIR / "whisper" / "base.en-lora-ft.pt"),                         # chain's Whisper + LFM weights
             ("LFM2.5 350M triage", "transcript -> alertness + injuries", GATED_DIR / "lfm2.5-350m-triage")]


def verbal_dir():
    """The verbal chain in use: triage/config.yaml verbal.dir - "verbal_gated" (the new one, ~/Audio, 2026-10-21;
    the default) or "verbal" (the old chain: no gate; since 2026-10-21 with Whisper base.en LoRA + LFM2.5)."""
    try:
        import yaml
        return (yaml.safe_load((HERE / "triage" / "config.yaml").read_text()) or {})["verbal"]["dir"] or "verbal_gated"
    except Exception:
        return "verbal_gated"


def audio_models():
    """-> [(name, what, path)] of the verbal chain in use."""
    d = verbal_dir()
    return AUDIO_OLD if d == "verbal" else AUDIO_NULLING if d == "verbal_nulling" else AUDIO_GATED


AUDIO = AUDIO_GATED                    # (the default chain's list, for anything that reads loader.AUDIO)
MOTOR = [("YOLO11m-pose", "posture, arm raise, movement; the face for the mics",
          HERE / "triage" / "pose_eval" / "weights" / "yolo11m-pose.pt")]
OCULAR = [("ResNet-18 eyes", "eyes open / closed (with DeiT-Tiny)", HERE / "ocular" / "weights" / "best_resnet.pth"),
          ("DeiT-Tiny eyes", "eyes open / closed (with ResNet-18)", HERE / "ocular" / "weights" / "best_deit.pth"),
          ("SCRFD det_10g", "the face for the eyes (CPU)",
           HERE / "ocular" / "insightface" / "models" / "buffalo_l" / "det_10g.onnx")]


def _ocular_models(cfg):
    """The ocular task's models: with the trauma clips (it reads them), unless --skip-ocular / --manual /
    ocular/config.yaml enabled: false."""
    if not getattr(cfg, "ocular", True) or getattr(cfg, "manual_capture", False):
        return []
    try:
        import yaml
        if not (yaml.safe_load((HERE / "ocular" / "config.yaml").read_text()) or {}).get("enabled", True):
            return []
    except Exception:
        pass
    return OCULAR


def _trauma_models(cfg):
    if getattr(cfg, "skip_gallery", False) or getattr(cfg, "casualty_frames", False):
        return []                                    # (the casualty flow crops with the pose model's person box)
    out = []
    if getattr(cfg, "sapiens", True):
        what = "body regions" + (" + person finder" if getattr(cfg, "person", "sapiens") == "sapiens" else "")
        out.append(("Sapiens2 0.8B " + ("FP4" if "fp4" in str(cfg.sapiens_model) else "bf16"), what,
                    Path(cfg.sapiens_model)))
    if getattr(cfg, "person", "sapiens") == "yoloe":
        out.append(("YOLOE-11L person", "person finder", Path(cfg.yoloe_weights)))
    return out


def plan(audio=False, motor=False, trauma=None):
    """-> [(group, name, what, path, bytes)] for this run. trauma: the Trauma_Thread config, or None."""
    groups = [("audio", audio_models() if audio else []), ("motor", MOTOR if motor else []),
              ("trauma", _trauma_models(trauma) if trauma is not None else []),
              ("ocular", _ocular_models(trauma) if trauma is not None else [])]
    return [(g, n, w, p, _size(p)) for g, ms in groups for n, w, p in ms]


def _size(p):
    p = Path(p)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0


def mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None


def announce(models, tag="loader"):
    """Print the plan and the memory check. -> the estimate in GB (0 when nothing loads)."""
    if not models:
        print(f"[{tag}] No models needed", flush=True)
        return 0.0
    import warm_cache
    warm = warm_cache.groups()                       # already loaded in the warm process
    new = [m for m in models if m[0] not in warm]
    total = sum(m[4] for m in models) / 1e9
    est = (0.0 if warm else ESTIMATE_BASE_GB) + ESTIMATE_PER_GB * sum(m[4] for m in new) / 1e9
    print(f"[{tag}] Models ({len(models)}):", flush=True)
    for i, (g, n, w, p, b) in enumerate(models, 1):
        miss = "" if b else "   !! MISSING: " + str(p)
        state = "  ·  loaded" if g in warm else ""
        print(f"[{tag}]   {g:<6} {n}  ({b / 1e6:.0f} MB){state}{miss}", flush=True)
    if not new:
        print(f"[{tag}] All loaded already", flush=True)
        return 0.0
    free = mem_available_gb()
    if free is None:
        print(f"[{tag}] Memory: ~{est:.1f} GB needed", flush=True)
    elif est > free:
        print(f"[{tag}] !! Memory: ~{est:.1f} GB needed, only {free:.1f} GB free - the run may be killed. "
              f"Stop other programs or use fewer models", flush=True)
    else:
        print(f"[{tag}] Memory: ~{est:.1f} GB needed, {free:.1f} GB free", flush=True)
    return est


@contextlib.contextmanager
def step(group, tag="loader"):
    """with step("audio"): <load> -> "[loader] loading audio ..." / "[loader] audio ready in N s"."""
    t0 = time.time()
    print(f"[{tag}] Loading {group} ...", flush=True)
    yield
    print(f"[{tag}] {group.split(' (')[0].capitalize()} ready  ({time.time() - t0:.0f} s)", flush=True)
