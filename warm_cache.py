"""Models kept loaded across runs - the warm process (./rover.sh load ... / unload, warm.py).

Inside the warm process (TELEOPS_WARM_DAEMON=1) every run asks here for its models: loaded already
-> reused, else loaded once and kept. Anywhere else this is a pass-through (each run loads its own).
Also tracks what a run opened that must not outlive it in a long-lived process (HTTP servers,
camera sources), so warm.py can close them after each run. This module is never reloaded."""
from __future__ import annotations

import os

WARM = os.environ.get("TELEOPS_WARM_DAEMON") == "1"
_MODELS = {}                 # key -> object
_GROUPS = set()              # "audio" | "motor" | "trauma" loaded here
_OPEN = []                   # (object, closer) opened by the current run


def _load(group, factory):
    """factory() -> the run's TIMINGS: models / load <group> (timings.py)."""
    import time
    t = time.perf_counter()
    obj = factory()
    try:
        import timings
        timings.add("models", f"load the {group} models", time.perf_counter() - t)
    except Exception:
        pass
    return obj


def get(key, group, factory):
    """The model(s) for `key`: kept in the warm process, else simply factory()."""
    if not WARM:
        return _load(group, factory)
    if key in _MODELS:
        print(f"[loader] {group.capitalize()}: already loaded", flush=True)
        return _MODELS[key]
    obj = _load(group, factory)
    _MODELS[key] = obj
    _GROUPS.add(group)
    return obj


def groups():
    return set(_GROUPS)


def names():
    """-> ["Sapiens2 0.8B FP4 (trauma)", ...]: the full names of the models held here."""
    import loader
    out = []
    for key in _MODELS:
        group = key[0]
        if group == "audio":
            out += [f"{n} (audio)" for n, _, _ in loader.audio_models()]
        elif group == "motor":
            out += [f"{n} (motor)" for n, _, _ in loader.MOTOR]
        elif group == "ocular":
            out += [f"{n} (ocular)" for n, _, _ in loader.OCULAR]
        elif group == "trauma":                      # key: ("trauma", person, sapiens, sapiens_model, yoloe)
            _, person, sapiens, model, _ = key
            if sapiens:
                out.append(f"Sapiens2 0.8B {'FP4' if 'fp4' in str(model) else 'bf16'} (trauma)")
            if person == "yoloe":
                out.append("YOLOE-11L person (trauma)")
    return out


def track(obj, closer):
    """Something a run opened (closer(obj) undoes it) - closed by warm.py after the run."""
    if WARM:
        _OPEN.append((obj, closer))
    return obj


def close_tracked():
    while _OPEN:
        obj, closer = _OPEN.pop()
        try:
            closer(obj)
        except Exception as e:                       # one stuck object never blocks the others
            print(f"[warm] !! could not close {type(obj).__name__}: {e}", flush=True)
