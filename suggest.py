#!/usr/bin/env python3
"""The launchers' typo checker. argv: <known flags (space-separated)> <the original command> <args...>
Prints nothing when every flag is known. Otherwise line 1: the bad flags, line 2: per-flag hints,
line 3 (only when EVERY bad flag has a confident match): the whole corrected command."""
import difflib
import shlex
import sys

known = sorted(set(sys.argv[1].split()))
cmd, args = sys.argv[2], sys.argv[3:]


def closest(flag):
    c = difflib.get_close_matches(flag.replace("_", "-"), known, 1, 0.6) or \
        difflib.get_close_matches(flag, known, 1, 0.6)
    return c[0] if c else None


fix = {}
for i, a in enumerate(args):
    if a.startswith("--"):
        f = a.split("=", 1)[0]
        if f not in known:
            fix[a] = closest(f)
    elif a.startswith("-") and len(a) > 2 and not a[1].isdigit():   # one dash: -skip-motor
        fix[a] = ("-" + a) if ("-" + a) in known else closest("-" + a)
    elif ("--" + a) in known:                                        # no dash: skip-motor
        prev = args[i - 1] if i else ""
        if not (prev.startswith("--") and prev not in known):        # (not the value of a flag)
            fix[a] = "--" + a
if not fix:
    sys.exit(0)
print(" ".join(fix))
print("; ".join(f"{b} -> {g or '?'}" for b, g in fix.items()))
if cmd and all(fix.values()):
    try:
        toks = shlex.split(cmd)
        print(shlex.join([fix.get(t, t) for t in toks]))
    except ValueError:
        pass
