#!/usr/bin/env python3
"""The ICD reports, live (teleops 2026-10-22): every report the pipeline writes, shown exactly as it is stored, its
JSON coloured token by token like an IDE. Runs beside the pipeline, in another terminal:

    ./rover.sh server [--server-port N]               (in ~/podman_rover: this file)
    python3 server.py [--server-port N]                --server-port: the reports port (default 9865 - it never changes)
It always runs on the same machine as the pipeline (rover.sh): it reads 127.0.0.1, no address to give (2026-10-22,
the user).

How it gets them: the pipeline serves its reports on the network (icd.serve_reports, port 9865 unless the pipeline was
started with --server-port, read-only):
    GET /reports                              -> the list (casualty, file, mtime, size)
    GET /reports/casualty_NN/<file>.json      -> the file's bytes, exactly as stored
This program asks for the list every --interval seconds and shows each report written from now on, as it is written -
never the earlier casualties' (2026-10-22, the user: the reports already there when it connects are left out). Each
one's two-line header names the file and says whether it is a valid ICD 6.4 POST /api/assessment body; the JSON below
it is the file, byte for byte. The terminal is cleared once at the start.

Standard library only: any Python 3.8+.
NO_COLOR=1: no colours. Ctrl-C: quit."""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

PORT = 9865                                     # the pipeline's reports port (icd.REPORTS_PORT; --server-port)
INTERVAL_S = 1.0

# the ICD's POST /api/assessment (section 6.4): the fields, the types, the values
FIELDS = ("casualty_id", "team", "system", "type", "value", "time_ago")
REQUIRED = ("casualty_id", "team", "system", "type", "value")
VALUES = {"evacuation_priority": {1, 2, 3, 4}, "alertness_ocular": {0, 1, 2},
          "alertness_verbal": {0, 1, 2, 3}, "alertness_motor": {0, 1, 2, 3},
          **{f"trauma_{r}": {0, 1, 2, 3} for r in ("head", "torso_back", "torso_front", "leg_right", "leg_left",
                                                     "arm_right", "arm_left")}}

# colours (256-colour ANSI), as VS Code's Dark+ theme shows JSON
COLOR = os.environ.get("NO_COLOR") is None
C = {"key": "38;5;117", "string": "38;5;173", "number": "38;5;151", "literal": "38;5;75", "brace": "38;5;220",
     "punct": "38;5;250", "dim": "38;5;244", "ok": "38;5;114", "bad": "38;5;203", "warn": "38;5;221",
     "title": "1;38;5;255"}
TOKEN = re.compile(r'(?P<string>"(?:[^"\\]|\\.)*")|(?P<number>-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)'
                   r'|(?P<literal>\btrue\b|\bfalse\b|\bnull\b)|(?P<brace>[{}\[\]])|(?P<punct>[:,])|(?P<space>\s+)'
                   r'|(?P<other>.)', re.S)


def paint(kind, text):
    return f"\x1b[{C[kind]}m{text}\x1b[0m" if COLOR and kind in C else text


def highlight(text):
    """The JSON text, unchanged, with every token coloured: keys, strings, numbers, true / false / null, braces and
    brackets, colons and commas. Whitespace and order stay exactly as stored."""
    out, toks = [], list(TOKEN.finditer(text))
    for i, m in enumerate(toks):
        kind, tok = m.lastgroup, m.group()
        if kind == "string":                         # a key: the next token that is not whitespace is ':'
            nxt = next((t for t in toks[i + 1:] if t.lastgroup != "space"), None)
            kind = "key" if nxt is not None and nxt.group() == ":" else "string"
        out.append(tok if kind in ("space", "other") else paint(kind, tok))
    return "".join(out)


def icd_problems(text):
    """Is this a valid ICD 6.4 body? -> what is wrong (empty: valid)."""
    try:
        b = json.loads(text)
    except ValueError as e:
        return [f"not JSON ({e})"]
    if not isinstance(b, dict):
        return ["not a JSON object"]
    out = [f"missing {k}" for k in REQUIRED if k not in b]
    out += [f"field {k!r} is not in the ICD" for k in b if k not in FIELDS]
    cid = b.get("casualty_id")
    if "casualty_id" in b and not (type(cid) is int and 0 <= cid <= 99):
        out.append(f"casualty_id {cid!r} is not an integer 0-99")
    for k in ("team", "system", "type"):
        if k in b and not isinstance(b[k], str):
            out.append(f"{k} is not a string")
    if isinstance(b.get("system"), str) and not re.fullmatch(r"[A-Za-z0-9_]{1,10}", b["system"]):
        out.append("system: 1-10 letters, digits or _")
    t, v = b.get("type"), b.get("value")
    if "type" in b and t not in VALUES:
        out.append(f"type {t!r} is not an ICD type")
    elif "value" in b and not (type(v) is int and v in VALUES[t]):
        out.append(f"value {v!r} is not allowed for {t}")
    if "time_ago" in b and not (type(b["time_ago"]) is int and b["time_ago"] >= 0):
        out.append("time_ago is not a non-negative integer")
    return out


def get(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def show(base, row):
    """One report: its header, then the file exactly as stored (coloured)."""
    raw = get(base + row["path"]).decode("utf-8")
    bad = icd_problems(raw)
    stamp = time.strftime("%H:%M:%S", time.localtime(row["mtime"]))
    line1 = paint("dim", "── ") + paint("title", f"casualty {row['casualty_id']:02d}") + paint("dim", f" · {row['file']}")
    line2 = paint("dim", f"   {stamp} · ") + (paint("ok", "ICD valid") if not bad else
                                              paint("bad", "NOT ICD: " + "; ".join(bad)))
    sys.stdout.write("\n" + line1 + "\n" + line2 + "\n")
    sys.stdout.write(highlight(raw) + ("" if raw.endswith("\n") else "\n"))
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="Show the pipeline's ICD reports live, exactly as stored.")
    ap.add_argument("--server-port", type=int, default=PORT, help=f"the pipeline's reports port (default {PORT})")
    ap.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between two looks (default 1)")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.server_port}"        # the pipeline is on this machine (rover.sh beside it)
    if sys.stdout.isatty():                         # a clean terminal, once
        sys.stdout.write("\033[H\033[2J\033[3J")
    print(paint("title", "ICD reports") + paint("dim", f"  ·  port {a.server_port}  ·  Ctrl-C to quit"), flush=True)
    seen, first, down = {}, True, None                # first look: what is there already is not shown
    while True:
        try:
            rows = json.loads(get(base + "/reports"))["reports"]
            if down is not False:
                print(paint("ok", "Connected to the pipeline") + paint("dim", "  ·  new reports appear here"), flush=True)
                down = False
            new = [r for r in rows if seen.get(r["path"]) != (r["mtime"], r["size"])]
            for r in sorted(new, key=lambda r: (r["casualty_id"], r["file"])):   # sending order
                if not first:
                    try:
                        show(base, r)
                    except (OSError, ValueError) as e:
                        print(paint("warn", f"{r['path']}: not read ({e}) - trying again"), flush=True)
                        continue
                seen[r["path"]] = (r["mtime"], r["size"])
            first = False
        except (OSError, ValueError, KeyError):
            if down is not True:
                print(paint("warn", "Waiting for the pipeline (./rover.sh teleops ...)"), flush=True)
                down = True
        time.sleep(a.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
