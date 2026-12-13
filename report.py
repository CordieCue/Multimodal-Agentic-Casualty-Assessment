"""The casualty's REPORT at the verdict (teleops 2026-10-21): the Report and Priority components of the console,
and the casualty's Gate 3 ICD bodies (icd.py). Pure functions - Audio_Thread prints the lines and saves the file.

Every line follows one pattern:  Name: VALUE  ·  detail  ·  detail   (values in CAPITALS, no arrows), coloured by
[[colour:text]] markup that colorize.py paints (red = urgent / bad, yellow = degraded, blue = normal / routine)."""
import icd

NICE_REGION = {"trauma_head": "Head", "trauma_torso_front": "Torso-Front", "trauma_torso_back": "Torso-Back",
               "trauma_arm_right": "Arm-Right", "trauma_arm_left": "Arm-Left", "trauma_leg_right": "Leg-Right",
               "trauma_leg_left": "Leg-Left"}
SEP = "  ·  "


def word(label):
    """A label as the console shows it: CAPITALS, 'NOT TESTABLE' with a space."""
    return str(label or "").strip().upper().replace("_", " ").replace("NON-TESTABLE", "NOT TESTABLE") or "-"


def casualty_report(n, cid, audio, motor, ocular, prio, verbal_report=None, t_ocular=None, t_audio=None,
                    t_motor=None, t_verdict=None, clip_sec=10, ocular_from="angle 1",
                    trauma_by="the DGX judges the trauma angles", label=None):
    """-> (lines [(component, text, detail)], packets). n = the ICD casualty_id; verbal_report = Audio_Thread's
    trauma_report() (the injuries the casualty named, when the verbal answer did the trauma task); ocular_from: the
    ocular task's window(s) and trauma_by: no longer shown (2026-10-22, less text), kept for the callers.
    The lines show only what is NEW at the verdict (2026-10-22, the user: no prediction / decision shown twice - one
    report per field in Gate 3): the priority and its rules. The ocular, verbal and motor decisions have their own
    lines when they are made ("Ocular: ...", "Verbal result: ...", "Motor result: ..."); the packets hold them all."""
    packets, lines = [], []
    labels = (("Ocular", "alertness_ocular", ocular and ocular.get("ocular_alertness"), icd.OCULAR, t_ocular,
               ocular_from if ocular else ""),
              ("Verbal", "alertness_verbal", audio.get("verbal_alertness"), icd.VERBAL, t_audio,
               f"take {audio.get('kept_attempt')}" if audio.get("kept_attempt") else ""),
              ("Motor", "alertness_motor", motor and motor.get("motor_alertness"), icd.MOTOR, t_motor, ""))
    for name, typ, lab, table, t, src in labels:
        code = table.get(icd.norm(lab))
        if code is None:                                  # not run / dummy / bypassed: nothing to report
            continue
        packets.append(icd.packet(n, typ, code, t, source=f"{name.lower()} {src}".strip()))
    for i in (verbal_report or {}).get("injuries", []):
        typ, val = icd.region_type(i.get("region")), icd.INJURY.get(str(i.get("type", "")).title())
        if typ and val is not None:
            packets.append(icd.packet(n, typ, val, t_audio, source=f"verbal answer, take {verbal_report.get('attempt')}"))
    packets.append(icd.packet(n, "evacuation_priority", prio["value"], t_verdict, source=f"priority: {prio['rule']}"))

    # (short, 2026-10-22, the user: no internal names / paths / explanations on the console)
    lines.append(("Report", icd.mark("bold", f"REPORT{SEP}{label or f'casualty {n}'}"), False))
    # (the alertness cells and the injuries named were shown when decided - not again here)
    lines.append(("Priority", "Evacuation priority: " + icd.colored("evacuation_priority", prio["value"],
                  f"{prio['value']} {prio['level'].split(' - ')[0]}") + f"{SEP}{prio['level'].split(' - ')[-1]}"
                  f"{SEP}rule {prio['value']}"
                  + (f"{SEP}{prio['legs_text']}" if prio.get("legs_text") else "")   # motor NORMAL: the legs (11-03)
                  + (f"{SEP}" + icd.mark("grey", "incomplete: " + ", ".join(prio["gaps"])) if prio["gaps"] else ""),
                  False))
    lines += priority_lines(prio)
    return lines, packets


def priority_lines(prio):
    """How the evacuation priority was decided (DTC Table 9b / 10; it depends on the motor + verbal alertness and the
    posture - not on the ocular): each of the table's 4 rows on this casualty, YES / NO. (Its inputs are not repeated:
    each was shown when decided - 2026-10-22, the user; they stay in prio["inputs"] for the files.)"""
    out = []
    rules = []                                        # one line (2026-10-22, the user: less text): "1 URGENT NO  ·  ..."
    for r in prio.get("rules") or []:
        level = icd.PRIORITY[r["value"]].split(" - ")[0]
        yes = icd.colored("evacuation_priority", r["value"], "YES") if r["holds"] else icd.mark("grey", "NO")
        rules.append(f"{r['value']} {level} {yes}")
    if rules:
        out.append(("Priority", "Rules: " + SEP.join(rules), False))
    return out


# ---- the FINAL REPORT (2026-10-21): the casualty's own results + the DGX's trauma verdict, on the NX AND the DGX
def nx_report(n, cid, lines, packets, audio, motor, ocular, prio, verbal_report=None):
    """The rover's half of the FINAL REPORT, from casualty_report()'s lines / packets: what goes into the casualty's
    run record ("nx_report", read by the DGX on /runs) - its results, its lines as they show, its ICD bodies."""
    import time
    alert = next((t for c, t, _ in lines if c == "Report" and t.startswith("Ocular: ")), None)
    head = next((t for c, t, _ in lines if c == "Report" and "REPORT" in t), "")
    label = head.split(SEP, 1)[1].rstrip("]") if SEP in head else None      # this run's number (+ global)
    pr = [t for c, t, _ in lines if c == "Priority"]
    named = [dict(region=i.get("region"), type=i.get("type")) for i in (verbal_report or {}).get("injuries", [])]
    shown = [("Report", alert)] if alert else []
    if named:
        shown.append(("Report", "Injuries named: " + ", ".join(
            f"{NICE_REGION.get(icd.region_type(i['region']), i['region'])} "
            + icd.colored("trauma_", icd.INJURY.get(str(i["type"]).title()), word(i["type"])) for i in named)))
    shown += [("Priority", t) for t in pr[:1]]
    return dict(casualty=cid, casualty_id=n, label=label, at=round(time.time(), 3),
                alertness=dict(ocular=ocular and ocular.get("ocular_alertness"), verbal=audio.get("verbal_alertness"),
                               motor=motor and motor.get("motor_alertness")),
                posture=motor and motor.get("posture"),
                priority={k: prio.get(k) for k in ("value", "level", "rule", "rules", "gaps", "legs_text")},
                injuries_named=named, packets=packets, lines=[list(x) for x in shown],
                rule_lines=[["Priority", t] for t in pr[1:]])


def final_report(nx, dgx, rules=False):
    """The casualty's FINAL REPORT -> (lines [(component, text)], packets): its own results (nx: nx_report()) and the
    DGX's trauma verdict (dgx: what the DGX receiver POSTs to /verdict); either may be None (not received).
    rules: also the priority's rule-by-rule lines (the DGX shows them here; the NX showed them at the verdict)."""
    base = nx or dgx or {}
    n = base.get("casualty_id")
    out = [("Report", icd.mark("bold", f"FINAL REPORT{SEP}{(nx or {}).get('label') or f'casualty {n}'}"))]
    nxl = [tuple(x) for x in (nx or {}).get("lines") or []] or \
        [("Report", "Alertness: " + icd.mark("grey", "NOT RECEIVED") + f"{SEP}the rover's own results did not come")]
    dgl = [tuple(x) for x in (dgx or {}).get("lines") or []] or \
        [("Report", "Trauma (DGX): " + icd.mark("grey", "NOT RECEIVED") + f"{SEP}no verdict from the DGX")]
    out += nxl[:1] + dgl + nxl[1:]
    if rules:
        out += [tuple(x) for x in (nx or {}).get("rule_lines") or []]
    from gate3_submission import ordered
    return out, ordered(icd.merge((nx or {}).get("packets"), (dgx or {}).get("packets")))
