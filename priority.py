"""Evacuation priority, as POST /api/assessment type "evacuation_priority" (ICD 6.4; the DTC's levels 1-4).

2026-11-03 (the user): decided by the MOTOR alertness alone:

    motor ABSENT                                             -> 1  URGENT    rapid evacuation
    motor ABNORMAL                                           -> 2  URGENT    surgery within 24 h
    motor NORMAL (the prompt obeyed, or standing) and an injury on the legs   -> 3  PRIORITY  delayed treatment
    motor NORMAL and no injury on the legs                                    -> 4  ROUTINE

The legs (legs = True / False / None, legs_from = where that came from):
  - the verbal answer, when it did the trauma task (verbal NORMAL and an injury named): an injury on LegLeft /
    LegRight of any type -> True, else False;
  - otherwise the DGX's trauma verdict (vision: Leg-Right / Leg-Left; Audio_Thread waits for it, legs_from_dgx);
  - not known (no DGX, no verdict in time, a leg not seen): standing -> 4 (the legs carry the casualty), else 3.
The verbal alertness does not decide the priority any more.

Motor NOT_TESTABLE / not run (not in the user's rule yet - to be discussed): the rule from before, unchanged
(_table_9b: DTC Systems Competition Rules (Finals, 2026-09-11) Appendix 10.1, Table 9b + Table 10, literal):

    1  Unresponsive AND NOT Deceased     Unresponsive = motor ABSENT AND verbal ABSENT
    2  Abnormal alertness                Abnormal alertness = motor ABNORMAL AND verbal ABNORMAL
    3  Normal alertness AND NOT Ambulatory   (Normal = neither of the above)
    4  Ambulatory OR Deceased            Ambulatory = standing or walking
Deceased is never measured here (no respiration): deceased=True -> 4, as before."""
from icd import INJURY, MOTOR, PRIORITY, VERBAL, norm

MOTOR_RULE = ("NORMAL", "ABNORMAL", "ABSENT")      # the motor labels the user's rule covers


def is_leg(region):
    """LegLeft / LegRight (the triage LLM), Leg-Left / Leg-Right (the DGX), trauma_leg_left / ... (ICD) -> True."""
    s = str(region or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    return s in ("legleft", "legright", "traumalegleft", "traumalegright")


def legs_from_dgx(payload):
    """The DGX's trauma verdict (its POST /verdict JSON: injuries [{region, type}], regions {region: {injury,
    frames_seen}}, judged) -> (legs, detail): True (an injury on a leg), False (both legs seen, no injury on them),
    None (not judged / a leg not seen)."""
    p = payload or {}
    hurt = [f"{i.get('region')} {str(i.get('type')).upper()}" for i in p.get("injuries") or []
            if is_leg(i.get("region")) and str(i.get("type", "")).title() in INJURY]
    if hurt:
        return True, ", ".join(hurt)
    legs = {k: v for k, v in (p.get("regions") or {}).items() if is_leg(k)}
    if p.get("judged") and len(legs) == 2 and all(int((v or {}).get("frames_seen") or 0) > 0 for v in legs.values()):
        return False, "no injury on the legs"
    return None, "the legs not judged" if p.get("judged") else "nothing judged"


def evacuation_priority(verbal, motor, posture=None, deceased=False, legs=None, legs_from=None):
    """verbal / motor: the pipeline's labels (verbal "ABSENT/NOT TESTABLE" = ABSENT); posture: the motor task's
    (lying / sitting / standing / None); legs: an injury on the legs (True / False / None = not known) and legs_from
    (e.g. "verbal answer", "the DGX"). -> {value 1-4, level, rule, why, inputs, terms, rules, complete, gaps,
    legs_text}."""
    v, m = norm(verbal), norm(motor)
    if m not in MOTOR_RULE or deceased:
        return _table_9b(v, m, posture, deceased)
    ambulatory = str(posture or "").lower() in ("standing", "walking")
    known = legs is not None
    hurt = legs is True or (not known and not ambulatory)     # not known: standing -> 4, else 3
    src = f" ({legs_from})" if known and legs_from else ""
    if m == "ABSENT":
        value, rule = 1, "motor ABSENT"
    elif m == "ABNORMAL":
        value, rule = 2, "motor ABNORMAL"
    elif known:
        value, rule = (3, f"motor NORMAL, an injury on the legs{src}") if legs else \
                      (4, f"motor NORMAL, no injury on the legs{src}")
    else:
        value, rule = (4, "motor NORMAL (standing), the legs not known") if ambulatory else \
                      (3, "motor NORMAL, the legs not known" + (f" ({posture})" if posture else ""))
    normal = m == "NORMAL"
    legs_text = None                     # (not known: said by the grey "incomplete: legs not known" instead)
    if normal and known:
        legs_text = f"legs: INJURED{src}" if legs else f"legs: no injury{src}"
    rules = [   # the console's "Rules:" line: the user's 4 rows on this casualty
        dict(value=1, holds=m == "ABSENT", test="motor ABSENT"),
        dict(value=2, holds=m == "ABNORMAL", test="motor ABNORMAL"),
        dict(value=3, holds=normal and hurt, test="motor NORMAL and an injury on the legs (not known: not standing)"),
        dict(value=4, holds=normal and not hurt, test="motor NORMAL and no injury on the legs (not known: standing)")]
    gaps = ["legs not known" + (" (standing)" if ambulatory else "")] if normal and not known else []
    return dict(value=value, level=PRIORITY[value], rule=rule,
                why=f"motor {m}" + (f", legs {'injured' if legs else 'not injured' if known else 'not known'}"
                                    if normal else "") + f", posture {posture or '-'}",
                inputs=dict(verbal=v or None, motor=m, posture=posture or None, deceased=False, legs=legs,
                            legs_from=legs_from if known else None),
                terms=dict(motor=m, legs_injured=legs, ambulatory=ambulatory, deceased=False),
                rules=rules, complete=not gaps, gaps=gaps, legs_text=legs_text)


def _table_9b(v, m, posture, deceased):
    """The rule from before 2026-11-03 (DTC Table 9b + 10, literal), for a motor outside the user's rule (NOT_TESTABLE,
    not run) or a deceased casualty. Unchanged."""
    known_v, known_m = v in VERBAL and v != "NOT_TESTABLE", m in MOTOR and m != "NOT_TESTABLE"
    unresponsive = m == "ABSENT" and v == "ABSENT"
    abnormal = m == "ABNORMAL" and v == "ABNORMAL"
    normal = not unresponsive and not abnormal
    ambulatory = str(posture or "").lower() in ("standing", "walking")
    if unresponsive and not deceased:
        value, rule = 1, "Unresponsive (motor ABSENT and verbal ABSENT), not deceased"
    elif abnormal:
        value, rule = 2, "Abnormal alertness (motor ABNORMAL and verbal ABNORMAL)"
    elif ambulatory or deceased:
        value, rule = 4, "Ambulatory (standing)" if ambulatory else "Deceased"
    else:
        value, rule = 3, "Normal alertness and not ambulatory" + (f" ({posture})" if posture else "")
    gaps = [f"{k} {x.replace('_', ' ') if x else 'NOT RUN'}" for k, x, ok in (("verbal", v, known_v),
                                                                            ("motor", m, known_m)) if not ok]
    rules = [   # Table 9b's rows on this casualty (the console's Priority lines): 1 and 2 come first when two hold
        dict(value=1, holds=unresponsive and not deceased,
             test="unresponsive (motor ABSENT and verbal ABSENT) and not deceased"),
        dict(value=2, holds=abnormal, test="abnormal alertness (motor ABNORMAL and verbal ABNORMAL)"),
        dict(value=3, holds=normal and not ambulatory, test="normal alertness (neither of the above) and not ambulatory"),
        dict(value=4, holds=ambulatory or bool(deceased), test="ambulatory (standing or walking) or deceased")]
    return dict(value=value, level=PRIORITY[value], rule=rule,
                why=f"verbal {v or '-'}, motor {m or '-'}, posture {posture or '-'}",
                inputs=dict(verbal=v or None, motor=m or None, posture=posture or None, deceased=bool(deceased)),
                terms=dict(unresponsive=unresponsive, abnormal_alertness=abnormal, normal_alertness=normal,
                           ambulatory=ambulatory, deceased=bool(deceased)),
                rules=rules, complete=not gaps, gaps=gaps)
