"""A casualty's Gate 3 submission sequence, as a markdown file (teleops 2026-10-21; the user's template "Casualty 12:
Gate 3 Assessment Submission Sequence"): one POST /api/assessment per field, sent one at a time in this order -
motor, ocular and verbal alertness, each injured region (head to left leg), the evacuation priority - each body as
JSON with what its value means (ICD Rev 4, 6.4).

    <casualty>/gate3_submission.md          on the NX (Audio_Thread: at the verdict, again with the FINAL REPORT)
    <results>/<run_id>/gate3_submission.md  on the DGX (~/receive/dgx_trauma_live.py, with its FINAL REPORT)

This file is copied unchanged to ~/receive on the DGX (no other teleops code is needed there). Nothing is sent here."""
from pathlib import Path

ENDPOINT = "/api/assessment"
ORDER = ["alertness_motor", "alertness_ocular", "alertness_verbal", "trauma_head", "trauma_torso_front",
         "trauma_torso_back", "trauma_arm_right", "trauma_arm_left", "trauma_leg_right", "trauma_leg_left",
         "evacuation_priority"]
FIELD = {"alertness_motor": "Motor alertness", "alertness_ocular": "Ocular alertness",
         "alertness_verbal": "Verbal alertness", "trauma_head": "Head trauma", "trauma_torso_front": "Torso front trauma",
         "trauma_torso_back": "Torso back trauma", "trauma_arm_right": "Right arm trauma",
         "trauma_arm_left": "Left arm trauma", "trauma_leg_right": "Right leg trauma",
         "trauma_leg_left": "Left leg trauma", "evacuation_priority": "Evacuation priority"}
REGION = {"trauma_head": "Head", "trauma_torso_front": "Torso front", "trauma_torso_back": "Torso back",
          "trauma_arm_right": "Right arm", "trauma_arm_left": "Left arm", "trauma_leg_right": "Right leg",
          "trauma_leg_left": "Left leg"}
MEANING = {   # ICD 6.4 / DTC Tables 9b, 10, 11, 13
    "alertness_motor": {0: "normal (walking, standing or sitting unsupported, coordinated movement)",
                        1: "abnormal (lying or sitting supported, minimal limb movement)",
                        2: "absent (no limb movement)", 3: "not testable"},
    "alertness_ocular": {0: "eyes open", 1: "eyes closed", 2: "not testable"},
    "alertness_verbal": {0: "normal (coherent, relevant speech)", 1: "abnormal (confused or pain- / distress-related "
                         "speech)", 2: "absent (no vocalization)", 3: "not testable"},
    "trauma": {0: "amputation", 1: "open", 2: "closed", 3: "burn"},
    "evacuation_priority": {1: "urgent, unresponsive and not deceased, needs rapid evacuation",
                            2: "urgent, abnormal alertness, needs surgery within 24 h",
                            3: "priority, normal alertness and not ambulatory, delayed treatment",
                            4: "routine, ambulatory or deceased"},
}
STATE = {1: "Motor absent", 2: "Motor abnormal",              # the priority's rule (2026-11-03, the user: the motor)
         3: "Motor normal, an injury on the legs", 4: "Motor normal, no injury on the legs"}


def ordered(packets):
    """The packets in the submission order (ORDER; unknown types last, as they came)."""
    rank = {t: i for i, t in enumerate(ORDER)}
    return sorted(packets or [], key=lambda p: rank.get(p["body"]["type"], len(ORDER)))


def meaning(type_, value):
    return MEANING["trauma" if str(type_).startswith("trauma_") else type_].get(value, "unknown value")


def markdown(packets, pending_trauma=False, now=None):
    """-> the markdown text. pending_trauma: the DGX's trauma verdict is not in yet (said in the scenario). time_ago:
    whole seconds from each packet's observation (assessed_at) to now, as in the report files (icd.write_reports)."""
    import json
    import time
    now = time.time() if now is None else now
    packets = [dict(p, body=dict(p["body"], time_ago=max(0, int(round(now - p["assessed_at"]))))
                    if p.get("assessed_at") is not None else p) for p in ordered(packets)]
    body0 = packets[0]["body"] if packets else {}
    cid, system, team = body0.get("casualty_id", "?"), body0.get("system", "<system>"), body0.get("team", "<team>")
    placeholder = team in ("TEAM", "", None)
    show = (lambda b: dict(b, team="<team>")) if placeholder else (lambda b: b)
    prio = next((p["body"]["value"] for p in packets if p["body"]["type"] == "evacuation_priority"), None)
    injuries = [f"{REGION[p['body']['type']]} {meaning(p['body']['type'], p['body']['value'])}" for p in packets
                if p["body"]["type"] in REGION]
    L = [f"# Casualty {cid}: Gate 3 Assessment Submission Sequence", "",
         f"Endpoint for every request: `POST {ENDPOINT}`", "",
         "Each request carries one `type` and one `value`. Send them one at a time, in the order below, and wait for "
         "each response before sending the next.", ""]
    L += (["Replace `<team>` with your team ID from checkout and keep `system` as the name registered for this UxS.", ""]
          if placeholder else [f"Team `{team}`, system `{system}` (the environment's `DTC_TEAM` / `DTC_SYSTEM`).", ""])
    L += ["## Scenario", "", f"- Casualty ID: {cid}", f"- System: {system}"]
    if prio in STATE:
        L.append(f"- {STATE[prio]}")
    L += [f"- {i[0].upper()}{i[1:]}" for i in injuries]
    if pending_trauma:
        L.append("- Trauma: waiting for the DGX's verdict (this file is written again when it is in)")
    elif not injuries:
        L.append("- No injury found")
    L += ["", "## Sequence", ""]
    if not packets:
        L += ["Nothing to send: no field was assessed.", ""]
    for k, p in enumerate(packets, 1):
        b = p["body"]
        L += [f"### {k}. {FIELD.get(b['type'], b['type'])}", "", "```json", json.dumps(show(b)), "```", "",
              f"Value {b['value']} = {meaning(b['type'], b['value'])}.", ""]
    L += ["## Value reference", "", "| Type | Values |", "|---|---|",
          "| `alertness_ocular` | 0 open, 1 closed, 2 not testable |",
          "| `alertness_verbal` | 0 normal, 1 abnormal, 2 absent, 3 not testable |",
          "| `alertness_motor` | 0 normal, 1 abnormal, 2 absent, 3 not testable |",
          "| `trauma_*` (all seven fields) | 0 amputation, 1 open, 2 closed, 3 burn |",
          "| `evacuation_priority` | 1 urgent (rapid evacuation), 2 urgent (abnormal alertness, surgery within 24 h), "
          "3 priority, 4 routine |", "",
          "## Expected response", "", "Success:", "", "```", "HTTP/1.1 201 Created", "```", "",
          "The body contains `report_id`, `report_timestamp`, and `report_status`. A `report_status` of `accepted` "
          "means the report was scored.", "",
          "## Notes", "",
          "- The ICD's type list uses `alertness_motor`, but its value section is titled `alertness_movement`. Confirm "
          "the exact string with the challenge organizers before the run.",
          "- Don't send the same `type` twice for the same casualty in one run. A repeat may return `duplicate id`.",
          "- `time_ago` = the seconds from each observation to when this file was written. Sent later: add the "
          "seconds since then (the observations' times are `assessed_at` in `icd_assessment.json`).",
          "- Log every request and response, including errors.", ""]
    return "\n".join(L)


def write(path, packets, pending_trauma=False):
    """markdown() -> path (gate3_submission.md). -> the path."""
    Path(path).write_text(markdown(packets, pending_trauma))
    return Path(path)
