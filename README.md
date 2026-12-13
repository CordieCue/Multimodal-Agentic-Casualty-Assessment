# Multimodal Agentic Casualty Assessment

This repository is a structured public snapshot of an upstream Gate-3 rover casualty-assessment pipeline. Its code comes from the upstream `time-optimised` branch at commit `b8d37f5`. That is the last commit before `2968da8` added a separate CH8/F-key path that creates predetermined reports. The CH8-to-HOLD path in this snapshot starts the **normal assessment**, not a predetermined report.

Here, *agentic* refers to event-driven coordination of sensing, prompts, decisions, evidence capture, and reporting. A human pilot still drives the rover and changes its position for another camera angle. This is research software for a simulated challenge, not a clinically validated diagnostic system.

## Pipeline

1. A HOLD event starts one casualty assessment. The controller coordinates verbal, motor, ocular, and trauma work while tracking the casualty and recording evidence.
2. The verbal branch steers and enhances eight-microphone audio, transcribes it with Whisper, and uses a fine-tuned LFM2.5-350M model to classify verbal alertness and stated injuries. The `triage/verbal_nulling/` chain adds direction-of-arrival tracking and optimized speech processing.
3. The motor branch uses YOLO11m-pose and tracking to evaluate posture, an arm-raise response, and movement. The ocular branch assesses eye state from camera frames.
4. The rover selects trauma image crops and exposes them to a separate DGX vision-language inference service. That service and its model weights are **outside this repository**.
5. The controller combines available findings into field reports and an evacuation-priority decision. Report output depends on the configured hardware and runtime services.

The source tree is kept at the repository root, matching the `time-optimised` branch. The original [source README](SOURCE_README.md), [pipeline notes](PIPELINE.md), and [environment notes](ENVIRONMENT.md) are included for implementation detail. Those notes contain deployment-specific paths and earlier behavior descriptions; use the source code and this snapshot's commit as the authority for this version.

## Main modules

| Path | Role |
| --- | --- |
| [`Audio_Thread.py`](Audio_Thread.py) | Assessment state machine and branch coordination |
| [`Trauma_Thread.py`](Trauma_Thread.py) | Camera capture, crop publication, and DGX handoff |
| [`triage/verbal_nulling/`](triage/verbal_nulling/) | Directional audio, enhancement, transcription, and verbal triage |
| [`triage/motor/`](triage/motor/) | Pose tracking, response tests, and motor-alertness decision |
| [`ocular/`](ocular/) | Eye and ocular-alertness processing |
| [`priority.py`](priority.py) and [`icd.py`](icd.py) | Priority rules and field reports |
| [`rc.py`](rc.py) and [`mavros_bridge.py`](mavros_bridge.py) | Terminal, RC, and MAVROS mode inputs |

## Inspect and verify

The repository does not include model weights, recordings, rover hardware, the container launchers, or the DGX inference service. The full pipeline therefore cannot run from this checkout alone. Source-only checks include:

```bash
python3 -m compileall -q .
python3 tests/casualty_flow_check.py
python3 tests/pico_sim_test.py
```

Do not run `push_branch.sh` as a public-repository update command. It is the original team's deployment-specific synchronization script, retained as part of the source snapshot.

## Provenance

This public repository has its own Git history. It is a source copy from the upstream branch at the commit above, not a branch of the organization repository. The source branch has no license file; no reuse license is claimed here. Obtain permission from the rights holders before redistributing or reusing code beyond applicable rights.
