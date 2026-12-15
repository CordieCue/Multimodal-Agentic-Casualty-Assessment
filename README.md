# Multimodal Agentic Casualty Assessment

This repository is a structured public snapshot of an upstream Gate-3 rover casualty-assessment pipeline. Its code comes from the upstream `time-optimised` branch at commit `b8d37f5`. That is the last commit before `2968da8` added a separate CH8/F-key path that creates predetermined reports. The CH8-to-HOLD path in this snapshot starts the **normal assessment**, not a predetermined report.

Here, *agentic* refers to event-driven coordination of sensing, prompts, decisions, evidence capture, and reporting. A human pilot still drives the rover and changes its position for another camera angle. This is research software for a simulated challenge, not a clinically validated diagnostic system.

## Pipeline

[![Data flow of one casualty assessment, from the HOLD trigger through the sensing branches and the DGX vision service to the reports](docs/data-flow.svg)](docs/data-flow.svg)

*Data flow of one casualty assessment in this snapshot. Select the diagram to open it at full size.*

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

## Field testing

These frames come from our own tests of the pipeline: team members, some wearing injury makeup, recorded by the rover's camera in a tent, indoors, in a garden at night and on a playing field. Each folder in [`docs/testing/`](docs/testing/) has the raw frame (`input.jpg`), the Sapiens2 body regions (`sapiens.jpg`), the Qwen3.5 label for each region (`qwen.jpg`), a side-by-side `overview.jpg` and the prediction JSON. Faces are blurred. The trauma model itself lives in the separate [Region-Aware-Trauma-VLM](https://github.com/CordieCue/Region-Aware-Trauma-VLM) repository.

![Field test: a team member lying on grass with an open wound on the raised right leg; input, Sapiens2 regions and Qwen3.5 labels](docs/testing/06_lying_open_leg_wound/overview.jpg)

| | Test | Pipeline output |
| --- | --- | --- |
| T1 | [Sitting on the floor, tent](docs/testing/01_tent_sitting_on_floor/) | No injury; every visible region None |
| T2 | [Side view on a chair, tent](docs/testing/02_tent_side_view_on_chair/) | No injury; hidden arm and leg not assessable |
| T3 | [Standing, arms crossed, at night](docs/testing/03_standing_outdoors_at_night/) | No injury; regions found in low light |
| T4 | [Sitting cross-legged, eyes closed](docs/testing/04_sitting_indoors_eyes_closed/) | No injury |
| T5 | [Lying down, arm wound](docs/testing/05_lying_open_arm_wound/) | Arm-Right **Open** |
| T6 | [Lying down, leg raised](docs/testing/06_lying_open_leg_wound/) | Leg-Right **Open** |

![Tent test: input, Sapiens2 regions and Qwen3.5 labels for a team member sitting on the floor](docs/testing/01_tent_sitting_on_floor/overview.jpg)

![Night test: input, Sapiens2 regions and Qwen3.5 labels for a team member standing in a garden](docs/testing/03_standing_outdoors_at_night/overview.jpg)

![Field test: input, Sapiens2 regions and Qwen3.5 labels for a team member lying with an arm wound](docs/testing/05_lying_open_arm_wound/overview.jpg)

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
