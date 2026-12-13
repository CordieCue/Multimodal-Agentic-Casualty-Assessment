"""YOLO pose + nearest-person tracking + keypoint posture rules, plugged into MOVEMENT's analysis."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOVEMENT_DIR = ROOT.parent / "Motor_Alertness" / "MOVEMENT"
WEIGHTS_DIR = ROOT / "weights"

# MOVEMENT is imported as a package (`movement.analysis`, `movement.pose`, ...).
if str(MOVEMENT_DIR) not in sys.path:
    sys.path.insert(0, str(MOVEMENT_DIR))
