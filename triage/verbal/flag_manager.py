"""Flag management to signal completion of the prompt to the visual pipeline.

Supports:
1. File-based flag (for independent processes / scripts)
2. Status query and blocking wait helpers for the visual pipeline
3. Stdout signal for shell / pipe integration
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional


def clear_flag(flag_path: Path) -> None:
    """Remove any existing flag file so downstream stages do not falsely trigger."""
    flag_path = Path(flag_path)
    if flag_path.exists():
        flag_path.unlink()
        print(f"[*] Cleared previous completion flag: {flag_path.name}")


def set_completion_flag(
    flag_path: Path,
    prompt_text: str,
    duration_sec: float,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write the completion flag file indicating the prompt has finished speaking.

    The flag file contains JSON metadata (timestamp, status, prompt, duration)
    so the visual pipeline has full context.
    """
    flag_path = Path(flag_path).resolve()
    flag_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "status": "PROMPT_COMPLETED",
        "timestamp": time.time(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prompt": prompt_text,
        "duration_seconds": round(duration_sec, 2),
    }
    if extra_metadata:
        data.update(extra_metadata)

    flag_path.write_text(json.dumps(data, indent=2) + "\n")

    # Distinct stdout marker for process piping or log monitors
    print(f"\n==========================================")
    print(f"[FLAG] PROMPT_COMPLETED -> Visual pipeline may now start!")
    print(f"Flag file written to: {flag_path}")
    print(f"==========================================\n")
    return flag_path


def is_prompt_completed(flag_path: Path) -> bool:
    """Check if the prompt completion flag exists."""
    return Path(flag_path).exists()


def wait_for_prompt_completion(
    flag_path: Path,
    timeout_sec: Optional[float] = None,
    poll_interval: float = 0.1,
) -> Dict[str, Any]:
    """Block until the completion flag is present (useful helper for the visual pipeline)."""
    flag_path = Path(flag_path)
    start = time.time()
    while not flag_path.exists():
        if timeout_sec and (time.time() - start) > timeout_sec:
            raise TimeoutError(f"Timed out waiting for prompt flag at {flag_path}")
        time.sleep(poll_interval)

    return json.loads(flag_path.read_text())
