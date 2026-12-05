"""检测器自有 RNG 与显式 JSON 状态钩子，避免续跑时静默重置。"""

import random
import numpy as np

from .artifacts import json_safe
from .config import reject_secrets


def capture_detector_state(detector):
    result = {"rng": {}}
    for name, value in vars(detector).items():
        if isinstance(value, random.Random):
            result["rng"][name] = {"kind": "python", "state": json_safe(value.getstate())}
        elif isinstance(value, np.random.RandomState):
            result["rng"][name] = {"kind": "numpy", "state": json_safe(value.get_state())}
    if hasattr(detector, "checkpoint_state"):
        if not hasattr(detector, "restore_checkpoint_state"):
            raise ValueError("checkpoint_state 需要配套 restore_checkpoint_state")
        result["custom"] = json_safe(detector.checkpoint_state())
    reject_secrets(result)
    return result


def restore_detector_state(detector, state):
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    for name, item in state.get("rng", {}).items():
        target = getattr(detector, name, None)
        if item["kind"] == "python" and isinstance(target, random.Random):
            target.setstate(tuples(item["state"]))
        elif item["kind"] == "numpy" and isinstance(target, np.random.RandomState):
            values = item["state"]
            target.set_state((values[0], np.asarray(values[1], dtype=np.uint32), *values[2:]))
        else:
            raise ValueError("检测器 RNG 结构与断点不一致")
    if "custom" in state:
        if not hasattr(detector, "restore_checkpoint_state"):
            raise ValueError("检测器无法恢复自有状态")
        detector.restore_checkpoint_state(state["custom"])
