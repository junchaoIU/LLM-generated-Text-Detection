"""显式资源边界：进程间 GPU 租约、CPU 线程及观测式显存预算。"""

import gc
import os
import sys
import threading
import time
from pathlib import Path

_local = threading.local()
_process_lock = threading.RLock()


class ResourceSession:
    def __init__(self, spec, check_cancel=None):
        self.spec, self.check_cancel = spec, check_cancel
        self.handles, self.previous_threads = [], None
        self.owner = False
        self.statistics = {}

    def __enter__(self):
        nested = getattr(_local, "session", None)
        if nested is not None:
            return nested
        _process_lock.acquire()
        self.owner = True
        try:
            try:
                import torch
            except ModuleNotFoundError as error:
                if error.name != "torch":
                    raise
                torch = None
            self.torch = torch
            devices = (
                list(range(torch.cuda.device_count()))
                if torch is not None and torch.cuda.is_available()
                else []
            )
            if devices and self.spec.exclusive_gpu:
                import fcntl

                root = Path(self.spec.lease_directory).resolve()
                root.mkdir(parents=True, exist_ok=True)
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                identities = []
                for index in devices:
                    properties = torch.cuda.get_device_properties(index)
                    identities.append(
                        str(
                            getattr(properties, "uuid", None)
                            or (
                                visible[index] if index < len(visible) and visible[index] else index
                            )
                        )
                    )
                import hashlib

                for identity in sorted(set(identities)):
                    path = root / (hashlib.sha256(identity.encode()).hexdigest() + ".lock")
                    handle = path.open("a+")
                    self.handles.append(handle)
                    start = time.monotonic()
                    while True:
                        if self.check_cancel:
                            self.check_cancel()
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() - start >= self.spec.lease_timeout_seconds:
                                raise TimeoutError("GPU 租约等待超时；未自动降低精度或改变算法")
                            time.sleep(0.05)
            if torch is not None and self.spec.cpu_threads is not None:
                self.previous_threads = torch.get_num_threads()
                torch.set_num_threads(self.spec.cpu_threads)
            for index in devices:
                torch.cuda.reset_peak_memory_stats(index)
            self.devices = devices
            _local.session = self
            self.check()
            return self
        except BaseException:
            self._release()
            raise

    def check(self):
        if self.check_cancel:
            self.check_cancel()
        torch = getattr(self, "torch", None)
        peaks = {str(i): torch.cuda.max_memory_allocated(i) for i in getattr(self, "devices", [])}
        self.statistics = {
            "cpu_threads": torch.get_num_threads() if torch is not None else None,
            "gpu_peak_allocated_bytes": peaks,
            "exclusive_gpu_requested": self.spec.exclusive_gpu,
            "gpu_lease_acquired": bool(self.handles),
            "gpu_memory_limit_mb": self.spec.gpu_memory_limit_mb,
            "budget_enforcement": "observed_at_batch_or_task_boundary_not_hard_allocation_cap",
        }
        if self.spec.gpu_memory_limit_mb and any(
            v > self.spec.gpu_memory_limit_mb * 1024**2 for v in peaks.values()
        ):
            raise MemoryError("实际峰值显存超过显式预算；未自动量化、截断或改变算法")

    def _release(self):
        try:
            if self.previous_threads is not None:
                self.torch.set_num_threads(self.previous_threads)
        finally:
            for handle in self.handles:
                handle.close()
            self.handles.clear()
            if getattr(_local, "session", None) is self:
                del _local.session
            if self.owner:
                self.owner = False
                _process_lock.release()

    def __exit__(self, exc_type, exc, tb):
        if not self.owner:
            return False
        try:
            if exc_type is None:
                self.check()
        finally:
            self._release()
        return False


def check_resources():
    session = getattr(_local, "session", None)
    if session is not None:
        session.check()


def release_detector(detector):
    """仅由拥有检测器的 Runner 调用；不卸载用户注入或共享的对象。"""
    from .model_manager import ModelManager

    seen = set()
    for role in (
        "model",
        "scoring_model",
        "sampling_model",
        "observer_model",
        "performer_model",
        "perturber",
    ):
        source = getattr(detector, role, None)
        if source is None or id(source) in seen:
            continue
        seen.add(id(source))
        if hasattr(source, "model"):
            ModelManager.unload(source)
        elif hasattr(source, "to") and not getattr(source, "hf_device_map", None):
            source.to("cpu")
        setattr(detector, role, None)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
