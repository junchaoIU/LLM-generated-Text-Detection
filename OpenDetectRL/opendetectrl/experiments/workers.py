"""独立 Python 进程边界：固定模块入口，不执行任意 shell 字符串。"""

import json
import os
import subprocess
import sys
import time
import signal
import threading

from .artifacts import canonical
from .config import redact_message


def _stop(process, force=False):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif force:
        process.kill()
    else:
        process.terminate()


def invoke_worker(payload, store, task, timeout=None, python=None):
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    process = subprocess.Popen(
        [python or sys.executable, "-m", "opendetectrl.experiments.workers"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
        start_new_session=True,
    )

    def feed():
        try:
            process.stdin.write(canonical(payload))
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass

    sender = threading.Thread(target=feed, daemon=True)
    sender.start()
    try:
        start = time.monotonic()
        while process.poll() is None:
            state = store.get(task)
            run_state = store.get(payload["run_id"]) if payload.get("run_id") else None
            if (state and state["state"] == "cancelled") or (
                run_state and run_state["state"] == "cancelled"
            ):
                store.update(task, "cancelled")
                _stop(process)
                break
            if timeout is not None and time.monotonic() - start > timeout:
                _stop(process)
                store.update(task, "fail", {"stage": "worker", "reason": "timeout"})
                break
            time.sleep(0.05)
        try:
            code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _stop(process, force=True)
            code = process.wait()
        if code and (not store.get(task) or store.get(task)["state"] == "running"):
            store.update(
                task, "fail", {"stage": "worker", "reason": "worker_exit", "exit_code": code}
            )
    finally:
        if process.poll() is None:
            _stop(process, force=True)
            process.wait()
        sender.join(timeout=1)


def main():
    payload = json.load(sys.stdin)
    if payload.get("schema_version") != 1:
        raise ValueError("worker 协议版本不兼容")
    from .runner import ExperimentRunner
    from opendetectrl.core.specs import ComponentSpec, ExperimentSpec
    from opendetectrl.datasets.base import DatasetSample

    runner = ExperimentRunner(ExperimentSpec.from_dict(payload["config"]), isolated=False)
    if payload.get("implementation") != runner.code_version:
        raise ValueError("worker 代码版本与发起任务时不一致，请重新运行")
    if payload.get("mode") == "task":
        runner.run(
            {
                name: [DatasetSample.from_dict(row) for row in rows]
                for name, rows in payload["splits"].items()
            },
            resume=False,
        )
    else:
        samples = [DatasetSample.from_dict(row) for row in payload["samples"]]
        component = ComponentSpec(**payload["component"])
        runner._score(component, samples, payload["split"], payload["task"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write(redact_message(error))
        sys.exit(1)
