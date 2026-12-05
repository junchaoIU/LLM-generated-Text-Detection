"""TextAttack/MarkLLM 的固定外部工具协议；不接受任意模块或命令。"""

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys

from opendetectrl.experiments.artifacts import canonical
from opendetectrl.experiments.config import redact_message, reject_secrets


def validate_response(operation, response, count):
    if (
        not isinstance(response, dict)
        or type(response.get("schema_version")) is not int
        or response["schema_version"] != 1
    ):
        raise ValueError("外部工具协议不兼容")
    if "error" in response:
        message = redact_message(response["error"])
        if response.get("reason") == "missing_dependency":
            raise ImportError(message)
        raise RuntimeError(message)
    if operation == "textattack":
        texts, records = response.get("texts"), response.get("records")
        if (
            not isinstance(texts, list)
            or len(texts) != count
            or any(not isinstance(text, str) or not text for text in texts)
        ):
            raise ValueError("外部攻击文本必须与输入等长且非空")
        if (
            not isinstance(records, list)
            or len(records) != count
            or any(not isinstance(row, dict) for row in records)
        ):
            raise ValueError("外部攻击记录必须与输入等长")
        reject_secrets(records)
    else:
        rows = response.get("rows")
        if (
            not isinstance(rows, list)
            or len(rows) != count
            or any(not isinstance(row, dict) or row.get("index") != i for i, row in enumerate(rows))
        ):
            raise ValueError("外部水印记录必须按输入顺序对齐")
        reject_secrets(rows)
    return response


def invoke_tool(operation, payload, python, timeout=600):
    if operation not in ("textattack", "markllm"):
        raise ValueError("未知外部工具操作")
    if not isinstance(payload, dict) or set(payload) & {"schema_version", "operation"}:
        raise ValueError("工具载荷不能覆盖协议操作或版本")
    reject_secrets(payload)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # 外部环境不必安装本项目，但必须有其运行依赖；不在这里安装任何包。
    env["PYTHONPATH"] = str(Path(__file__).parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.run(
        [python, "-m", "opendetectrl.adapters.tool_worker"],
        input=canonical({"schema_version": 1, "operation": operation, **payload}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout,
    )
    if process.returncode:
        raise FileNotFoundError("外部工具环境不可用: " + redact_message(process.stderr))
    response = json.loads(process.stdout)
    count = len(payload["texts"] if operation == "textattack" else payload["prompts"])
    return validate_response(operation, response, count)


def execute(payload):
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("协议版本不兼容")
    if payload["operation"] == "markllm":
        from .markllm import MarkLLMAdapter

        adapter = MarkLLMAdapter(**payload["options"])
        attacker = None
        if payload.get("attacker"):
            from opendetectrl.core.specs import ComponentSpec
            from opendetectrl.experiments.runner import ExperimentRunner
            from opendetectrl.experiments.tasks import load_attacker

            runner = ExperimentRunner(payload["experiment"], isolated=False)
            specs = (
                payload["attacker"]
                if isinstance(payload["attacker"], list)
                else [payload["attacker"]]
            )
            attacker = {
                value["name"]: load_attacker(runner, ComponentSpec(**value)) for value in specs
            }
        return {
            "schema_version": 1,
            "rows": adapter.run(
                payload["prompts"], attacker=attacker, save_text=payload["save_text"]
            ),
        }
    if payload["operation"] == "textattack":
        from .textattack import TextAttackAdapter
        from opendetectrl.core.specs import ComponentSpec
        from opendetectrl.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(payload["experiment"], isolated=False)
        detector = runner._load_detector(ComponentSpec(**payload["target"]))
        adapter = TextAttackAdapter(detector=detector, **payload["options"])
        texts = adapter.attack(payload["texts"])
        return {"schema_version": 1, "texts": texts, "records": adapter.records}
    raise ValueError("未知工具操作")


def main():
    try:
        payload = json.load(sys.stdin)
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            result = execute(payload)
    except Exception as error:
        result = {
            "schema_version": 1,
            "error": redact_message(error),
            "reason": "missing_dependency" if isinstance(error, ImportError) else "execution_error",
        }
    print(canonical(result))


if __name__ == "__main__":
    main()
