"""安全配置加载与环境变量凭据边界。"""

import json
import os
import re
from pathlib import Path

from opendetectrl.core.specs import ConfigurationError, ExperimentSpec

_SECRET_KEYS = re.compile(
    r"^(token|hf_token|access_token|auth_token|api_key|password|secret|authorization|credentials?)$|(_api_key|_password|_secret|_authorization|_access_token|_auth_token)$",
    re.I,
)


def reject_secrets(value, path="config"):
    if isinstance(value, dict):
        for key, item in value.items():
            if _SECRET_KEYS.search(str(key)):
                raise ConfigurationError(f"{path}.{key}: 凭据必须从环境读取，不能写入配置")
            reject_secrets(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_secrets(item, path)
    elif isinstance(value, str):
        if re.search(r"(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{16,}|Bearer\s+\S+)", value):
            raise ConfigurationError(f"{path}: 配置不能包含认证凭据")


def load_config(path):
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as error:
            raise ConfigurationError("YAML 需要 experiments extra 中的 PyYAML") from error
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    else:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    reject_secrets(data)
    spec = ExperimentSpec.from_dict(data)
    if spec.data.path and spec.data.format != "hf":
        source = Path(spec.data.path)
        if not source.is_absolute():
            spec.data.path = str((path.resolve().parent / source).resolve())
    return spec


def redact_message(message):
    message = str(message)
    message = re.sub(
        r"(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{16,}|Bearer\s+\S+)", "[REDACTED]", message
    )
    for key, value in os.environ.items():
        if _SECRET_KEYS.search(key) and len(value) >= 6:
            message = message.replace(value, "[REDACTED]")
    return message[:2000]
