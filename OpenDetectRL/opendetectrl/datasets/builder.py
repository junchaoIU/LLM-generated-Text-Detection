"""显式数据生成任务，生成预算与请求参数可追溯。"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace

from .provenance import sample_id, source_id
from opendetectrl.core.specs import ModelSpec
from opendetectrl.experiments.config import reject_secrets


class OpenAICompatibleGenerator:
    capabilities = frozenset({"generation"})

    def __init__(
        self,
        model,
        endpoint="https://api.openai.com/v1",
        key_env="OPENAI_API_KEY",
        timeout=60,
        max_requests=100,
        max_attempts=10,
        parameters=None,
    ):
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")
        ):
            raise ValueError("生成 endpoint 必须为 HTTPS 或本地 HTTP")
        if parsed.username or parsed.password:
            raise ValueError("endpoint 不能包含凭据")
        self.model, self.endpoint, self.key_env = model, endpoint.rstrip("/"), key_env
        self.timeout, self.max_requests, self.max_attempts = timeout, max_requests, max_attempts
        self.parameters, self.requests = parameters or {}, 0
        reject_secrets(self.parameters)

    def generate(self, prompt):
        key = os.environ.get(self.key_env)
        if not key:
            raise FileNotFoundError("需要配置生成 API 的环境变量凭据")
        for attempt in range(self.max_attempts + 1):
            if self.requests >= self.max_requests:
                raise RuntimeError("生成请求预算已耗尽")
            self.requests += 1
            body = {
                **self.parameters,
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            }
            request = urllib.request.Request(
                self.endpoint + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                text = result["choices"][0]["message"]["content"]
                if not isinstance(text, str):
                    raise ValueError("生成 API 返回了非文本结果")
                return text
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == self.max_attempts:
                    raise
                time.sleep(min(2**attempt, 30))
        raise RuntimeError("生成请求失败")


class HFGenerator:
    capabilities = frozenset({"generation"})

    def __init__(self, model_spec, parameters=None, source=None):
        from opendetectrl.core.model_manager import ModelManager

        self.source = source or ModelManager().source(model_spec)
        self.model = model_spec.name
        self.parameters = parameters or {"max_new_tokens": 128, "do_sample": False}

    def generate(self, prompt):
        import torch

        with torch.inference_mode():
            encoded = self.source.tokenizer(prompt, return_tensors="pt").to(self.source.device)
            output = self.source.model.generate(**encoded, **self.parameters)
            return self.source.tokenizer.decode(
                output[0, encoded.input_ids.shape[1] :], skip_special_tokens=True
            )


def generator_from_options(options):
    backend = options.get("backend", "hf")
    if backend == "openai":
        return OpenAICompatibleGenerator(**options["generator"])
    if backend == "hf":
        return HFGenerator(ModelSpec(**options["model"]), options.get("generation_parameters"))
    raise ValueError("未知数据生成后端")


class DatasetBuilder:
    def __init__(
        self, generator, prompt_template="Write an original text based on: {text}", max_samples=100
    ):
        self.generator, self.template, self.max_samples = generator, prompt_template, max_samples

    def build(self, samples):
        if len(samples) > self.max_samples:
            raise ValueError("数据构建超过显式 max_samples 预算")
        result = []
        for sample in samples:
            if sample.label != 0:
                raise ValueError("配对构建只能从 human 文本开始")
            prompt = self.template.format(text=sample.text)
            generated = self.generator.generate(prompt)
            metadata = dict(
                sample.metadata,
                source_id=source_id(sample),
                base_id=sample_id(sample),
                prompt_template=self.template,
                generator_backend=type(self.generator).__name__,
            )
            result.extend(
                [
                    sample,
                    replace(
                        sample,
                        text=generated,
                        label=1,
                        category="lgt",
                        generator=getattr(self.generator, "model", "configured_generator"),
                        metadata=metadata,
                    ),
                ]
            )
        return result
