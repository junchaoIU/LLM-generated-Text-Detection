"""独立模型加载管理，不修改已在运行的 HFSourceModel。"""

import importlib.util
import json
from pathlib import Path

from .config import MODEL_CACHE_DIR
from .specs import ModelSpec


class ModelManager:
    def resolve(self, spec):
        if not isinstance(spec, ModelSpec):
            spec = ModelSpec(**spec)
        path = Path(spec.name)
        if path.is_dir():
            return str(path.resolve())
        from huggingface_hub import snapshot_download

        return snapshot_download(
            spec.name,
            revision=spec.revision,
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=spec.local_files_only,
        )

    def check(self, spec):
        path = Path(self.resolve(spec))
        if not (path / "config.json").is_file():
            raise FileNotFoundError("模型缓存缺少 config.json")
        # 遵循 HF 加载优先级；不能因另一种未加载格式的残缺索引误报。
        weights = []
        for filename in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        ):
            candidate = path / filename
            if not candidate.is_file():
                continue
            if filename.endswith(".index.json"):
                value = json.loads(candidate.read_text(encoding="utf-8"))
                mapping = value.get("weight_map")
                if (
                    not isinstance(mapping, dict)
                    or not mapping
                    or any(not isinstance(v, str) or not v for v in mapping.values())
                ):
                    raise ValueError("模型索引缺少有效 weight_map")
                weights = list(set(mapping.values()))
            else:
                weights = [filename]
            break
        if not weights:
            raise FileNotFoundError("模型缓存中没有 HF 可加载的权重")
        for weight in weights:
            relative = Path(weight)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("权重索引不能指向模型目录外的文件")
            # HF snapshot 中的合法符号链接可指向同仓库的 blobs 缓存。
            file = path / relative
            if not file.is_file() or file.stat().st_size == 0:
                raise FileNotFoundError(f"缺少或为空的权重分片: {weight}")
        return {
            "path": str(path),
            "revision": spec.revision or (path.name if path.parent.name == "snapshots" else None),
            "local_files_only": spec.local_files_only,
        }

    def source(self, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .source_model import HFSourceModel

        path = self.resolve(spec)
        kwargs = {
            "local_files_only": spec.local_files_only,
            "trust_remote_code": spec.trust_remote_code,
        }
        if spec.dtype:
            kwargs["torch_dtype"] = "auto" if spec.dtype == "auto" else getattr(torch, spec.dtype)
        if spec.offload:
            if importlib.util.find_spec("accelerate") is None:
                raise ImportError("offload 需要 training extra 中的 accelerate")
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=spec.local_files_only, trust_remote_code=spec.trust_remote_code
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        device = spec.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not spec.offload:
            model.to(device)
        else:
            device = str(next(model.parameters()).device)
        return HFSourceModel(path, device=device, model=model, tokenizer=tokenizer)

    @staticmethod
    def unload(source):
        import gc
        import sys

        model = getattr(source, "model", None)
        if model is not None:
            if not getattr(model, "hf_device_map", None):
                model.to("cpu")
            source.model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
