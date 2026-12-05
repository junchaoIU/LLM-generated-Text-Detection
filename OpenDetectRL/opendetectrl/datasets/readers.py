"""可配置的本地／HF 数据接入，不自动改变数据或划分。"""

import csv
import json
from dataclasses import fields
from pathlib import Path

from .base import DatasetSample
from .filters import filter_samples, sample_balanced
from .registry import load_dataset
from .provenance import text_id


class RecordReader:
    def __init__(self, columns=None, labels=None, allow_unlabeled=False):
        self.columns = columns or {}
        self.labels = labels or {}
        self.allow_unlabeled = allow_unlabeled

    def parse(self, row):
        if not isinstance(row, dict):
            raise ValueError("数据记录必须为对象")
        value = {
            f.name: row[self.columns.get(f.name, f.name)]
            for f in fields(DatasetSample)
            if self.columns.get(f.name, f.name) in row
        }
        if "text" not in value or ("label" not in value and not self.allow_unlabeled):
            raise ValueError("评估数据必须包含 text 和 label；推理模式允许无标签")
        if "label" not in value:
            value["label"] = -1
        if not isinstance(value["text"], str):
            raise ValueError("text 必须是字符串")
        raw = value["label"]
        if str(raw) in self.labels:
            value["label"] = self.labels[str(raw)]
        elif self.allow_unlabeled and raw == -1:
            pass
        else:
            if isinstance(raw, bool) or str(raw) not in ("0", "1", "2"):
                raise ValueError("未知标签；非数字标签须通过 labels 显式映射")
            value["label"] = int(raw)
        if "metadata" in value and isinstance(value["metadata"], str):
            value["metadata"] = json.loads(value["metadata"])
        metadata = dict(value.get("metadata") or {})
        if self.allow_unlabeled and value["label"] == -1:
            metadata["unlabeled"] = True
        for key in ("id", "source_id", "base_id", "split"):
            column = self.columns.get(key, key)
            if column in row:
                metadata[key] = row[column]
        metadata.setdefault("id", text_id(value["text"]))
        value["metadata"] = metadata
        return DatasetSample(**value)

    def records(self, rows):
        return [self.parse(row) for row in rows]

    def read(self, path, format="auto"):
        path = Path(path)
        if path.is_dir():
            samples = []
            for file in sorted(path.rglob("*")):
                if file.suffix.lower() in (".json", ".jsonl", ".csv"):
                    samples.extend(self.read(file))
            return samples
        format = path.suffix.lower().lstrip(".") if format == "auto" else format
        with path.open(encoding="utf-8") as stream:
            if format == "jsonl":
                rows = [json.loads(line) for line in stream if line.strip()]
            elif format == "json":
                rows = json.load(stream)
                if isinstance(rows, dict):
                    rows = rows.get("records", [rows])
            elif format == "csv":
                rows = list(csv.DictReader(stream))
            else:
                raise ValueError(f"不支持的文件格式: {format}")
        return self.records(rows)


def load_samples(spec, split, allow_unlabeled=False):
    if spec.format == "hf":
        try:
            import datasets
        except ImportError as error:
            raise ImportError("HF 数据接入需要 api extra 中的 datasets") from error
        records = datasets.load_dataset(spec.name, split=split)
        samples = RecordReader(spec.columns, spec.labels, allow_unlabeled).records(records)
    elif spec.path:
        samples = RecordReader(spec.columns, spec.labels, allow_unlabeled).read(
            spec.path, spec.format
        )
        tagged = [s for s in samples if s.metadata.get("split") == split]
        if any("split" in s.metadata for s in samples):
            samples = tagged
        elif split != spec.test_split:
            raise ValueError("本地数据缺少 split 字段，不能隐式生成训练／校准划分")
    else:
        samples = load_dataset(spec.name).load(split=split)
    samples = filter_samples(
        samples, languages=spec.languages, domains=spec.domains, generators=spec.generators
    )
    return samples


def select_samples(spec, samples, seed=0):
    return (
        list(samples)
        if spec.full_dataset
        else sample_balanced(samples, n_per_group=spec.n_per_group, seed=seed)
    )
