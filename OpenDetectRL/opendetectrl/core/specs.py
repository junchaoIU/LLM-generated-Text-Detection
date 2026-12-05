"""版本化实验配置；不改变既有检测器与评估默认值。"""

import math
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional


class ConfigurationError(ValueError):
    pass


def _strict(cls, value):
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{cls.__name__} 必须是对象")
    unknown = set(value) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigurationError(f"{cls.__name__} 未知字段: {sorted(unknown)}")
    try:
        return cls(**dict(value))
    except (TypeError, ValueError) as error:
        raise ConfigurationError(str(error)) from error


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ConfigurationError(f"{name} 必须为不小于 {minimum} 的整数")


def _text(value, name, optional=False):
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} 必须为非空字符串")


@dataclass
class ModelSpec:
    name: str
    revision: Optional[str] = None
    device: Optional[str] = None
    dtype: Optional[str] = None
    local_files_only: bool = True
    trust_remote_code: bool = False
    offload: bool = False

    def __post_init__(self):
        _text(self.name, "模型 name")
        _text(self.revision, "revision", optional=True)
        _text(self.device, "device", optional=True)
        if self.dtype not in (None, "float32", "float16", "bfloat16", "auto"):
            raise ConfigurationError("不支持的模型精度")
        for key in ("local_files_only", "trust_remote_code", "offload"):
            if type(getattr(self, key)) is not bool:
                raise ConfigurationError(f"{key} 必须是布尔值")


@dataclass
class DataSpec:
    name: str = "detectrl_x"
    path: Optional[str] = None
    format: str = "auto"
    columns: Dict[str, str] = field(default_factory=dict)
    labels: Dict[str, int] = field(default_factory=dict)
    languages: List[str] = field(default_factory=lambda: ["en"])
    domains: List[str] = field(default_factory=list)
    generators: List[str] = field(default_factory=list)
    full_dataset: bool = False
    n_per_group: Optional[int] = 50
    train_split: str = "train"
    test_split: str = "test"
    validation_split: Optional[str] = None
    calibration_split: Optional[str] = None
    group_key: str = "source_id"

    def __post_init__(self):
        for key in ("name", "group_key", "train_split", "test_split"):
            _text(getattr(self, key), key)
        for key in ("path", "validation_split", "calibration_split"):
            _text(getattr(self, key), key, optional=True)
        splits = [
            s
            for s in (
                self.train_split,
                self.test_split,
                self.validation_split,
                self.calibration_split,
            )
            if s is not None
        ]
        if len(set(splits)) != len(splits):
            raise ConfigurationError("训练／验证／校准／测试 split 必须分别指定，不能共用名称")
        if self.format not in ("auto", "json", "jsonl", "csv", "directory", "hf"):
            raise ConfigurationError("未知数据格式")
        if type(self.full_dataset) is not bool:
            raise ConfigurationError("full_dataset 必须是布尔值")
        if self.full_dataset and self.n_per_group is not None:
            raise ConfigurationError("全量模式须显式设置 n_per_group: null")
        if not self.full_dataset:
            _integer(self.n_per_group, "n_per_group", 1)
        for key in ("languages", "domains", "generators"):
            values = getattr(self, key)
            if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                raise ConfigurationError(f"{key} 必须为字符串列表")
        if not isinstance(self.columns, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in self.columns.items()
        ):
            raise ConfigurationError("columns 必须映射字段名到字符串")
        if not isinstance(self.labels, dict) or any(
            type(v) is not int for v in self.labels.values()
        ):
            raise ConfigurationError("labels 必须映射原标签到整数")


@dataclass
class ComponentSpec:
    name: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    model: Optional[ModelSpec] = None
    target_dependent: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_.:+-]+", self.name):
            raise ConfigurationError("组件 name 必须为安全的注册标识符，不能包含路径或命令")
        if not isinstance(self.kwargs, dict):
            raise ConfigurationError("kwargs 必须是对象")
        if self.model is not None and not isinstance(self.model, ModelSpec):
            self.model = _strict(ModelSpec, self.model)
        if type(self.target_dependent) is not bool:
            raise ConfigurationError("target_dependent 必须是布尔值")


@dataclass
class EvaluationSpec:
    threshold_method: str = "youden"
    fixed_threshold: float = 0.5
    threshold_artifact: Optional[str] = None
    target_fprs: List[float] = field(default_factory=lambda: [0.01])
    probability_calibration: Optional[str] = None
    bootstrap_iterations: int = 0
    bootstrap_mode: str = "stratified"
    save_text: bool = False
    deterministic: bool = False
    timeout_seconds: Optional[float] = None
    dimensions: List[str] = field(
        default_factory=lambda: [
            "language",
            "domain",
            "generator",
            "length_bucket",
            "attack_type",
            "operation",
        ]
    )

    def __post_init__(self):
        if (
            isinstance(self.fixed_threshold, bool)
            or not isinstance(self.fixed_threshold, (int, float))
            or not math.isfinite(self.fixed_threshold)
        ):
            raise ConfigurationError("fixed_threshold 必须为有限数值")
        _text(self.threshold_artifact, "threshold_artifact", optional=True)
        if not isinstance(self.threshold_method, str):
            raise ConfigurationError("threshold_method 必须是字符串")
        if self.threshold_method not in (
            "youden",
            "f1",
            "eer",
        ) and not self.threshold_method.startswith("fpr_"):
            raise ConfigurationError("未知阈值策略")
        if self.threshold_method.startswith("fpr_"):
            try:
                value = float(self.threshold_method[4:])
                if not 0 <= value <= 1:
                    raise ValueError()
            except ValueError as error:
                raise ConfigurationError("无效 FPR 阈值策略") from error
        if not isinstance(self.target_fprs, list) or not self.target_fprs:
            raise ConfigurationError("target_fprs 不能为空")
        for value in self.target_fprs:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ConfigurationError("FPR 必须在 [0,1]")
        if self.probability_calibration not in (None, "logistic", "isotonic"):
            raise ConfigurationError("未知概率校准器")
        _integer(self.bootstrap_iterations, "bootstrap_iterations")
        if self.bootstrap_mode not in ("iid", "stratified", "group"):
            raise ConfigurationError("未知 bootstrap 模式")
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ConfigurationError("超时必须为正数")
        for key in ("save_text", "deterministic"):
            if type(getattr(self, key)) is not bool:
                raise ConfigurationError(f"{key} 必须是布尔值")
        allowed = {
            "language",
            "domain",
            "generator",
            "category",
            "attack_type",
            "attack_strategy",
            "length_bucket",
            "operation",
        }
        if not isinstance(self.dimensions, list) or not set(self.dimensions) <= allowed:
            raise ConfigurationError("不支持的评估切片字段")


@dataclass
class AdversarialTrainingSpec:
    enabled: bool = False
    rounds: int = 1
    include_clean: bool = True

    def __post_init__(self):
        for key in ("enabled", "include_clean"):
            if type(getattr(self, key)) is not bool:
                raise ConfigurationError(f"adversarial.{key} 必须是布尔值")
        _integer(self.rounds, "adversarial.rounds", 1)


@dataclass
class ResourceSpec:
    cpu_threads: Optional[int] = None
    exclusive_gpu: bool = True
    gpu_memory_limit_mb: Optional[int] = None
    lease_directory: str = "runs/.resource-leases"
    lease_timeout_seconds: int = 30

    def __post_init__(self):
        for key in ("cpu_threads", "gpu_memory_limit_mb"):
            if getattr(self, key) is not None:
                _integer(getattr(self, key), key, 1)
        if type(self.exclusive_gpu) is not bool:
            raise ConfigurationError("exclusive_gpu 必须是布尔值")
        _integer(self.lease_timeout_seconds, "lease_timeout_seconds")
        _text(self.lease_directory, "lease_directory")


@dataclass
class TrainingSpec:
    model: Optional[ModelSpec] = None
    epochs: float = 1.0
    learning_rate: float = 2e-5
    batch_size: int = 8
    max_length: int = 512
    label2id: Dict[str, int] = field(default_factory=lambda: {"human": 0, "ai": 1})
    ai_class_index: int = 1
    resume_checkpoint: Optional[str] = None
    adversarial: AdversarialTrainingSpec = field(default_factory=AdversarialTrainingSpec)

    def __post_init__(self):
        if not isinstance(self.adversarial, AdversarialTrainingSpec):
            self.adversarial = _strict(AdversarialTrainingSpec, self.adversarial)
        _text(self.resume_checkpoint, "resume_checkpoint", optional=True)
        if self.model is not None and not isinstance(self.model, ModelSpec):
            self.model = _strict(ModelSpec, self.model)
        _integer(self.batch_size, "训练 batch_size", 1)
        _integer(self.max_length, "max_length", 2)
        for key in ("epochs", "learning_rate"):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigurationError(f"{key} 必须为正数")
        if (
            not isinstance(self.label2id, dict)
            or any(type(v) is not int for v in self.label2id.values())
            or sorted(self.label2id.values()) != list(range(len(self.label2id)))
        ):
            raise ConfigurationError("label2id 必须是不重复的连续类别编号")
        _integer(self.ai_class_index, "ai_class_index")
        if self.ai_class_index not in self.label2id.values():
            raise ConfigurationError("AI 类索引不在 label2id 中")


@dataclass
class ExperimentSpec:
    schema_version: int = 1
    task: str = "evaluate"
    output_dir: str = "runs"
    seed: int = 0
    batch_size: int = 32
    max_attempts: int = 10
    data: DataSpec = field(default_factory=DataSpec)
    detectors: List[ComponentSpec] = field(default_factory=list)
    attackers: List[ComponentSpec] = field(default_factory=list)
    evaluation: EvaluationSpec = field(default_factory=EvaluationSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ConfigurationError("仅支持 schema_version=1")
        if self.task not in (
            "evaluate",
            "detect",
            "attack",
            "build",
            "train",
            "calibrate",
            "watermark",
            "attribution",
            "fewshot",
            "incremental",
        ):
            raise ConfigurationError("未知任务类型")
        _integer(self.seed, "seed")
        _integer(self.batch_size, "batch_size", 1)
        _integer(self.max_attempts, "max_attempts")
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ConfigurationError("output_dir 不能为空")
        for key, cls in (
            ("data", DataSpec),
            ("evaluation", EvaluationSpec),
            ("training", TrainingSpec),
            ("resources", ResourceSpec),
        ):
            if not isinstance(getattr(self, key), cls):
                setattr(self, key, _strict(cls, getattr(self, key)))
        for key in ("detectors", "attackers"):
            value = getattr(self, key)
            if not isinstance(value, list):
                raise ConfigurationError(f"{key} 必须是列表")
            setattr(
                self,
                key,
                [v if isinstance(v, ComponentSpec) else _strict(ComponentSpec, v) for v in value],
            )
            names = [v.name for v in getattr(self, key)]
            if len(names) != len(set(names)):
                raise ConfigurationError(f"{key} 的名称重复；不同参数请使用独立实验")
        if not isinstance(self.options, dict):
            raise ConfigurationError("options 必须是对象")

    @classmethod
    def from_dict(cls, value):
        return _strict(cls, value)

    def to_dict(self):
        return asdict(self)
