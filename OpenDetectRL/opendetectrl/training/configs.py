"""训练配置公共入口，不引入 HF/Torch 依赖。"""

from opendetectrl.core.specs import ModelSpec, TrainingSpec

__all__ = ["ModelSpec", "TrainingSpec"]
