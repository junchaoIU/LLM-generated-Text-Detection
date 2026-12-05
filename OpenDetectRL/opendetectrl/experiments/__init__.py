"""独立实验平台；延迟导出以保持核心依赖和旧接口不变。"""


def __getattr__(name):
    if name == "ExperimentRunner":
        from .runner import ExperimentRunner

        return ExperimentRunner
    if name == "load_config":
        from .config import load_config

        return load_config
    if name == "ExperimentSpec":
        from opendetectrl.core.specs import ExperimentSpec

        return ExperimentSpec
    raise AttributeError(name)


__all__ = ["ExperimentRunner", "ExperimentSpec", "load_config"]
