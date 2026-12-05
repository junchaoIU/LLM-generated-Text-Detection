"""概率校准与原始分数分离；产物使用 JSON，不加载 pickle。"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .evaluator import _filter_finite_scores
from opendetectrl.experiments.artifacts import fingerprint, write_json


@dataclass
class ProbabilityCalibrator:
    method: str = "logistic"
    parameters: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def validate(self):
        if self.method not in ("logistic", "isotonic") or not isinstance(self.parameters, dict):
            raise ValueError("校准器类型或参数无效")

        def finite(value):
            return (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and np.isfinite(value)
            )

        if self.method == "logistic":
            if set(self.parameters) != {"coefficient", "intercept"} or not all(
                finite(v) for v in self.parameters.values()
            ):
                raise ValueError("logistic 校准器需要有限的 coefficient/intercept")
        else:
            x, y = self.parameters.get("x"), self.parameters.get("y")
            if (
                set(self.parameters) != {"x", "y"}
                or not isinstance(x, list)
                or not isinstance(y, list)
                or not x
                or len(x) != len(y)
            ):
                raise ValueError("isotonic 校准器需要非空等长 x/y")
            if not all(finite(v) for v in x + y) or not all(0 <= v <= 1 for v in y):
                raise ValueError("isotonic 校准参数必须有限，概率在 [0,1]")
            if any(a >= b for a, b in zip(x, x[1:])) or any(a > b for a, b in zip(y, y[1:])):
                raise ValueError("isotonic 的 x 必须递增、y 必须非递减")
        provenance = self.provenance
        if not isinstance(provenance, dict) or provenance.get("split") not in (
            "train",
            "validation",
            "calibration",
        ):
            raise ValueError("校准产物必须来自明确的非 test 划分")
        import re

        if not isinstance(provenance.get("input_sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", provenance["input_sha256"]
        ):
            raise ValueError("校准产物缺少输入摘要")
        counts = [provenance.get(k) for k in ("n_input", "n_valid", "n_filtered", "n_nan", "n_inf")]
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("校准产物的样本计数无效")
        n, valid, filtered, nan, inf = counts
        if valid < 2 or n != valid + filtered or filtered != nan + inf:
            raise ValueError("校准产物样本计数不一致")

    def fit(self, scores, labels, split="calibration"):
        if split not in ("train", "validation", "calibration"):
            raise ValueError("不能在 test 上拟合校准器")
        labels, scores, counts = _filter_finite_scores(labels, scores)
        if len(np.unique(labels)) != 2:
            raise ValueError("概率校准需要两类有效样本")
        if self.method == "logistic":
            model = LogisticRegression(random_state=0).fit(scores[:, None], labels)
            self.parameters = {
                "coefficient": float(model.coef_[0, 0]),
                "intercept": float(model.intercept_[0]),
            }
        elif self.method == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
            self.parameters = {"x": model.X_thresholds_.tolist(), "y": model.y_thresholds_.tolist()}
        else:
            raise ValueError("未知概率校准方法")
        self.provenance = {
            "split": split,
            "input_sha256": fingerprint({"scores": scores, "labels": labels}),
            **counts,
        }
        return self

    def predict(self, scores):
        if not self.parameters:
            raise ValueError("校准器尚未拟合")
        self.validate()
        scores = np.asarray(scores, dtype=float)
        result = np.full(scores.shape, np.nan)
        valid = np.isfinite(scores)
        if self.method == "logistic":
            z = self.parameters["coefficient"] * scores[valid] + self.parameters["intercept"]
            result[valid] = np.exp(-np.logaddexp(0, -z))
        else:
            result[valid] = np.interp(scores[valid], self.parameters["x"], self.parameters["y"])
        return result

    def to_dict(self):
        self.validate()
        value = {
            "schema_version": 1,
            "method": self.method,
            "parameters": self.parameters,
            "provenance": self.provenance,
        }
        return dict(value, checksum=fingerprint(value))

    def save(self, path):
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path

        value = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"schema_version", "method", "parameters", "provenance"}
        if (
            not isinstance(value, dict)
            or not required <= set(value)
            or set(value) - required - {"checksum"}
        ):
            raise ValueError("校准产物字段不兼容")
        if type(value["schema_version"]) is not int or value["schema_version"] != 1:
            raise ValueError("校准产物不兼容")
        if "checksum" in value:
            checksum = value.pop("checksum")
            if checksum != fingerprint(value):
                raise ValueError("校准产物完整性验证失败")
        calibrator = cls(value["method"], value["parameters"], value["provenance"])
        calibrator.validate()
        return calibrator
