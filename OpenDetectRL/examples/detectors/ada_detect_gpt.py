#!/usr/bin/env python
"""ada_detect_gpt: AdaDetectGPT — 自适应扰动检测 — 需要额外配置。

**原理**：DetectGPT 的自适应变体，根据文本特征动态调整扰动策略，并给出统计显著性保证。需要校准分数。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/ada_detect_gpt.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("ada_detect_gpt: AdaDetectGPT — 自适应扰动检测")
print("=" * 60)

from opendetectrl.core.config import DEFAULT_PROXY_MODEL
from opendetectrl.detectors.statistical.ada_detect_gpt import AdaDetectGPTDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = AdaDetectGPTDetector(
        model_name=DEFAULT_PROXY_MODEL,  # 代理模型 Qwen3-4B
    )
    print(f"  检测器构造成功: {detector}")

    # 尝试单条文本演示
    demo_texts = [
        "The weather today is beautiful and sunny.",
        "Artificial intelligence has revolutionized many industries.",
    ]
    try:
        results = detector.predict(demo_texts)
        for r in results:
            print(f"  score={r.score:.4f}  label={r.label}")
    except Exception as e:
        print(f"  predict() 需要额外配置: {e}")
except Exception as e:
    print(f"  构造失败（需要额外配置）: {e}")

print()
save_skip_result("ada_detect_gpt", "需要校准分数（calibration scores）")
