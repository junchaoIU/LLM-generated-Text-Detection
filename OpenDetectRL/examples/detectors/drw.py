#!/usr/bin/env python
"""drw: DRW — 抗蒸馏水印检测 — 需要额外配置。

**原理**：抗蒸馏（distillation-resistant）水印方案，检测文本中预设触发器集合的命中比例。需要触发器集合。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/drw.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("drw: DRW — 抗蒸馏水印检测")
print("=" * 60)

from opendetectrl.detectors.watermark.drw import DRWDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = DRWDetector(
        trigger_set='["alpha", "beta", "gamma"]',  # 触发器集合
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
save_skip_result("drw", "需要配置触发器集合（trigger_set）")
