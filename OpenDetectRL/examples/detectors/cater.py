#!/usr/bin/env python
"""cater: CATER — 条件水印检测 — 需要额外配置。

**原理**：基于条件的触发器水印，检测文本中是否包含预设的触发短语。需要配置触发短语。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/cater.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("cater: CATER — 条件水印检测")
print("=" * 60)

from opendetectrl.detectors.watermark.cater import CATERDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = CATERDetector(
        trigger_phrase='"the quick brown fox"',  # 触发短语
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
save_skip_result("cater", "需要配置触发短语（trigger_phrase）")
