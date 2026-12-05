#!/usr/bin/env python
"""synthid_text: SynthID-Text — Google DeepMind 水印 — 需要额外配置。

**原理**：Google DeepMind (Nature 2024) 的水印检测方案，使用贝叶斯显著性检验。需要 gemma-2b 检查点。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/synthid_text.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("synthid_text: SynthID-Text — Google DeepMind 水印")
print("=" * 60)

from opendetectrl.detectors.watermark.kgw import SynthIDTextDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = SynthIDTextDetector(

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
save_skip_result("synthid_text", "需要 gemma-2b 检查点（gemma-2b checkpoint）")
