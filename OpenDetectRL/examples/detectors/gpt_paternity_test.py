#!/usr/bin/env python
"""gpt_paternity_test: GPT Paternity Test — KNN 嵌入检测 — 需要额外配置。

**原理**：使用 KNN 在嵌入空间中检测 AI 文本，通过最近邻分布判断文本来源。需要先在训练集上拟合。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/gpt_paternity_test.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("gpt_paternity_test: GPT Paternity Test — KNN 嵌入检测")
print("=" * 60)

from opendetectrl.detectors.supervised.gpt_paternity import GPTPaternityTestDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = GPTPaternityTestDetector(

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
save_skip_result("gpt_paternity_test", "需要先在训练集上拟合（fit before scoring）")
