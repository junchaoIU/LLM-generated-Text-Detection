#!/usr/bin/env python
"""private_watermark: Private Watermark — 私有水印检测 — 需要额外配置。

**原理**：使用私有水印方案，水印密钥和检测器需要配对训练。需要水印训练检查点。

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/private_watermark.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("private_watermark: Private Watermark — 私有水印检测")
print("=" * 60)

from opendetectrl.detectors.watermark.private_watermark import PrivateWatermarkDetector

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = PrivateWatermarkDetector(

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
save_skip_result("private_watermark", "需要水印训练检查点（watermark checkpoint）")
