#!/usr/bin/env python
"""deberta_classifier: DeBERTa 分类器

**原理**：使用 DeBERTa（Decoding-enhanced BERT with Disentangled Attention）作为分类器，比 RoBERTa 有更强的语义理解能力。

用法::

    python examples/detectors/deberta_classifier.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import evaluate_and_report, load_detectrl_x_en

# ======================================================================
# 1. 加载数据
# ======================================================================
print("=" * 60)
print("1. 加载 DetectRL-X 英文子集")
print("   (4 models x 6 domains x 2 labels, n_per_group=50, 约 2400 条)")
train_samples, test_samples = load_detectrl_x_en()

# ======================================================================
# 2. 构造检测器
# ======================================================================
print("\n" + "=" * 60)
print("2. 构造 DeBERTa 分类器")

from opendetectrl.detectors.supervised.hf_classifier import DeBERTaClassifierDetector

detector = DeBERTaClassifierDetector(

)
print("    使用默认参数")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本打分演示")

demo_texts = [s.text for s in test_samples[:5]]
results = detector.predict(demo_texts)
for i, r in enumerate(results):
    true_label = "human" if test_samples[i].label == 0 else "ai"
    text_snippet = demo_texts[i][:50]
    print(f"  [true={true_label:5s}] score={r.score:.4f}  label={r.label:5s}  "
          f'"{text_snippet}..."')

# ======================================================================
# 4. 批量评估
# ======================================================================
print("\n" + "=" * 60)
print("4. 在 DetectRL-X 英文子集上评估")
print("   (train 校准 Youden's J / F1 / FPR=0.1 → test 计算指标)")

result = evaluate_and_report("deberta_classifier", detector, train_samples, test_samples,
                             methods=["youden", "f1", "fpr_0.1"])

# 返回结果包含 thresholds / metrics / examples / elapsed_sec，可自由取用
print()
for method, m in result["metrics"].items():
    th = result["thresholds"][method]
    print(f"  {method:10s}  AUROC={m['roc_auc']:.3f}  F1={m['f1']:.3f}  "
          f"Acc={m['accuracy']:.3f}  (阈值={th:.4f})")
