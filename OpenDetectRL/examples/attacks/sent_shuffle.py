#!/usr/bin/env python
"""sent_shuffle: 句子乱序攻击

**原理**：随机打乱句子顺序（默认保留首句，维持开篇语境）。AI 文本
通常有过于规整的行文结构，乱序直接破坏检测器依赖的篇章连贯性
与序列模式特征。

用法::

    python examples/attacks/sent_shuffle.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs

# ======================================================================
# 1. 加载数据
# ======================================================================
print("=" * 60)
print("1. 加载 DetectRL-X 英文 AI 文本")
texts = load_ai_texts(n=20)

# ======================================================================
# 2. 构造攻击器
# ======================================================================
print("\n" + "=" * 60)
print("2. 构造 SentenceShuffleAttack — 句子乱序攻击")

from opendetectrl.attacks import SentenceShuffleAttack

attacker = SentenceShuffleAttack(
    shuffle_ratio=0.8,     # 打乱 80% 的句子
    preserve_first=True,   # 保留首句位置（通常包含主题语境）
    seed=42,
)
print(f"    shuffle_ratio={attacker.shuffle_ratio}, "
      f"preserve_first={attacker.preserve_first}")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本攻击演示（原始 vs 攻击后）")

demo_texts = texts[:5]
attacked = attacker.attack(demo_texts)
print_demo_pairs(demo_texts, attacked)

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report("sent_shuffle", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
