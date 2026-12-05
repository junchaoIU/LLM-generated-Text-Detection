#!/usr/bin/env python
"""sent_compression: 句子压缩攻击

**原理**：删除冗余表达——弱化短语（it is important to note that）、
堆叠的程度副词（very really quite）等。AI 文本常有过度礼貌、
冗余的措辞，压缩后更接近简洁的人类写作，同时降低文本长度。

用法::

    python examples/attacks/sent_compression.py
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
print("2. 构造 SentenceCompressionAttack — 句子压缩攻击")

from opendetectrl.attacks import SentenceCompressionAttack

attacker = SentenceCompressionAttack(
    compression_ratio=0.8,  # 目标保留 80% 的词
    seed=42,
)
print(f"    compression_ratio={attacker.compression_ratio}")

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

result = attack_and_report("sent_compression", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"length_ratio={result['avg_length_ratio']:.3f}")
