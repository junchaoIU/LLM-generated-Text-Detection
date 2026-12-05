#!/usr/bin/env python
"""word_shuffle: 局部词序打乱攻击

**原理**：把文本切成若干小窗口（默认 3 个词），随机打乱部分窗口内的
词序。局部语义尚可辨认，但全局词序模式（检测器依赖的重要特征）
被破坏。

用法::

    python examples/attacks/word_shuffle.py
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
print("2. 构造 WordShuffleAttack — 局部词序打乱攻击")

from opendetectrl.attacks import WordShuffleAttack

attacker = WordShuffleAttack(
    window_size=3,      # 每 3 个词为一个窗口
    shuffle_ratio=0.3,  # 打乱 30% 的窗口
    seed=42,
)
print(f"    window_size={attacker.window_size}, "
      f"shuffle_ratio={attacker.shuffle_ratio}")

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

result = attack_and_report("word_shuffle", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
