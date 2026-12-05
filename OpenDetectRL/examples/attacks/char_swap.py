#!/usr/bin/env python
"""char_swap: 相邻字符交换攻击

**原理**：随机交换单词内部的相邻字符（如 form→from），模拟常见的
手误。剑桥大学研究表明人类对词内字母顺序不敏感，但 n-gram 与
分词特征会被显著改变。

用法::

    python examples/attacks/char_swap.py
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
print("2. 构造 CharSwapAttack — 相邻字符交换攻击")

from opendetectrl.attacks import CharSwapAttack

attacker = CharSwapAttack(
    perturb_ratio=0.05,  # 对 5% 的位置做相邻交换
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}")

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

result = attack_and_report("char_swap", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
